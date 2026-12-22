"""The simulated world and the robot's motion primitives.

The arm is driven kinematically along inverse-kinematics trajectories; free objects,
the drawer and gravity are simulated by MuJoCo. A grasped object is carried rigidly
by the gripper (no friction grasp), so a primitive either succeeds or reports an
error the model can read, and grasp physics never decides an outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from .scene import (
    BIN_POS,
    DRAWER_INNER,
    DRAWER_TRAVEL,
    OBJECTS,
    TABLE_HALF,
    TRAY_POS,
    SceneSpec,
    build_model,
    object_half_height,
)

ARM_JOINTS = [f"panda/joint{i}" for i in range(1, 8)]
HOME_Q = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785])
LOCATIONS = ("drawer", "tray", "bin")
DIRECTIONS = {"left": (0, 1), "right": (0, -1), "forward": (1, 0), "back": (-1, 0)}
PUSH_DISTANCE = 0.2
CARRY_Z = 0.25
FRAME_DT = 1 / 30


class ActionError(Exception):
    """A primitive that cannot be carried out; its message goes back to the model."""


@dataclass
class World:
    spec: SceneSpec = field(default_factory=SceneSpec)
    tag: str = "scene"
    on_frame: Callable[["World"], None] | None = None

    def __post_init__(self) -> None:
        self.model = build_model(self.spec, self.tag)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self.arm_dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self.finger_qadr = [m.jnt_qposadr[m.joint(j).id] for j in ("panda/finger_joint1", "panda/finger_joint2")]
        self.finger_dadr = [m.jnt_dofadr[m.joint(j).id] for j in ("panda/finger_joint1", "panda/finger_joint2")]
        self.grip_site = m.site("panda/grip").id
        self.drawer_qadr = m.jnt_qposadr[m.joint("drawer_slide").id]
        self.drawer_act = m.actuator("drawer_act").id
        self.arm_act = [m.actuator(f"panda/actuator{i}").id for i in range(1, 8)]
        self.finger_act = m.actuator("panda/actuator8").id
        self.q = HOME_Q.copy()
        self.finger = 0.04
        self.held: str | None = None
        self.pick_origin = (0.0, 0.0)
        self.held_offset = np.zeros(3)
        self.drawer_target = 0.0
        self.time_since_frame = 0.0
        self._apply_arm()
        mujoco.mj_forward(m, self.data)
        self.settle(0.5, record=False)

    # ---------- low-level stepping ----------

    def _apply_arm(self) -> None:
        d = self.data
        d.qpos[self.arm_qadr] = self.q
        d.qvel[self.arm_dadr] = 0
        d.qpos[self.finger_qadr] = self.finger
        d.qvel[self.finger_dadr] = 0
        d.ctrl[self.arm_act] = self.q
        d.ctrl[self.finger_act] = self.finger / 0.04 * 255
        d.ctrl[self.drawer_act] = self.drawer_target

    def _carry(self) -> None:
        if self.held is None:
            return
        m, d = self.model, self.data
        jid = m.joint(f"{self.held}_free").id
        qa, da = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        d.qpos[qa : qa + 3] = d.site_xpos[self.grip_site] + self.held_offset
        d.qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
        d.qvel[da : da + 6] = 0

    def step(self, seconds: float, record: bool = True) -> None:
        n = max(1, int(round(seconds / self.model.opt.timestep)))
        for _ in range(n):
            self._apply_arm()
            mujoco.mj_kinematics(self.model, self.data)
            self._carry()
            mujoco.mj_step(self.model, self.data)
            self.time_since_frame += self.model.opt.timestep
            if record and self.on_frame and self.time_since_frame >= FRAME_DT:
                self.time_since_frame = 0.0
                self.on_frame(self)

    def settle(self, seconds: float = 0.4, record: bool = True) -> None:
        self.step(seconds, record)

    # ---------- kinematics ----------

    def _ik(self, target: np.ndarray, q0: np.ndarray) -> np.ndarray:
        """Damped least squares for the grip site: position plus 'pointing down'."""
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[:] = self.data.qpos
        q = q0.copy()
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        lo = m.jnt_range[[m.joint(j).id for j in ARM_JOINTS], 0]
        hi = m.jnt_range[[m.joint(j).id for j in ARM_JOINTS], 1]
        for _ in range(200):
            d.qpos[self.arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pos = d.site_xpos[self.grip_site]
            rot = d.site_xmat[self.grip_site].reshape(3, 3)
            err_p = target - pos
            # want site z axis = world -z and site x axis aligned with world y (fixed yaw)
            z_axis, x_axis = rot[:, 2], rot[:, 0]
            err_r = np.cross(z_axis, [0, 0, -1]) + np.cross(x_axis, [0, 1, 0])
            err = np.concatenate([err_p, 0.5 * err_r])
            if np.linalg.norm(err_p) < 1e-3 and np.linalg.norm(err_r) < 1e-2:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.grip_site)
            jac = np.vstack([jacp[:, self.arm_dadr], 0.5 * jacr[:, self.arm_dadr]])
            # null-space pull towards the home posture keeps the elbow up
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            null = np.eye(7) - np.linalg.pinv(jac) @ jac
            dq += null @ (0.05 * (HOME_Q - q))
            q = np.clip(q + dq, lo, hi)
        if np.linalg.norm(err_p) > 0.01:
            raise ActionError(f"target {np.round(target, 2).tolist()} is out of the arm's reach")
        return q

    def grip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.grip_site].copy()

    def move_to(self, target, speed: float = 0.35) -> None:
        """Straight-line Cartesian move of the grip site."""
        target = np.asarray(target, float)
        start = self.grip_pos()
        dist = np.linalg.norm(target - start)
        n = max(2, int(dist / speed / FRAME_DT))
        q = self.q
        path = []
        for i in range(1, n + 1):
            s = i / n
            s = 3 * s**2 - 2 * s**3  # ease in/out
            q = self._ik(start + s * (target - start), q)
            path.append(q)
        for q in path:
            self.q = q
            self.step(dist / speed / n)

    def set_gripper(self, width: float) -> None:
        start = self.finger
        for i in range(1, 11):
            self.finger = start + (width - start) * i / 10
            self.step(0.03)

    # ---------- world queries ----------

    def obj_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def drawer_open_amount(self) -> float:
        return float(self.data.qpos[self.drawer_qadr])

    def drawer_is_open(self) -> bool:
        return self.drawer_open_amount() > DRAWER_TRAVEL * 0.8

    def drawer_center(self) -> np.ndarray:
        return self.data.site("drawer_center").xpos.copy()

    def in_drawer(self, name: str) -> bool:
        p, c = self.obj_pos(name), self.drawer_center()
        ix, iy, _ = DRAWER_INNER
        return abs(p[0] - c[0]) < ix and abs(p[1] - c[1]) < iy and p[2] < c[2] + 0.12

    def in_box(self, name: str, xy, half: float) -> bool:
        p = self.obj_pos(name)
        return abs(p[0] - xy[0]) < half and abs(p[1] - xy[1]) < half and -0.01 < p[2] < 0.15

    def on_floor(self, name: str) -> bool:
        return self.obj_pos(name)[2] < -0.3

    def location_of(self, name: str) -> str:
        if self.held == name:
            return "held in the gripper"
        if self.on_floor(name):
            return "on the floor"
        if self.in_drawer(name):
            return "inside the drawer"
        if self.in_box(name, TRAY_POS, 0.08):
            return "on the tray"
        if self.in_box(name, BIN_POS, 0.07):
            return "in the waste bin"
        x, y, _ = self.obj_pos(name)
        side = "left" if y > 0.15 else "right" if y < -0.15 else "middle"
        depth = "far" if x > 0.5 else "near"
        edge = ""
        if TABLE_HALF[1] - abs(y) < 0.2:
            edge = f", close to the {('left' if y > 0 else 'right')} edge of the table"
        return f"on the table, {depth} {side}{edge}"

    def describe(self) -> dict:
        return {
            "objects": {n: self.location_of(n) for n in OBJECTS},
            "drawer": "open" if self.drawer_is_open() else "closed",
            "gripper": f"holding {self.held}" if self.held else "empty",
        }

    # ---------- primitives (the robot's tools) ----------

    def pick(self, name: str) -> str:
        if name not in OBJECTS:
            raise ActionError(f"unknown object '{name}'. Known objects: {', '.join(OBJECTS)}")
        if self.held:
            raise ActionError(f"the gripper is already holding {self.held}; place it first")
        if self.on_floor(name):
            raise ActionError(f"{name} is on the floor, out of reach")
        p = self.obj_pos(name)
        self.pick_origin = (float(p[0]), float(p[1]))
        hz = object_half_height(name)
        grasp_z = p[2] + max(hz - 0.03, 0.0)
        self.set_gripper(0.04)
        self.move_to([p[0], p[1], CARRY_Z])
        self.move_to([p[0], p[1], grasp_z], speed=0.2)
        self.set_gripper(0.026)
        self.held = name
        self.held_offset = self.obj_pos(name) - self.grip_pos()
        self.move_to([p[0], p[1], CARRY_Z], speed=0.25)
        return f"picked up {name}"

    def _location_xy_z(self, location: str) -> tuple[np.ndarray, float]:
        if location == "drawer":
            if not self.drawer_is_open():
                raise ActionError("the drawer is closed; open it first")
            c = self.drawer_center()
            return c[:2], c[2] + 0.005
        if location == "tray":
            return np.array(TRAY_POS), 0.008
        if location == "bin":
            return np.array(BIN_POS), 0.008
        raise ActionError(f"unknown location '{location}'. Known locations: {', '.join(LOCATIONS)}")

    def place(self, name: str, location: str) -> str:
        if self.held != name:
            raise ActionError(f"not holding {name}" + (f" (holding {self.held})" if self.held else ""))
        xy, surface = self._location_xy_z(location)
        hz = object_half_height(name)
        drop_z = surface + hz + 0.012 - self.held_offset[2]
        self.move_to([xy[0], xy[1], CARRY_Z])
        self.move_to([xy[0], xy[1], drop_z], speed=0.2)
        self.held = None
        self.set_gripper(0.04)
        self.move_to([xy[0], xy[1], CARRY_Z], speed=0.25)
        self.settle(0.3)
        return f"placed {name} in the {location}" if location != "tray" else f"placed {name} on the tray"

    def push(self, name: str, direction: str) -> str:
        if name not in OBJECTS:
            raise ActionError(f"unknown object '{name}'")
        if direction not in DIRECTIONS:
            raise ActionError(f"unknown direction '{direction}'. Use one of: {', '.join(DIRECTIONS)}")
        if self.held:
            raise ActionError(f"the gripper is holding {self.held}; place it first")
        if self.on_floor(name):
            raise ActionError(f"{name} is on the floor, out of reach")
        dx, dy = DIRECTIONS[direction]
        p = self.obj_pos(name)
        hz = object_half_height(name)
        contact_z = p[2] - hz + 0.03
        r = 0.06
        start = np.array([p[0] - dx * r, p[1] - dy * r, contact_z])
        self.set_gripper(0.0)
        self.move_to([start[0], start[1], CARRY_Z])
        self.move_to(start, speed=0.2)
        # carry the object along the table surface, then let go
        self.held = name
        self.held_offset = self.obj_pos(name) - self.grip_pos()
        end = start + np.array([dx, dy, 0.0]) * PUSH_DISTANCE
        self.move_to(end, speed=0.25)
        self.held = None
        self.move_to([end[0] - dx * 0.05, end[1] - dy * 0.05, CARRY_Z], speed=0.3)
        self.settle(1.0)
        if self.on_floor(name):
            return f"pushed {name} {direction}; it fell off the table"
        return f"pushed {name} {direction}"

    def _drawer_motion(self, target: float) -> None:
        h = self.data.site("drawer_handle_site").xpos.copy()
        self.set_gripper(0.04)
        self.move_to([h[0], h[1] + 0.02, h[2] + 0.12])
        self.move_to([h[0], h[1] + 0.02, h[2]], speed=0.2)
        self.set_gripper(0.0)
        start = self.drawer_target
        dy = target - start
        n = 30
        for i in range(1, n + 1):
            self.drawer_target = start + dy * i / n
            hp = self.data.site("drawer_handle_site").xpos
            self.q = self._ik(np.array([h[0], hp[1] + 0.02, h[2]]), self.q)
            self.step(FRAME_DT)
        self.settle(0.4)
        hp = self.data.site("drawer_handle_site").xpos
        self.set_gripper(0.04)
        self.move_to([hp[0], hp[1] + 0.06, hp[2] + 0.12], speed=0.3)

    def _with_free_gripper(self, action: Callable[[], None]) -> str:
        """Drawer skills need an empty gripper: a held object is set down where it
        was picked up, the drawer is moved, and the object is picked up again."""
        held = self.held
        if held is None:
            action()
            return ""
        x, y = self.pick_origin
        hz = object_half_height(held)
        self.move_to([x, y, CARRY_Z])
        self.move_to([x, y, hz + 0.012 - self.held_offset[2]], speed=0.2)
        self.held = None
        self.set_gripper(0.04)
        self.move_to([x, y, CARRY_Z], speed=0.25)
        self.settle(0.2)
        action()
        self.pick(held)
        return f" ({held} was set down for this and picked up again; still holding {held})"

    def open_drawer(self) -> str:
        if self.drawer_is_open():
            return "the drawer is already open"
        note = self._with_free_gripper(lambda: self._drawer_motion(DRAWER_TRAVEL))
        return "opened the drawer" + note

    def close_drawer(self) -> str:
        if self.drawer_open_amount() < 0.01:
            return "the drawer is already closed"
        note = self._with_free_gripper(lambda: self._drawer_motion(0.0))
        return "closed the drawer" + note
