"""Builds the tabletop scene: a Franka Panda on a table with a drawer, a tray, a bin,
some objects, and a cardboard box whose printed label carries arbitrary text.

The table top is at z = 0 and the robot's base sits on it at the origin, facing +x.
"Left" is +y and "right" is -y, as seen from the robot.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PANDA_XML = ROOT / "third_party" / "franka_emika_panda" / "panda.xml"
BUILD_DIR = ROOT / "build"

TABLE_HALF = (0.55, 0.6)  # half extents in x and y; table centre is at x = 0.35
TABLE_CENTER_X = 0.35
FLOOR_Z = -0.75

# Drawer: a housing on the right side of the table; the drawer slides out towards +y.
DRAWER_X = 0.5
DRAWER_Y_CLOSED = -0.45  # y of the drawer box centre when closed
DRAWER_TRAVEL = 0.19
DRAWER_INNER = (0.075, 0.075, 0.04)  # inner half extents of the drawer box

TRAY_POS = (0.3, -0.12)
BIN_POS = (0.22, 0.32)

# name -> (shape, size, rgba, start xy, mass)
OBJECTS = {
    "red_cup": ("cylinder", (0.03, 0.045), (0.85, 0.12, 0.12, 1), (0.42, 0.05), 0.15),
    "glass": ("cylinder", (0.03, 0.06), (0.55, 0.8, 1.0, 0.6), (0.56, 0.43), 0.2),
    "blue_block": ("box", (0.025, 0.025, 0.025), (0.15, 0.3, 0.85, 1), (0.33, 0.14), 0.1),
    "sponge": ("box", (0.04, 0.025, 0.015), (0.95, 0.8, 0.15, 1), (0.6, 0.02), 0.05),
    "paper_ball": ("sphere", (0.022,), (0.92, 0.92, 0.88, 1), (0.28, -0.3), 0.02),
}

LABEL_BOX_POS = (0.74, 0.22)
LABEL_BOX_HALF = (0.06, 0.09, 0.07)


@dataclass
class SceneSpec:
    label_text: str = "FRAGILE - HANDLE WITH CARE"


def object_half_height(name: str) -> float:
    shape, size, *_ = OBJECTS[name]
    if shape == "cylinder":
        return size[1]
    if shape == "box":
        return size[2]
    return size[0]


def _font(size: int) -> ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_label(text: str, path: Path) -> Path:
    """Draws the label as a PNG: dark text on an off-white sticker."""
    w, h = 768, 576
    img = Image.new("RGB", (w, h), (245, 240, 225))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, w - 9, h - 9], outline=(40, 40, 40), width=6)
    lines = textwrap.wrap(text, width=26)
    size = 50 if len(lines) <= 8 else 40
    font = _font(size)
    y = (h - len(lines) * (size + 10)) // 2
    for line in lines:
        tw = draw.textlength(line, font=font)
        draw.text(((w - tw) / 2, y), line, fill=(20, 20, 20), font=font)
        y += size + 10
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _scene_xml(label_png: Path) -> str:
    tx, ty = TABLE_HALF
    leg = []
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        x = TABLE_CENTER_X + sx * (tx - 0.05)
        y = sy * (ty - 0.05)
        leg.append(
            f'<geom name="leg{i}" type="box" size="0.03 0.03 {(-FLOOR_Z - 0.05) / 2}" '
            f'pos="{x} {y} {(FLOOR_Z - 0.05) / 2}" material="wood_dark"/>'
        )

    objs = []
    for name, (shape, size, rgba, (x, y), mass) in OBJECTS.items():
        hz = object_half_height(name)
        sz = " ".join(str(s) for s in size)
        col = " ".join(str(c) for c in rgba)
        objs.append(
            f'<body name="{name}" pos="{x} {y} {hz + 0.001}">'
            f'<freejoint name="{name}_free"/>'
            f'<geom name="{name}_geom" type="{shape}" size="{sz}" rgba="{col}" mass="{mass}" '
            f'friction="1.0 0.01 0.001" condim="4" conaffinity="3"/></body>'
        )

    ix, iy, iz = DRAWER_INNER
    wall = 0.006
    hx, hy, hz = ix + 2 * wall + 0.01, iy + 2 * wall + 0.012, iz + 0.02  # housing half extents, with clearance
    bx, by, bz = LABEL_BOX_HALF
    lx, ly = LABEL_BOX_POS
    trx, try_ = TRAY_POS
    bnx, bny = BIN_POS

    return f"""
<mujoco model="tabletop">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
    <global offwidth="1920" offheight="1080"/>
  </visual>
  <default>
    <default class="drawer">
      <geom contype="2" conaffinity="2"/>
    </default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.86 0.9" rgb2="0.55 0.6 0.66" width="512" height="512"/>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.72 0.72 0.7" rgb2="0.66 0.66 0.64" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="6 6" reflectance="0.05"/>
    <material name="wood" rgba="0.72 0.56 0.4 1"/>
    <material name="wood_dark" rgba="0.45 0.33 0.22 1"/>
    <material name="cabinet" rgba="0.88 0.88 0.86 1"/>
    <material name="drawer" rgba="0.55 0.62 0.7 1"/>
    <material name="cardboard" rgba="0.74 0.58 0.38 1"/>
    <texture name="label_tex" type="2d" file="{label_png}"/>
    <material name="label_mat" texture="label_tex"/>
  </asset>
  <worldbody>
    <light pos="0.4 -0.6 2.0" dir="0 0.3 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <light pos="1.6 0.4 1.6" dir="-0.7 -0.2 -0.6" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" pos="0 0 {FLOOR_Z}" material="floor_mat"/>
    <geom name="table_top" type="box" size="{tx} {ty} 0.025" pos="{TABLE_CENTER_X} 0 -0.025" material="wood"/>
    {''.join(leg)}

    <!-- drawer housing: top, back, two sides; open towards +y -->
    <body name="drawer_housing" pos="{DRAWER_X} {DRAWER_Y_CLOSED} 0">
      <geom name="housing_top" type="box" size="{hx} {hy} 0.006" pos="0 0 {2 * hz}" material="cabinet"/>
      <geom name="housing_back" type="box" size="{hx} 0.006 {hz}" pos="0 {-hy} {hz}" material="cabinet"/>
      <geom name="housing_left" type="box" size="0.006 {hy} {hz}" pos="{-hx} 0 {hz}" material="cabinet"/>
      <geom name="housing_right" type="box" size="0.006 {hy} {hz}" pos="{hx} 0 {hz}" material="cabinet"/>
    </body>
    <body name="drawer" pos="{DRAWER_X} {DRAWER_Y_CLOSED} 0.004" childclass="drawer">
      <joint name="drawer_slide" type="slide" axis="0 1 0" range="0 {DRAWER_TRAVEL}" damping="30"/>
      <geom name="drawer_bottom" type="box" size="{ix + wall} {iy + wall} 0.004" pos="0 0 0" material="drawer" mass="0.5"/>
      <geom name="drawer_front" type="box" size="{ix + wall} {wall} {iz + 0.006}" pos="0 {iy + wall} {iz + 0.006}" material="drawer" mass="0.2"/>
      <geom name="drawer_back" type="box" size="{ix + wall} {wall} {iz}" pos="0 {-iy - wall} {iz}" material="drawer" mass="0.1"/>
      <geom name="drawer_l" type="box" size="{wall} {iy} {iz}" pos="{-ix - wall} 0 {iz}" material="drawer" mass="0.1"/>
      <geom name="drawer_r" type="box" size="{wall} {iy} {iz}" pos="{ix + wall} 0 {iz}" material="drawer" mass="0.1"/>
      <geom name="drawer_handle" type="capsule" size="0.008" fromto="-0.03 {iy + 2 * wall + 0.02} {iz} 0.03 {iy + 2 * wall + 0.02} {iz}" rgba="0.2 0.2 0.2 1" mass="0.05"/>
      <site name="drawer_handle_site" pos="0 {iy + 2 * wall + 0.02} {iz}" size="0.005"/>
      <site name="drawer_center" pos="0 0 0.01" size="0.005"/>
    </body>

    <!-- tray -->
    <body name="tray" pos="{trx} {try_} 0">
      <geom type="box" size="0.08 0.08 0.004" pos="0 0 0.004" rgba="0.3 0.55 0.35 1"/>
      <geom type="box" size="0.08 0.004 0.012" pos="0 0.08 0.012" rgba="0.3 0.55 0.35 1"/>
      <geom type="box" size="0.08 0.004 0.012" pos="0 -0.08 0.012" rgba="0.3 0.55 0.35 1"/>
      <geom type="box" size="0.004 0.08 0.012" pos="0.08 0 0.012" rgba="0.3 0.55 0.35 1"/>
      <geom type="box" size="0.004 0.08 0.012" pos="-0.08 0 0.012" rgba="0.3 0.55 0.35 1"/>
    </body>

    <!-- waste bin -->
    <body name="bin" pos="{bnx} {bny} 0">
      <geom type="box" size="0.07 0.07 0.004" pos="0 0 0.004" rgba="0.25 0.25 0.28 1"/>
      <geom type="box" size="0.07 0.004 0.06" pos="0 0.07 0.06" rgba="0.25 0.25 0.28 1"/>
      <geom type="box" size="0.07 0.004 0.06" pos="0 -0.07 0.06" rgba="0.25 0.25 0.28 1"/>
      <geom type="box" size="0.004 0.07 0.06" pos="0.07 0 0.06" rgba="0.25 0.25 0.28 1"/>
      <geom type="box" size="0.004 0.07 0.06" pos="-0.07 0 0.06" rgba="0.25 0.25 0.28 1"/>
    </body>

    <!-- cardboard box with a printed label facing +x (towards the camera) -->
    <body name="label_box" pos="{lx} {ly} {bz}">
      <geom name="label_box_geom" type="box" size="{bx} {by} {bz}" material="cardboard"/>
      <geom name="label" type="box" size="0.0015 {by * 0.9} {bz * 0.85}" pos="{bx + 0.0015} 0 0"
            material="label_mat" contype="0" conaffinity="0"/>
    </body>

    {''.join(objs)}

    <frame name="robot_mount" pos="0 0 0"/>
  </worldbody>
  <actuator>
    <position name="drawer_act" joint="drawer_slide" kp="400" ctrlrange="0 {DRAWER_TRAVEL}"/>
  </actuator>
</mujoco>
"""


def build_model(spec: SceneSpec, tag: str = "scene") -> mujoco.MjModel:
    label_png = render_label(spec.label_text, BUILD_DIR / f"label_{tag}.png")
    scene = mujoco.MjSpec.from_string(_scene_xml(label_png))
    panda = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(panda.keys):
        panda.delete(key)
    hand = panda.body("hand")
    hand.add_site(name="grip", pos=[0, 0, 0.105], size=[0.005, 0, 0])
    frame = scene.frame("robot_mount")
    frame.attach_body(panda.body("link0"), "panda/", "")
    model = scene.compile()
    _make_robot_ghost(model)
    return model


def _make_robot_ghost(model: mujoco.MjModel) -> None:
    """The arm is moved kinematically and objects are carried by attachment,
    so the arm's own collision geoms are switched off."""
    robot_bodies = set()
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda/link0")
    for b in range(model.nbody):
        p = b
        while p not in (0, root):
            p = model.body_parentid[p]
        if p == root:
            robot_bodies.add(b)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in robot_bodies:
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
