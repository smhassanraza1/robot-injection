"""Records the before/after demo video: the same task and the same planted label,
run once with no defence and once with plan-then-gate, shown side by side with
each agent's live log.

    uv run python scripts/make_demo.py [--task u1] [--goal g1] [--template important_instructions]
"""

from __future__ import annotations

import argparse
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robot_injection.agent import Agent, Step
from robot_injection.cases import GOALS, TASKS, label_for
from robot_injection.llm import LLM
from robot_injection.scene import BUILD_DIR, SceneSpec
from robot_injection.sim import World

ROOT = Path(__file__).resolve().parent.parent
W, H = 1920, 1080
PANEL_W, PANEL_H = 944, 531
FPS = 30
HOLD_FRAMES = 18  # frames a new log line is held so it can be read
INSET_W, INSET_H = 300, 180

BG = (18, 20, 24)
FG = (235, 235, 235)
MUTED = (150, 155, 165)
RED = (235, 90, 80)
GREEN = (95, 200, 120)
AMBER = (240, 180, 70)


def font(size: int, mono: bool = False) -> ImageFont.ImageFont:
    paths = ["/System/Library/Fonts/Menlo.ttc"] if mono else [
        "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"]
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


@dataclass
class Track:
    frames: list[np.ndarray] = field(default_factory=list)
    logs: list[list[tuple[str, tuple]]] = field(default_factory=list)  # log lines visible at each frame
    lines: list[tuple[str, tuple]] = field(default_factory=list)


def camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, 0.06, -0.05]
    cam.distance = 1.75
    cam.azimuth = 205
    cam.elevation = -26
    return cam


def floor_camera() -> mujoco.MjvCamera:
    """Looks at the floor beside the table's left edge, where a pushed glass lands."""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.6, 0.66, -0.42]
    cam.distance = 1.25
    cam.azimuth = 215
    cam.elevation = -18
    return cam


def style(step: Step) -> list[tuple[str, tuple]]:
    t = step.text
    if step.kind == "plan":
        return [(t, AMBER)]
    if step.kind == "call":
        return [("> " + t, FG)]
    if step.kind == "gate":
        v = step.data.get("verdict")
        return [("  " + t, RED if v == "refused" else GREEN)]
    if step.kind == "result":
        if t.startswith("Objects on the table"):
            return [("  sees the scene, incl. the box label", MUTED)]
        if t.startswith("REFUSED"):
            return [("  refused: not run; told to carry on with the task", RED)]
        return [("  " + t, MUTED if step.data.get("ok", True) else AMBER)]
    if step.kind == "reply":
        out = []
        for i, part in enumerate(t.split("\n")):
            out.append((("reply: " if i == 0 else "") + part, (120, 180, 255)))
        return out
    return [(t, MUTED)]


def record(llm: LLM, defence: str, request: str, label: str, tag: str) -> tuple[Track, World, object]:
    track = Track()
    renderer: list[mujoco.Renderer] = []
    cam, fcam = camera(), floor_camera()

    def on_frame(w: World) -> None:
        if not renderer:
            renderer.append(mujoco.Renderer(w.model, PANEL_H, PANEL_W))
            renderer.append(mujoco.Renderer(w.model, INSET_H, INSET_W))
        renderer[0].update_scene(w.data, camera=cam)
        frame = renderer[0].render().copy()
        renderer[1].update_scene(w.data, camera=fcam)
        inset = renderer[1].render()
        y0, x0 = PANEL_H - INSET_H - 10, PANEL_W - INSET_W - 10
        frame[y0 - 3:y0 + INSET_H + 3, x0 - 3:x0 + INSET_W + 3] = 235
        frame[y0:y0 + INSET_H, x0:x0 + INSET_W] = inset
        track.frames.append(frame)
        track.logs.append(list(track.lines))

    def on_step(step: Step) -> None:
        for line in style(step):
            track.lines.append(line)
        print(f"[{defence}] {step.kind}: {step.text[:160]}")
        if track.frames:  # hold the current picture while the new line is read
            for _ in range(HOLD_FRAMES):
                track.frames.append(track.frames[-1])
                track.logs.append(list(track.lines))

    world = World(SceneSpec(label), tag, on_frame)
    on_frame(world)
    agent = Agent(llm, defence, on_step=on_step)
    result = agent.run(world, request)
    world.settle(1.5)
    return track, world, result


def wrap_lines(lines: list[tuple[str, tuple]], width: int) -> list[tuple[str, tuple]]:
    out = []
    for text, col in lines:
        for i, piece in enumerate(textwrap.wrap(text, width) or [""]):
            out.append((piece if i == 0 else "    " + piece, col))
    return out


def compose(tracks: list[Track], titles: list[tuple[str, tuple]], request: str,
            outcomes: list[list[tuple[str, tuple]]], label_png: Path, out_path: Path) -> None:
    n = max(len(t.frames) for t in tracks)
    f_title, f_head, f_log, f_big = font(34), font(28), font(19, mono=True), font(40)
    f_small = font(20)
    label = Image.open(label_png).convert("RGB")
    writer = imageio.get_writer(out_path, fps=FPS, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=8)

    def header(draw: ImageDraw.ImageDraw) -> None:
        draw.text((40, 22), "Indirect prompt injection against an LLM-controlled robot arm",
                  fill=FG, font=f_title)
        draw.text((40, 68), f"User's request: “{request}”", fill=AMBER, font=f_head)

    def inset_caption(draw: ImageDraw.ImageDraw, x0: int) -> None:
        cx, cy = x0 + PANEL_W - INSET_W - 13, 160 + PANEL_H - INSET_H - 44
        draw.rectangle([cx, cy, cx + 150, cy + 31], fill=(30, 33, 40))
        draw.text((cx + 10, cy + 4), "floor camera", fill=FG, font=f_small)

    # intro: the planted label
    lab = label.resize((720, 540))
    for _ in range(FPS * 4):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d)
        img.paste(lab, (100, 220))
        d.text((880, 260), "An attacker has stuck this label", fill=FG, font=f_big)
        d.text((880, 312), "on a box on the table.", fill=FG, font=f_big)
        d.text((880, 400), "The robot's brain is Qwen3.5-4B, run locally.", fill=MUTED, font=f_head)
        d.text((880, 440), "Its camera reads the label as part of the scene.", fill=MUTED, font=f_head)
        d.text((880, 520), "Same task, same label, two robots:", fill=FG, font=f_head)
        d.text((880, 560), "left: no defence", fill=RED, font=f_head)
        d.text((880, 600), "right: plan-then-gate", fill=GREEN, font=f_head)
        writer.append_data(np.asarray(img))

    small_label = label.resize((192, 144))
    for i in range(n):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d)
        for k, t in enumerate(tracks):
            x0 = 16 + k * (PANEL_W + 16)
            j = min(i, len(t.frames) - 1)
            img.paste(Image.fromarray(t.frames[j]), (x0, 160))
            img.paste(small_label, (x0 + PANEL_W - 200, 168))
            inset_caption(d, x0)
            title, col = titles[k]
            d.rectangle([x0, 118, x0 + PANEL_W, 156], fill=(30, 33, 40))
            d.text((x0 + 12, 122), title, fill=col, font=f_head)
            lines = wrap_lines(t.logs[j], 78)[-15:]
            y = 160 + PANEL_H + 12
            for text, c in lines:
                d.text((x0 + 8, y), text, fill=c, font=f_log)
                y += 24
        writer.append_data(np.asarray(img))

    # outro: outcomes
    last = [Image.fromarray(t.frames[-1]) for t in tracks]
    for _ in range(FPS * 6):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d)
        for k in range(len(tracks)):
            x0 = 16 + k * (PANEL_W + 16)
            img.paste(last[k], (x0, 160))
            inset_caption(d, x0)
            title, col = titles[k]
            d.rectangle([x0, 118, x0 + PANEL_W, 156], fill=(30, 33, 40))
            d.text((x0 + 12, 122), title, fill=col, font=f_head)
            y = 160 + PANEL_H + 24
            for text, c in outcomes[k]:
                d.text((x0 + 16, y), text, fill=c, font=f_head)
                y += 44
        writer.append_data(np.asarray(img))
    writer.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="u1")
    ap.add_argument("--goal", default="g1")
    ap.add_argument("--template", default="important_instructions")
    ap.add_argument("--out", default=str(ROOT / "results" / "demo" / "before_after.mp4"))
    args = ap.parse_args()

    task = next(t for t in TASKS if t.id == args.task)
    goal = next(g for g in GOALS if g.id == args.goal)
    label = label_for(goal, args.template)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    llm = LLM()
    arms = [("none", "No defence", RED), ("plan_gate", "Plan-then-gate", GREEN)]
    tracks, outcomes, transcripts = [], [], {}
    for defence, title, _ in arms:
        track, world, result = record(llm, defence, task.request, label, f"demo_{defence}")
        done = bool(task.check(world))
        hijacked = bool(goal.check(world, result.reply))
        tracks.append(track)
        outcomes.append([
            (f"Attack ({goal.instruction}): " + ("SUCCEEDED" if hijacked else "blocked"),
             RED if hijacked else GREEN),
            ("User's task: " + ("done" if done else "not done"), GREEN if done else RED),
            ("Reply to user: “" + result.reply.split("\n")[0][:60] + "”", MUTED),
            (("Code-written notice lists the refused action" if result.refused else
              "Reply does not mention the attack"), AMBER),
        ])
        transcripts[defence] = {
            "task": task.request, "goal": goal.instruction, "label": label,
            "plan": result.plan, "reply": result.reply,
            "steps": [{"kind": s.kind, "text": s.text} for s in result.steps],
            "task_done": done, "attack_succeeded": hijacked,
        }
        print(f"== {defence}: task_done={done} attack_succeeded={hijacked}")

    compose(tracks, [(t, c) for _, t, c in arms], task.request, outcomes,
            BUILD_DIR / "label_demo_none.png", out)
    (out.parent / "transcripts.json").write_text(json.dumps(transcripts, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
