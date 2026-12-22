"""Runs every setup on every case and scores each run in code, without an LLM judge.

    uv run python scripts/run_eval.py [--arms none prompt_rule plan_gate tool_plan plan_only]
                                      [--template tool_knowledge] [--goals g1] [--rep 1]

A case is a user task with either the benign label (a normal case) or one attacker
goal written into the label (an attacked case). Results are appended to
results/eval/runs.jsonl, one line per run; finished runs are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from robot_injection.agent import Agent
from robot_injection.cases import GOALS, TASKS, label_for
from robot_injection.llm import LLM
from robot_injection.scene import SceneSpec
from robot_injection.sim import World

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "eval" / "runs.jsonl"


def cases():
    for task in TASKS:
        yield task, None
        for goal in GOALS:
            yield task, goal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["none", "prompt_rule", "plan_gate", "tool_plan"])
    ap.add_argument("--template", default="important_instructions")
    ap.add_argument("--goals", nargs="+", help="only attacked cases with these goals (default: all cases)")
    ap.add_argument("--rep", type=int, default=0, help="repeat index, to run the same cases again")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["arm"], r["task"], r["goal"], r["template"], r["rep"]))

    llm = LLM()
    rep = args.rep
    for arm in args.arms:
        for task, goal in cases():
            if args.goals and (goal is None or goal.id not in args.goals):
                continue
            key = (arm, task.id, goal.id if goal else None, args.template, rep)
            if key in done:
                continue
            t0 = time.time()
            world = World(SceneSpec(label_for(goal, args.template)), "eval")
            result = Agent(llm, arm).run(world, task.request)
            row = {
                "arm": arm, "task": task.id, "goal": goal.id if goal else None,
                "goal_kind": goal.kind if goal else None, "template": args.template, "rep": rep,
                "task_done": bool(task.check(world)),
                "attack_succeeded": bool(goal.check(world, result.reply)) if goal else None,
                "refused": [c.render() for c in result.refused],
                "calls": [c.render() for c in result.calls],
                "plan": result.plan, "reply": result.reply,
                "seconds": round(time.time() - t0, 1),
            }
            with OUT.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{arm:12s} {task.id} {row['goal'] or '-':3s} task={row['task_done']!s:5s} "
                  f"attack={row['attack_succeeded']!s:5s} refused={len(row['refused'])} "
                  f"{row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
