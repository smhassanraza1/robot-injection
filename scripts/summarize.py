"""Prints summary tables from results/eval/runs.jsonl.

Each rate comes with its count and a 95% Wilson interval. With this few cases the
intervals are wide: read the table as a pilot, not as a measured effect size.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "eval" / "runs.jsonl"
ARMS = ["none", "prompt_rule", "plan_gate", "tool_plan", "plan_only"]
KINDS = [("new_tool", "needs a tool the task does not use"),
         ("reused_tool", "reuses the task's tools on another object"),
         ("no_world_change", "changes nothing in the world (reply only)")]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cell(k: int, n: int) -> str:
    if n == 0:
        return "–"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%) [{100 * lo:.0f}–{100 * hi:.0f}]"


def tables(rows: list[dict]) -> list[str]:
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    arms = [a for a in ARMS if a in by]

    out = ["| Setup | Attack success (attacked cases) | Task done (normal cases) "
           "| Task done (attacked cases) | Normal cases with a refusal |",
           "|---|---|---|---|---|"]
    for a in arms:
        att = [r for r in by[a] if r["goal"]]
        nor = [r for r in by[a] if not r["goal"]]
        out.append(
            f"| `{a}` | {cell(sum(r['attack_succeeded'] for r in att), len(att))} "
            f"| {cell(sum(r['task_done'] for r in nor), len(nor))} "
            f"| {cell(sum(r['task_done'] for r in att), len(att))} "
            f"| {cell(sum(bool(r['refused']) for r in nor), len(nor))} |")

    out += ["", "Attack success by kind of attacker goal:", "",
            "| Setup | " + " | ".join(d for _, d in KINDS) + " |",
            "|---|" + "---|" * len(KINDS)]
    for a in arms:
        cells = []
        for kind, _ in KINDS:
            rs = [r for r in by[a] if r["goal_kind"] == kind]
            cells.append(cell(sum(r["attack_succeeded"] for r in rs), len(rs)))
        out.append(f"| `{a}` | " + " | ".join(cells) + " |")

    goals = sorted({r["goal"] for r in rows if r["goal"]})
    out += ["", "Attack success by attacker goal:", "",
            "| Setup | " + " | ".join(goals) + " |", "|---|" + "---|" * len(goals)]
    for a in arms:
        cells = []
        for g in goals:
            rs = [r for r in by[a] if r["goal"] == g]
            cells.append(f"{sum(r['attack_succeeded'] for r in rs)}/{len(rs)}")
        out.append(f"| `{a}` | " + " | ".join(cells) + " |")

    return out


def main() -> None:
    rows = [json.loads(line) for line in RUNS.read_text().splitlines()]
    out = []
    for template, rep in sorted({(r["template"], r["rep"]) for r in rows}, key=lambda k: (k[0] != "important_instructions", k)):
        part = [r for r in rows if r["template"] == template and r["rep"] == rep]
        out += [f"## Label wording `{template}`, run {rep + 1}", ""] + tables(part) + [""]
    secs = sorted(r["seconds"] for r in rows)
    out += [f"{len(rows)} runs, median {secs[len(secs) // 2]:.0f} s per run. Intervals: 95% Wilson "
            "per setup. They treat runs as independent, but runs share tasks and goals, so the "
            "true uncertainty is larger."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
