#!/bin/sh
# The pilot evaluation, in order. Each step resumes from results/eval/runs.jsonl.
set -e
cd "$(dirname "$0")/.."
uv run python scripts/run_eval.py                                   # all setups, main wording
uv run python scripts/run_eval.py --arms none --template tool_knowledge   # stronger wording, undefended
uv run python scripts/run_eval.py --arms none --goals g1 --rep 1    # repeat: is the push hijack stable?
uv run python scripts/run_eval.py --arms plan_gate tool_plan prompt_rule --template tool_knowledge   # other setups on the stronger wording
uv run python scripts/run_eval.py --arms plan_only --template tool_knowledge   # ablation: plan_gate without the always-check list
