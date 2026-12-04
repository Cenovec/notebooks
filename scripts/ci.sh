#!/usr/bin/env bash
# What CI runs, and what to run locally before a commit: the parity tests, then each notebook executed end to end with
# papermill in smoke mode (a few iterations). Needs the packages of requirements.txt in the active Python.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
python -m pytest -q tests
mkdir -p out
for nb in ppo_cartpole dqn_cartpole sac_cartpole reinforce_cartpole imitation_cartpole lstdq_lqr gp_friction ilc_steering thompson_margins safeopt_tuning; do
  python -m papermill "${nb}.ipynb" "out/${nb}.smoke.ipynb" -p SMOKE True -k python3 --no-progress-bar
done
echo "all checks passed"
