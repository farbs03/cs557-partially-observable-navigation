#!/usr/bin/env bash
# Robustness evaluation: re-evaluate every trained run under corrupted lidar
# (no training). Results go to <RESULTS_DIR>/eval_<run>_<condition>.csv.
#
# Usage:
#   bash scripts/eval_grid.sh
#   EPISODES=50 MAX_PARALLEL=8 bash scripts/eval_grid.sh
#   CONDITIONS="noise0.2:--eval-noise 0.2;dropout0.5:--eval-dropout 0.5" bash scripts/eval_grid.sh
#
# Settings (defaults in brackets):
#   EPISODES [20]  MAX_PARALLEL [CPU count]  PYTHON [auto]
#   CONDITIONS ["noise0.1:--eval-noise 0.1;dropout0.2:--eval-dropout 0.2;failure0.1:--eval-failure 0.1"]
#              semicolon-separated "name:main.py flags" pairs
#   RUNS_DIR/RESULTS_DIR/LOG_DIR [runs/results/logs]
# Evaluations whose CSV already exists are skipped.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

EPISODES="${EPISODES:-20}"
CONDITIONS="${CONDITIONS:-noise0.1:--eval-noise 0.1;dropout0.2:--eval-dropout 0.2;failure0.1:--eval-failure 0.1}"

IFS=';' read -r -a COND_LIST <<< "$CONDITIONS"

for model in "$RUNS_DIR"/*/model.zip; do
    [ -f "$model" ] || { echo "no trained runs in $RUNS_DIR/"; exit 1; }
    run_dir="$(dirname "$model")"
    run="$(basename "$run_dir")"
    for cond in "${COND_LIST[@]}"; do
        cond_name="${cond%%:*}"
        cond_args="${cond#*:}"
        out="$RESULTS_DIR/eval_${run}_${cond_name}.csv"
        [ -f "$out" ] && continue
        wait_for_slot
        echo "eval $run $cond_name"
        # shellcheck disable=SC2086  # cond_args is intentionally word-split
        "$PYTHON" main.py --eval-only "$run_dir" --episodes "$EPISODES" \
            --results-csv "$out" $cond_args \
            > "$LOG_DIR/eval_${run}_${cond_name}.log" 2> "$LOG_DIR/eval_${run}_${cond_name}.err" &
    done
done
wait
echo "Robustness evals done. Next: python analyze.py"
