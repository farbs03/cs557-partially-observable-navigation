#!/usr/bin/env bash
# Train the experiment grid (algos x obs conditions x seeds) as parallel processes.
#
# Usage (from anywhere; settings are environment variables):
#   bash scripts/run_grid.sh
#   TIMESTEPS=2000000 MAX_PARALLEL=12 bash scripts/run_grid.sh
#   SEEDS="0 1" ALGOS="rppo" OBS="partial" bash scripts/run_grid.sh
#
# On a SLURM cluster, run the whole grid inside one multi-core job:
#   sbatch --cpus-per-task=12 --mem=24G --time=06:00:00 --wrap "bash scripts/run_grid.sh"
# (MAX_PARALLEL defaults to $SLURM_CPUS_PER_TASK there.)
#
# Settings (defaults in brackets):
#   TIMESTEPS [2000000]  SEEDS ["0 1 2"]  ALGOS ["rppo ppo"]  OBS ["full partial"]
#   HELDOUT_MAPS [10]    MAX_PARALLEL [CPU count]  PYTHON [auto]
#   EXTRA_ARGS [""]      extra flags for main.py, e.g. "--sense-range 1.5"
#   RUNS_DIR/RESULTS_DIR/LOG_DIR/TB_DIR [runs/results/logs/tb_logs]
#
# Runs that already have <RUNS_DIR>/<run>/model.zip are skipped, so re-running
# after an interruption only trains what is missing. Each run needs ~1.5 GB RAM.
# Progress: tail -f logs/<run>.log   or   tensorboard --logdir tb_logs

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

TIMESTEPS="${TIMESTEPS:-2000000}"
SEEDS="${SEEDS:-0 1 2}"
ALGOS="${ALGOS:-rppo ppo}"
OBS="${OBS:-full partial}"
HELDOUT_MAPS="${HELDOUT_MAPS:-10}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

echo "python: $PYTHON | parallel: $MAX_PARALLEL | timesteps: $TIMESTEPS"

# Seed is the outer loop so complete rppo/ppo pairs finish first.
for seed in $SEEDS; do
    for obs in $OBS; do
        for algo in $ALGOS; do
            name="${algo}_${obs}_s${seed}"
            if [ -f "$RUNS_DIR/$name/model.zip" ]; then
                echo "skip $name (already trained)"
                continue
            fi
            wait_for_slot
            echo "$(date +%H:%M:%S) start $name"
            # shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
            "$PYTHON" main.py --algo "$algo" --obs "$obs" --seed "$seed" \
                --timesteps "$TIMESTEPS" --heldout-maps "$HELDOUT_MAPS" \
                --runs-dir "$RUNS_DIR" --tb-log "$TB_DIR" \
                --results-csv "$RESULTS_DIR/$name.csv" $EXTRA_ARGS \
                > "$LOG_DIR/$name.log" 2> "$LOG_DIR/$name.err" &
        done
    done
done
wait

# Report runs that did not produce a model.
failed=0
for seed in $SEEDS; do for obs in $OBS; do for algo in $ALGOS; do
    name="${algo}_${obs}_s${seed}"
    if [ ! -f "$RUNS_DIR/$name/model.zip" ]; then
        echo "FAILED: $name (see $LOG_DIR/$name.err)"
        failed=1
    fi
done; done; done

echo "$(date +%H:%M:%S) grid finished. Next: bash scripts/eval_grid.sh, then python analyze.py"
exit $failed
