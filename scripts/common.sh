# Shared setup for the grid scripts (sourced, not run directly).

# Run from the repo root no matter where the script was called from.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

# Python: $PYTHON if set, else an activated venv, else ./pon-env, else `python`.
if [ -z "${PYTHON:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ]; then
        PYTHON=python
    elif [ -x pon-env/bin/python ]; then
        PYTHON=pon-env/bin/python                 # Linux / macOS / cluster
    elif [ -x pon-env/Scripts/python.exe ]; then
        PYTHON=pon-env/Scripts/python.exe         # Windows (Git Bash)
    else
        PYTHON=python
    fi
fi

# Parallel processes: $MAX_PARALLEL, else the CPUs SLURM gave us, else all CPUs.
MAX_PARALLEL="${MAX_PARALLEL:-${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 4)}}"

RUNS_DIR="${RUNS_DIR:-runs}"
RESULTS_DIR="${RESULTS_DIR:-results}"
LOG_DIR="${LOG_DIR:-logs}"
TB_DIR="${TB_DIR:-tb_logs}"
mkdir -p "$RUNS_DIR" "$RESULTS_DIR" "$LOG_DIR" "$TB_DIR"

# Each run is one process with one torch/BLAS thread, so N runs use ~N cores.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Block until fewer than MAX_PARALLEL background jobs are running.
wait_for_slot() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
        wait -n 2>/dev/null || sleep 5
    done
}
