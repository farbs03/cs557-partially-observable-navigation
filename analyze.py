"""Aggregate experiment results into tables and learning-curve figures.

Usage:
    python analyze.py                      # reads results/*.csv, runs/, tb_logs/
    python analyze.py --results results --runs runs --tb tb_logs --out figures

Outputs:
    results/summary.md          mean ± std across seeds per (algo, train obs, eval, map)
                                + paired RecurrentPPO − PPO differences per seed
    figures/curve_<metric>.png  learning curves, mean ± std band across seeds
"""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

METRICS = ["goals_mean", "cost_mean", "collision_rate", "contact_steps_mean", "return_mean"]
CURVE_TAGS = {
    "episode/goals": "Goals reached per episode",
    "episode/cost": "Pillar-contact cost per episode",
    "episode/collision": "Fraction of episodes with a collision",
    "rollout/ep_rew_mean": "Episode return (shaped)",
}
# Color = algorithm, line style = observation condition (composite encoding).
ALGO_COLORS = {"rppo": "#257de0", "ppo": "#f47230"}
ALGO_NAMES = {"rppo": "RecurrentPPO (LSTM)", "ppo": "PPO (MLP)", "random": "Random"}
OBS_STYLES = {"full": "-", "partial": "--"}


def read_results(results_dir):
    """Load all result CSVs; later rows replace earlier ones for the same eval."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                for key in METRICS:
                    row[key] = float(row[key])
                key = (row["run_name"], row["eval_condition"], row["map"])
                rows[key] = row
    return list(rows.values())


def fmt(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f}"


def summary_tables(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["train_obs"], row["eval_condition"], row["map"], row["algo"])].append(row)

    lines = ["## Results (mean ± std across seeds; one value per seed = one map)", "",
             "| train obs | eval | map | algo | seeds | goals/ep | cost/ep | collision rate "
             "| contact steps | return |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    order = {"rppo": 0, "ppo": 1, "random": 2}
    for (obs, cond, map_type, algo) in sorted(
            groups, key=lambda k: (k[2], k[1] != "clean", k[1], k[0], order.get(k[3], 9))):
        g = groups[(obs, cond, map_type, algo)]
        lines.append(
            f"| {obs} | {cond} | {map_type} | {ALGO_NAMES.get(algo, algo)} | {len(g)} | "
            + " | ".join(fmt([r[m] for r in g]) for m in METRICS) + " |"
        )

    # Paired comparison on the same seed (= same map): RecurrentPPO minus PPO.
    by_seed = defaultdict(dict)
    for row in rows:
        if row["algo"] in ("rppo", "ppo"):
            by_seed[(row["train_obs"], row["eval_condition"], row["map"], row["seed"])][row["algo"]] = row
    paired = defaultdict(list)
    for (obs, cond, map_type, seed), algos in by_seed.items():
        if "rppo" in algos and "ppo" in algos:
            paired[(obs, cond, map_type)].append((
                seed,
                algos["rppo"]["goals_mean"] - algos["ppo"]["goals_mean"],
                algos["rppo"]["cost_mean"] - algos["ppo"]["cost_mean"],
            ))
    lines += ["", "## Paired difference, RecurrentPPO − PPO (same seed / map)", "",
              "| train obs | eval | map | seeds | Δ goals/ep | Δ cost/ep | per-seed Δ goals |",
              "|---|---|---|---|---|---|---|"]
    for key in sorted(paired, key=lambda k: (k[2], k[1] != "clean", k[1], k[0])):
        diffs = sorted(paired[key])
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {len(diffs)} | "
            f"{fmt([d[1] for d in diffs])} | {fmt([d[2] for d in diffs])} | "
            + ", ".join(f"s{d[0]}: {d[1]:+.2f}" for d in diffs) + " |"
        )
    return "\n".join(lines) + "\n"


def read_curves(runs_dir, tb_dir):
    """Return {(algo, obs): [(steps, {tag: values})]} from TensorBoard logs."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    curves = defaultdict(list)
    for meta_path in glob.glob(os.path.join(runs_dir, "*", "model_meta.json")):
        with open(meta_path) as f:
            meta = json.load(f)
        name = meta["run_name"]
        tb_runs = sorted(glob.glob(os.path.join(tb_dir, f"{name}_*")),
                         key=lambda p: int(p.rsplit("_", 1)[-1]))
        if not tb_runs:
            continue
        acc = EventAccumulator(tb_runs[-1], size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags()["scalars"]
        series = {}
        for tag in CURVE_TAGS:
            if tag in tags:
                events = acc.Scalars(tag)
                series[tag] = (np.array([e.step for e in events]),
                               np.array([e.value for e in events]))
        curves[(meta["algo"], meta.get("obs", "partial"))].append(series)
    return curves


def smooth(values, window=5):
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_curves(curves, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    written = []
    for tag, title in CURVE_TAGS.items():
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        plotted = False
        for (algo, obs) in sorted(curves, key=lambda k: (k[1], k[0] != "rppo")):
            runs = [r[tag] for r in curves[(algo, obs)] if tag in r and len(r[tag][0]) > 1]
            if not runs:
                continue
            start = max(steps[0] for steps, _ in runs)
            end = min(steps[-1] for steps, _ in runs)
            grid = np.linspace(start, end, 200)
            ys = np.stack([np.interp(grid, s, smooth(v)) for s, v in runs])
            mean = ys.mean(axis=0)
            color = ALGO_COLORS.get(algo, "#6a4ce2")
            ax.plot(grid, mean, color=color, linestyle=OBS_STYLES.get(obs, ":"),
                    linewidth=2, label=f"{ALGO_NAMES.get(algo, algo)}, {obs} obs (n={len(runs)})")
            if len(runs) > 1:
                std = ys.std(axis=0)
                low = mean - std
                if tag != "rollout/ep_rew_mean":     # counts/rates can't go below 0
                    low = np.maximum(low, 0.0)
                ax.fill_between(grid, low, mean + std, color=color, alpha=0.12,
                                linewidth=0)
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set_title(title, loc="left", fontsize=11, color="#1a1a1a")
        ax.set_xlabel("Environment steps", color="#555555")
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors="#555555", labelsize=9)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        path = os.path.join(out_dir, f"curve_{tag.split('/')[-1]}.png")
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--tb", default="tb_logs")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    rows = read_results(args.results)
    if rows:
        text = summary_tables(rows)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
        print(text)
        with open(os.path.join(args.results, "summary.md"), "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(f"No result CSVs found in {args.results}/")

    written = plot_curves(read_curves(args.runs, args.tb), args.out)
    for path in written:
        print("wrote", path)
    if not written:
        print(f"No learning curves written: need runs in {args.runs}/ with at least "
              f"2 logged points each in {args.tb}/ (runs log every 4096 steps).")


if __name__ == "__main__":
    main()
