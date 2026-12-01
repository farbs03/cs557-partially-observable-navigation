"""Command-line entry point for PPO / RecurrentPPO training and evaluation.

Examples:
    # Train + evaluate one run (model goes to runs/rppo_partial_s0/model.zip)
    python main.py --algo rppo --obs partial --seed 0 --timesteps 1000000

    # Robustness: re-evaluate an existing run with noisy lidar (no training)
    python main.py --eval-only runs/rppo_partial_s0 --eval-noise 0.1

    # Random-policy reference on seed 0's map
    python main.py --random-baseline --obs partial --seed 0
"""

import argparse
import os

from partial_lidar import (
    FULL_OBS, PARTIAL_OBS, evaluate, evaluate_random, load_meta, train,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate PPO / recurrent PPO on the custom lidar goal task."
    )
    # What to train
    parser.add_argument("--algo", choices=["rppo", "ppo"], default="rppo",
                        help="rppo = LSTM policy (memory); ppo = MLP baseline (no memory).")
    parser.add_argument("--obs", choices=["full", "partial"], default="partial",
                        help="full = unrestricted lidar; partial = range-limited lidar.")
    parser.add_argument("--sense-range", type=float, default=None,
                        help=f"Lidar range in m for --obs partial "
                             f"(default {PARTIAL_OBS['sense_range']}).")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n_envs", "--n-envs", dest="n_envs", type=int, default=8)
    parser.add_argument("--lstm-hidden-size", type=int, default=128)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--noise", type=float, default=0.0,
                        help="Gaussian noise standard deviation for nonzero lidar readings.")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="Probability in [0, 1] of dropping each lidar bin.")
    parser.add_argument("--failure-prob", "--failure_prob", "--failure",
                        dest="failure_prob", type=float, default=0.0,
                        help="Probability in [0, 1] that all lidar bins fail per step.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Training seed; also selects the map (layout seed).")

    # Performance
    parser.add_argument("--device", default="cpu",
                        help="torch device: cpu (default, best for small nets), cuda, auto.")
    parser.add_argument("--threads", type=int, default=1,
                        help="torch CPU threads per run (1 is best when running runs in parallel).")
    parser.add_argument("--use-subproc", action="store_true",
                        help="Run vectorized environments in separate processes.")

    # Bookkeeping
    parser.add_argument("--run-name", default=None,
                        help="Defaults to <algo>_<obs>_s<seed>. Model goes to <runs-dir>/<run-name>/.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--tb-log", default="tb_logs")
    parser.add_argument("--checkpoint-freq", type=int, default=250_000,
                        help="Save a checkpoint every N timesteps (0 = off).")
    parser.add_argument("--results-csv", default=os.path.join("results", "eval.csv"))

    # Evaluation
    parser.add_argument("--episodes", type=int, default=None,
                        help="Training-map eval episodes (default 1 if clean, 20 if noisy).")
    parser.add_argument("--heldout-maps", type=int, default=0,
                        help="Also evaluate on N unseen layouts (1 episode each).")
    parser.add_argument("--eval-noise", type=float, default=None)
    parser.add_argument("--eval-dropout", type=float, default=None)
    parser.add_argument("--eval-failure", type=float, default=None)
    parser.add_argument("--eval-sense-range", type=float, default=None)
    parser.add_argument("--eval-seed", type=int, default=1000,
                        help="Seed for eval sensor noise; the same for all runs.")
    parser.add_argument("--eval-only", metavar="RUN_DIR_OR_MODEL", default=None,
                        help="Skip training; evaluate an existing run directory or model path.")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--random-baseline", action="store_true",
                        help="Evaluate a uniform-random policy instead of training.")
    return parser


def validate(parser, args):
    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.n_envs <= 0:
        parser.error("--n_envs must be positive")
    if args.lstm_hidden_size <= 0:
        parser.error("--lstm-hidden-size must be positive")
    if args.noise < 0:
        parser.error("--noise must be non-negative")
    for name in ("dropout", "failure_prob"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.episodes is not None and args.episodes <= 0:
        parser.error("--episodes must be positive")


def train_obs_config(args):
    if args.obs == "full":
        config = dict(FULL_OBS)
    else:
        config = dict(PARTIAL_OBS)
        if args.sense_range is not None:
            config["sense_range"] = args.sense_range
    config.update(noise_std=args.noise, dropout_prob=args.dropout,
                  failure_prob=args.failure_prob)
    return config


def eval_overrides(args):
    overrides = {}
    if args.eval_noise is not None:
        overrides["noise_std"] = args.eval_noise
    if args.eval_dropout is not None:
        overrides["dropout_prob"] = args.eval_dropout
    if args.eval_failure is not None:
        overrides["failure_prob"] = args.eval_failure
    if args.eval_sense_range is not None:
        overrides["sense_range"] = args.eval_sense_range
    return overrides


def resolve_model_path(path):
    """Accept either a run directory (containing model.zip) or a model path."""
    if os.path.isdir(path):
        return os.path.join(path, "model")
    return path[:-4] if path.endswith(".zip") else path


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate(parser, args)

    if args.random_baseline:
        config = dict(train_obs_config(args), **eval_overrides(args))
        evaluate_random(obs_config=config, layout_seed=args.seed,
                        n_episodes=args.episodes or 20, heldout_maps=args.heldout_maps,
                        seed=args.eval_seed, results_csv=args.results_csv)
        return

    if args.eval_only:
        model_path = resolve_model_path(args.eval_only)
        has_meta = bool(load_meta(model_path))
        if not has_meta:
            print(f"Warning: no {model_path}_meta.json; assuming --algo {args.algo} "
                  "and the default partial obs config.")
        evaluate(model_path, n_episodes=args.episodes, obs_config=eval_overrides(args),
                 seed=args.eval_seed, heldout_maps=args.heldout_maps,
                 results_csv=args.results_csv, algo=None if has_meta else args.algo)
        return

    run_name = args.run_name or f"{args.algo}_{args.obs}_s{args.seed}"
    model_path = os.path.join(args.runs_dir, run_name, "model")
    print(f"Run {run_name} | seed (= map) {args.seed} | device {args.device} "
          f"| threads {args.threads}")
    train(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        use_subproc=args.use_subproc,
        save_path=model_path,
        lstm_hidden_size=args.lstm_hidden_size,
        obs_config=train_obs_config(args),
        seed=args.seed,
        layout_seed=args.seed,
        algo=args.algo,
        device=args.device,
        threads=args.threads,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        run_name=run_name,
        tensorboard_log=args.tb_log,
        checkpoint_freq=args.checkpoint_freq,
        meta=dict(obs=args.obs),
    )
    if not args.skip_eval:
        evaluate(model_path, n_episodes=args.episodes, obs_config=eval_overrides(args),
                 seed=args.eval_seed, heldout_maps=args.heldout_maps,
                 results_csv=args.results_csv)


if __name__ == "__main__":
    main()
