"""Command-line entry point for PPO training and evaluation."""

import argparse
import secrets

from partial_lidar import evaluate, train


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate recurrent PPO on the custom lidar goal task."
    )
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--lstm-hidden-size", type=int, default=128)
    parser.add_argument("--noise", type=float, default=0.0,
                        help="Gaussian noise standard deviation for nonzero lidar readings.")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="Probability in [0, 1] of dropping each lidar bin.")
    parser.add_argument("--failure-prob", "--failure_prob", "--failure",
                        dest="failure_prob", type=float, default=0.0,
                        help="Probability in [0, 1] that all lidar bins fail per step.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed; a random seed is selected if omitted.")
    parser.add_argument("--use-subproc", action="store_true",
                        help="Run vectorized environments in separate processes.")
    parser.add_argument("--save-path", default="rppo_safety_goal")
    parser.add_argument("--episodes", type=int, default=5)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.n_envs <= 0:
        parser.error("--n_envs must be positive")
    if args.lstm_hidden_size <= 0:
        parser.error("--lstm-hidden-size must be positive")
    if args.noise < 0:
        parser.error("--noise must be non-negative")
    if not 0.0 <= args.dropout <= 1.0:
        parser.error("--dropout must be between 0 and 1")
    if not 0.0 <= args.failure_prob <= 1.0:
        parser.error("--failure-prob must be between 0 and 1")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    seed = args.seed if args.seed is not None else secrets.randbits(32)
    eval_seed = (seed + 1_000_000) % 2**32
    print(f"Training seed: {seed} | evaluation seed: {eval_seed}")

    obs_config = {
        "noise_std": args.noise,
        "dropout_prob": args.dropout,
        "failure_prob": args.failure_prob,
    }
    model_path = train(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        use_subproc=args.use_subproc,
        save_path=args.save_path,
        lstm_hidden_size=args.lstm_hidden_size,
        obs_config=obs_config,
        seed=seed,
        layout_seed=seed,
    )
    evaluate(
        model_path,
        n_episodes=args.episodes,
        obs_config=obs_config,
        seed=eval_seed,
        layout_seed=seed,
    )


if __name__ == "__main__":
    main()
