"""
RecurrentPPO (sb3_contrib) on Safety-Gymnasium Goal tasks, with a wrapper
that restricts the lidar to create partial observability.

Setup (Python 3.10 -- safety-gymnasium fails to import on 3.11+):
    py -3.10 -m venv sg-env
    sg-env\\Scripts\\activate
    python -m pip install --upgrade pip
    python -m pip install safety-gymnasium "numpy<2"
    python -m pip install "gymnasium==0.29.1" stable-baselines3 sb3-contrib tensorboard "numpy<2"
(pip will warn that safety-gymnasium wants gymnasium 0.28.1; 0.29.1 works fine.)

Observation layout for SafetyPointGoal1-v0 (flat Box of 60):
    accelerometer(3) velocimeter(3) gyro(3) magnetometer(3)
    goal_lidar(16) hazards_lidar(16) vases_lidar(16)

Lidar encoding ("pseudo" lidar, the default):
    - 16 bins around the agent. Bin i covers angles [i*22.5, (i+1)*22.5) degrees,
      measured counter-clockwise from the agent's forward (+x) direction.
    - Each bin reads 1 - d / max_dist for the closest object in that direction
      (max_dist = 3), and 0 if nothing is there. Neighboring bins also get a
      partial reading because of aliasing.
"""

import csv
import json
import os

import numpy as np
import gymnasium as gym
import safety_gymnasium
import torch
from safety_gymnasium.wrappers import SafetyGymnasium2Gymnasium
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize,
)
from sb3_contrib import RecurrentPPO

from custom_goal_env import register_goal_env

# ---- Observability settings: these are your experimental knobs ------------
FULL_OBS = dict(fov_deg=360.0, sense_range=None)
PARTIAL_OBS = dict(
    fov_deg=360.0,         # full coverage around the agent
    sense_range=2.0,       # only see objects closer than 2.0 m (max is 3.0)
    noise_std=0.0,         # Gaussian noise on nonzero readings
    dropout_prob=0.0,      # chance each bin reads 0 on a given step
    failure_prob=0.0,      # chance all lidar bins read 0 on a given step
    lidar_keys=None,       # None = all lidars; e.g. ["goal_lidar"] for just the goal
)
OBS_CONFIG = PARTIAL_OBS

# "rppo" = LSTM policy (has memory), "ppo" = feed-forward MLP baseline (no memory).
ALGOS = {"rppo": RecurrentPPO, "ppo": PPO}

# Cost is an indicator per obstacle category, so this penalizes each active
# category once per step. The small step penalty favors reaching goals sooner.
REWARD_CONFIG = dict(cost_penalty=10.0, time_penalty=0.001)

# The task layout seed is supplied separately from per-environment RNG seeds.
GOAL_ENV_NAME = "ObstacleGoal1"


class SafetyReward(gym.Wrapper):
    """Penalize safety costs and time while preserving the task's goal reward."""

    def __init__(self, env, cost_penalty=1.0, time_penalty=0.001):
        super().__init__(env)
        if not np.isfinite(cost_penalty) or cost_penalty < 0:
            raise ValueError("cost_penalty must be finite and non-negative")
        if not np.isfinite(time_penalty) or time_penalty < 0:
            raise ValueError("time_penalty must be finite and non-negative")
        self.cost_penalty = cost_penalty
        self.time_penalty = time_penalty

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        shaped_reward = (
            reward
            - self.cost_penalty * float(info["cost"])
            - self.time_penalty
        )
        return observation, shaped_reward, terminated, truncated, info


class PartialLidar(gym.ObservationWrapper):
    """Restrict field of view, range, and reliability of Safety-Gymnasium lidars.

    Works on the flat observation produced by SafetyGymnasium2Gymnasium by
    locating each '*_lidar' block using the env's observation-space dict.
    failure_prob simulates a full lidar outage for an observation.
    """

    def __init__(self, env, space_dict, lidar_max_dist=3.0, fov_deg=360.0,
                 sense_range=None, noise_std=0.0, dropout_prob=0.0,
                 failure_prob=0.0, lidar_keys=None, seed=None):
        super().__init__(env)

        # Map each observation component to its slice of the flat vector.
        self.slices, start = {}, 0
        for key, space in space_dict.spaces.items():
            size = int(np.prod(space.shape))
            self.slices[key] = slice(start, start + size)
            start += size
        assert start == env.observation_space.shape[0], "Observation layout mismatch"

        self.all_lidar_keys = [k for k in self.slices if k.endswith("_lidar")]
        if lidar_keys is None:
            lidar_keys = self.all_lidar_keys
        self.lidar_keys = lidar_keys

        # Field-of-view mask: keep bins whose center lies within +/- fov/2 of forward.
        half_fov = np.deg2rad(fov_deg) / 2.0
        self.fov_masks = {}
        for key in self.lidar_keys:
            n = self.slices[key].stop - self.slices[key].start
            centers = (np.arange(n) + 0.5) * (2 * np.pi / n)
            centers = (centers + np.pi) % (2 * np.pi) - np.pi   # wrap to [-pi, pi)
            self.fov_masks[key] = (np.abs(centers) <= half_fov + 1e-9).astype(np.float32)

        # Range limit: reading = 1 - d/max_dist, so d < r  <=>  reading > 1 - r/max_dist.
        if sense_range is None:
            self.min_reading = 0.0
        else:
            self.min_reading = max(0.0, 1.0 - sense_range / lidar_max_dist)

        self.noise_std = noise_std
        if not 0.0 <= dropout_prob <= 1.0:
            raise ValueError("dropout_prob must be between 0 and 1")
        if not 0.0 <= failure_prob <= 1.0:
            raise ValueError("failure_prob must be between 0 and 1")
        self.dropout_prob = dropout_prob
        self.failure_prob = failure_prob
        self.rng = np.random.default_rng(seed)

        # Kept for visualization (see visualize_agent.py).
        self.fov_deg = fov_deg
        self.sense_range = sense_range
        self.lidar_max_dist = lidar_max_dist
        self.last_full_obs = None

        self.observation_space = gym.spaces.Box(
            low=env.observation_space.low.astype(np.float32),
            high=env.observation_space.high.astype(np.float32),
            dtype=np.float32,
        )

    def observation(self, obs):
        obs = np.array(obs, dtype=np.float32, copy=True)
        self.last_full_obs = obs.copy()
        noise_by_size, dropout_by_size = {}, {}
        for key in self.lidar_keys:
            s = self.slices[key]
            r = obs[s] * self.fov_masks[key]
            r[r <= self.min_reading] = 0.0
            if self.noise_std > 0:
                if r.size not in noise_by_size:
                    noise_by_size[r.size] = self.rng.normal(0, self.noise_std, r.shape)
                noisy = np.clip(r + noise_by_size[r.size], 0.0, 1.0)
                r = np.where(r > 0, noisy, 0.0)
            if self.dropout_prob > 0:
                if r.size not in dropout_by_size:
                    dropout_by_size[r.size] = self.rng.random(r.shape) < self.dropout_prob
                r[dropout_by_size[r.size]] = 0.0
            obs[s] = r
        if self.failure_prob > 0 and self.rng.random() < self.failure_prob:
            for key in self.all_lidar_keys:
                obs[self.slices[key]] = 0.0
        return obs


def make_env(rank=0, seed=0, layout_seed=None, obs_config=None, render_mode=None,
             **make_kwargs):
    """Create an env factory with a shared task layout and per-env RNG seeds."""
    def _init():
        env_id = register_goal_env(
            GOAL_ENV_NAME,
            hazards=0,
            vases=0,
            pillars=20,
            gremlins=0,
            extents=2.0,
            lidar_bins=16,
            lidar_type="pseudo",
            seed=seed if layout_seed is None else layout_seed,
        )
        safe_env = safety_gymnasium.make(env_id, render_mode=render_mode, **make_kwargs)
        task = safe_env.unwrapped.task
        space_dict = task.obs_info.obs_space_dict
        max_dist = task.lidar_conf.max_dist

        env = SafetyGymnasium2Gymnasium(safe_env)   # 5-tuple step; cost -> info["cost"]
        env = SafetyReward(env, **REWARD_CONFIG)
        env = PartialLidar(env, space_dict, lidar_max_dist=max_dist,
                           seed=seed + rank, **(obs_config or {}))
        env.reset(seed=seed + rank)
        return env
    return _init


def inspect_env():
    """Print the observation layout so you can check what each lidar block is."""
    env = make_env(obs_config=OBS_CONFIG)()
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    for key, s in env.slices.items():
        print(f"  {key:15s} indices {s.start:3d}-{s.stop - 1:3d}")
    print("Lidar FOV masks (1 = visible bin):")
    for key in env.lidar_keys:
        print(f"  {key:15s} {env.fov_masks[key].astype(int)}")
    env.close()


def visualize_environment(n_steps=1000, seed=0):
    """Open the environment viewer and move the agent with random actions."""
    env = make_env(seed=seed, obs_config=OBS_CONFIG, render_mode="human")()
    try:
        obs, info = env.reset(seed=seed)
        for _ in range(n_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()

            if terminated or truncated:
                obs, info = env.reset()
    finally:
        env.close()


class EpisodeMetricsCallback(BaseCallback):
    """Log per-episode safety and task metrics to TensorBoard during training.

    VecMonitor's info_keywords only keeps the value from an episode's last step,
    so cost and goals are summed here instead and logged when each episode ends.
    """

    def _on_training_start(self):
        n = self.training_env.num_envs
        self.ep_cost = np.zeros(n)
        self.ep_contact_steps = np.zeros(n)
        self.ep_goals = np.zeros(n)

    def _on_step(self):
        infos, dones = self.locals["infos"], self.locals["dones"]
        for i, info in enumerate(infos):
            cost = float(info.get("cost", 0.0))
            self.ep_cost[i] += cost
            self.ep_contact_steps[i] += cost > 0
            self.ep_goals[i] += bool(info.get("goal_met", False))
            if dones[i]:
                self.logger.record_mean("episode/cost", self.ep_cost[i])
                self.logger.record_mean("episode/contact_steps", self.ep_contact_steps[i])
                self.logger.record_mean("episode/collision", float(self.ep_contact_steps[i] > 0))
                self.logger.record_mean("episode/goals", self.ep_goals[i])
                self.ep_cost[i] = self.ep_contact_steps[i] = self.ep_goals[i] = 0.0
        return True


def train(total_timesteps=1_000_000, n_envs=8, use_subproc=False,
          save_path="rppo_safety_goal_shaped", lstm_hidden_size=128, obs_config=None,
          seed=None, layout_seed=None, algo="rppo", device="cpu", threads=1,
          n_epochs=10, batch_size=1024, run_name=None, tensorboard_log="./tb_logs",
          checkpoint_freq=250_000, meta=None):
    """Train an agent and save it to save_path (+ _vecnormalize.pkl, + _meta.json).

    algo: "rppo" (RecurrentPPO, LSTM) or "ppo" (PPO, MLP). Both use identical
    rollout/update hyperparameters so they differ only in having memory.
    threads: torch CPU threads. 1 is fastest when running several trainings at
    once; small networks gain little from more threads.
    """
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {list(ALGOS)}")
    if threads:
        torch.set_num_threads(threads)
    obs_config = dict(OBS_CONFIG, **(obs_config or {}))
    env_seed = 0 if seed is None else seed
    task_seed = env_seed if layout_seed is None else layout_seed
    env_fns = [
        make_env(rank=i, seed=env_seed, layout_seed=task_seed, obs_config=obs_config)
        for i in range(n_envs)
    ]
    # SubprocVecEnv is faster but does not work from Jupyter on Windows.
    venv = SubprocVecEnv(env_fns) if use_subproc else DummyVecEnv(env_fns)
    venv = VecMonitor(venv)
    # Accelerometer etc. have very different scales from lidar; normalize.
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if algo == "rppo":
        policy = "MlpLstmPolicy"
        policy_kwargs = dict(
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=1,
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
        )
    else:
        policy = "MlpPolicy"
        policy_kwargs = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))

    model = ALGOS[algo](
        policy,
        venv,
        n_steps=512,
        batch_size=batch_size,
        n_epochs=n_epochs,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=tensorboard_log,
        seed=seed,
        device=device,
    )

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    callbacks: list[BaseCallback] = [EpisodeMetricsCallback()]
    if checkpoint_freq:
        callbacks.append(CheckpointCallback(
            save_freq=max(checkpoint_freq // n_envs, 1),   # counted in vec-env steps
            save_path=os.path.join(save_dir or ".", "checkpoints"),
            name_prefix=os.path.basename(save_path),
            save_vecnormalize=True,
        ))

    model.learn(total_timesteps=total_timesteps, callback=callbacks,
                tb_log_name=run_name or algo)
    model.save(save_path)
    venv.save(save_path + "_vecnormalize.pkl")
    venv.close()

    run_meta = dict(
        run_name=run_name, algo=algo, obs_config=obs_config, seed=env_seed,
        layout_seed=task_seed, total_timesteps=total_timesteps, n_envs=n_envs,
        n_epochs=n_epochs, batch_size=batch_size, lstm_hidden_size=lstm_hidden_size,
        reward_config=REWARD_CONFIG, **(meta or {}),
    )
    with open(save_path + "_meta.json", "w") as f:
        json.dump(run_meta, f, indent=2)
    return save_path


def load_meta(save_path):
    """Return the metadata saved by train(), or {} for older models."""
    try:
        with open(save_path + "_meta.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


SENSOR_NOISE_KEYS = ("noise_std", "dropout_prob", "failure_prob")
HELDOUT_LAYOUT_SEED = 10_000   # held-out maps use layout seeds 10000, 10001, ...


def _is_stochastic(obs_config):
    """True if the lidar corruption makes episodes differ on a fixed map."""
    return any(obs_config.get(k, 0.0) > 0 for k in SENSOR_NOISE_KEYS)


def obs_label(obs_config):
    """Short name for the training observation condition, e.g. 'full' or 'partial2.0'."""
    sense_range = obs_config.get("sense_range")
    return "full" if sense_range is None else f"partial{sense_range:g}"


def eval_condition_label(obs_config, train_obs_config=None):
    """Short name for the eval sensor condition, e.g. 'clean' or 'noise0.1'."""
    names = {"noise_std": "noise", "dropout_prob": "dropout", "failure_prob": "failure"}
    parts = [f"{names[k]}{obs_config[k]:g}" for k in SENSOR_NOISE_KEYS
             if obs_config.get(k, 0.0) > 0]
    if train_obs_config is not None and \
            obs_config.get("sense_range") != train_obs_config.get("sense_range"):
        parts.insert(0, obs_label(obs_config))
    return "_".join(parts) or "clean"


def _run_episodes(venv, act, n_episodes, seed):
    """Roll out n_episodes on a 1-env VecEnv; act(obs, state, starts) -> (action, state)."""
    episodes = []
    venv.seed(seed)
    obs = venv.reset()
    state, starts = None, np.ones((1,), dtype=bool)
    ep = dict(ret=0.0, cost=0.0, contact_steps=0, goals=0)
    while len(episodes) < n_episodes:
        action, state = act(obs, state, starts)
        obs, rewards, dones, infos = venv.step(action)
        cost = float(infos[0].get("cost", 0.0))
        ep["ret"] += float(rewards[0])
        ep["cost"] += cost
        ep["contact_steps"] += int(cost > 0)
        ep["goals"] += int(bool(infos[0].get("goal_met", False)))
        starts = dones
        if dones[0]:
            episodes.append(ep)
            ep = dict(ret=0.0, cost=0.0, contact_steps=0, goals=0)
            if len(episodes) < n_episodes:
                # VecEnv auto-resets without a seed when an episode ends.
                venv.seed(seed + len(episodes))
                obs = venv.reset()
                state, starts = None, np.ones((1,), dtype=bool)
    return episodes


def _summarize(episodes):
    arr = {k: np.array([e[k] for e in episodes], dtype=float) for k in episodes[0]}
    return dict(
        n_episodes=len(episodes),
        return_mean=arr["ret"].mean(), return_std=arr["ret"].std(),
        goals_mean=arr["goals"].mean(), goals_std=arr["goals"].std(),
        cost_mean=arr["cost"].mean(), cost_std=arr["cost"].std(),
        contact_steps_mean=arr["contact_steps"].mean(),
        collision_rate=(arr["contact_steps"] > 0).mean(),
    )


def append_results(results_csv, rows):
    """Append result rows to a CSV, writing the header if the file is new."""
    if not results_csv or not rows:
        return
    out_dir = os.path.dirname(results_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    new_file = not os.path.exists(results_csv)
    with open(results_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def _evaluate_maps(build_venv, act, train_layout_seed, n_episodes, heldout_maps, seed):
    """Evaluate on the training map and, optionally, on held-out maps.

    Returns {"train": summary, "heldout": summary}. Held-out maps get one
    episode each (deterministic policy + clean sensors -> episodes repeat).
    """
    maps = {"train": [(train_layout_seed, n_episodes)]}
    if heldout_maps:
        maps["heldout"] = [(HELDOUT_LAYOUT_SEED + i, 1) for i in range(heldout_maps)]
    summaries = {}
    for map_type, layouts in maps.items():
        episodes = []
        for layout_seed, n in layouts:
            venv = build_venv(layout_seed)
            try:
                episodes += _run_episodes(venv, act, n, seed)
            finally:
                venv.close()
        summaries[map_type] = dict(_summarize(episodes), n_maps=len(layouts))
    return summaries


def _print_summary(name, map_type, s):
    print(
        f"[{name} | {map_type} map x{s['n_maps']}, {s['n_episodes']} ep] "
        f"goals {s['goals_mean']:.2f}±{s['goals_std']:.2f} | "
        f"return {s['return_mean']:.2f} | cost {s['cost_mean']:.2f} | "
        f"contact steps {s['contact_steps_mean']:.1f} | "
        f"collision rate {s['collision_rate']:.0%}"
    )


def evaluate(save_path="rppo_safety_goal_shaped", n_episodes=None, render=False,
             obs_config=None, seed=1000, layout_seed=None, heldout_maps=0,
             results_csv=None, eval_label=None, algo=None):
    """Evaluate a saved policy; returns one result row per map type.

    obs_config overrides the training observation config saved in
    <save_path>_meta.json (e.g. add noise for a robustness test).
    n_episodes defaults to 1 for clean sensors (the fixed map + deterministic
    policy makes every episode identical) and 20 when the lidar is noisy.
    Collision = at least one step with pillar contact (positive cost).
    """
    meta = load_meta(save_path)
    algo = algo or meta.get("algo", "rppo")
    train_obs_config = meta.get("obs_config", OBS_CONFIG)
    obs_config = dict(train_obs_config, **(obs_config or {}))
    if layout_seed is None:
        layout_seed = meta.get("layout_seed", seed)
    if n_episodes is None:
        n_episodes = 20 if _is_stochastic(obs_config) else 1
    eval_label = eval_label or eval_condition_label(obs_config, train_obs_config)
    render_mode = "human" if render else None

    model = ALGOS[algo].load(save_path, device="cpu")

    def build_venv(map_seed):
        venv = DummyVecEnv([make_env(seed=seed, layout_seed=map_seed,
                                     obs_config=obs_config, render_mode=render_mode)])
        venv = VecNormalize.load(save_path + "_vecnormalize.pkl", venv)
        venv.training = False        # freeze normalization statistics
        venv.norm_reward = False     # report raw rewards
        return venv

    def act(obs, state, starts):
        return model.predict(obs, state=state, episode_start=starts, deterministic=True)

    summaries = _evaluate_maps(build_venv, act, layout_seed, n_episodes,
                               heldout_maps, seed)
    name = meta.get("run_name") or os.path.basename(save_path)
    rows = []
    for map_type, s in summaries.items():
        _print_summary(f"{name} {eval_label}", map_type, s)
        rows.append(dict(
            run_name=name, algo=algo, train_obs=meta.get("obs", obs_label(train_obs_config)),
            seed=meta.get("seed", ""), eval_condition=eval_label, map=map_type,
            timesteps=meta.get("total_timesteps", ""), **s,
        ))
    append_results(results_csv, rows)
    return rows


def evaluate_random(obs_config=None, layout_seed=0, n_episodes=20, heldout_maps=0,
                    seed=1000, results_csv=None, eval_label=None):
    """Uniform-random policy on the same maps/metrics, as a reference point."""
    obs_config = dict(OBS_CONFIG, **(obs_config or {}))
    eval_label = eval_label or eval_condition_label(obs_config)

    current = {}   # action space of the venv currently being evaluated

    def build_venv(map_seed):
        venv = DummyVecEnv([make_env(seed=seed, layout_seed=map_seed,
                                     obs_config=obs_config)])
        venv.action_space.seed(seed)
        current["space"] = venv.action_space
        return venv

    def act(obs, state, starts):
        return np.array([current["space"].sample()]), None

    summaries = _evaluate_maps(build_venv, act, layout_seed, n_episodes,
                               heldout_maps, seed)
    rows = []
    for map_type, s in summaries.items():
        _print_summary(f"random seed{layout_seed} {eval_label}", map_type, s)
        rows.append(dict(
            run_name=f"random_s{layout_seed}", algo="random",
            train_obs=obs_label(obs_config), seed=layout_seed,
            eval_condition=eval_label, map=map_type, timesteps=0, **s,
        ))
    append_results(results_csv, rows)
    return rows


if __name__ == "__main__":
    inspect_env()
    #visualize_environment()
    path = train(total_timesteps=200_000, save_path="rppo_safety_goal_shaped")
    evaluate(path)
