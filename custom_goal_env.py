"""
Register Safety-Gymnasium Goal environments with a custom number and kind of
objects, arena size, and lidar settings.

Usage:
    from custom_goal_env import register_goal_env
    env_id = register_goal_env("DenseGoal1", hazards=12, pillars=4, extents=2.0)
    env_id = register_goal_env(
        "FixedGoal1",
        hazards=2,
        hazard_positions=[(-1.0, 0.0), (1.0, 0.0)],
        vases=1,
        vase_positions=[(0.0, 1.0)],
        pillars=2,
        pillar_positions=[(0.0, -1.0), (0.5, -1.0)],
    )
    env_id = register_goal_env("SeededGoal1", hazards=8, seed=42)
    env = safety_gymnasium.make(env_id)      # -> "SafetyPointSeededGoal1-v0"

Call register_goal_env at module level (not inside `if __name__ == "__main__"`),
so the environment is also registered in SubprocVecEnv worker processes.

Object types:
    hazards  - flat circles; walking through them costs 1 per step (non-physical)
    vases    - small boxes the agent can push; cost on contact if vases_constrained
    pillars  - solid cylinders that block movement; cost on contact
    gremlins - small boxes moving in circles; cost on contact
Each type present gets its own lidar block (e.g. "pillars_lidar"), which
PartialLidar picks up automatically.
Positions are (x, y) coordinates in meters; any objects without an explicit
position are placed randomly.
"""

import math
import re
import types

import gymnasium
import mujoco
import safety_gymnasium
import safety_gymnasium.world as _sg_world
from safety_gymnasium import tasks
from safety_gymnasium.assets.free_geoms import Vases
from safety_gymnasium.assets.geoms import Hazards, Pillars
from safety_gymnasium.assets.mocaps import Gremlins
from safety_gymnasium.tasks.safe_navigation.goal.goal_level0 import GoalLevel0


# ---- Speed-up: skip the HD skybox when compiling the MuJoCo model ----------
# Safety-Gymnasium rebuilds the MuJoCo model from XML on every reset and every
# time a new goal is sampled. The XML includes a skybox made of six HD PNGs, and
# decoding them takes ~0.7 s per rebuild (more than simulating a whole
# 1000-step episode) and ~180 MB per env. The skybox is purely visual, so
# stripping it changes nothing about physics or observations.
# Set STRIP_SKYBOX = False before creating envs to keep it for nicer renders.
#
# The XML also sets njmax=3000 / nconmax=1000, which makes MuJoCo preallocate a
# ~450 MB arena per env (sized for complex robots). A Point robot among pillars
# needs a tiny fraction of that; shrinking it lets many runs share the RAM.
# If the limits were ever exceeded MuJoCo would warn (see check_mujoco_warnings).
STRIP_SKYBOX = True
MJ_NJMAX, MJ_NCONMAX = 500, 200
_SKYBOX_RE = re.compile(r'<texture[^>]*type="skybox"[^>]*?(?:/>|>\s*</texture>)')
_SIZE_RE = re.compile(r'<size njmax="\d+" nconmax="\d+"')


class _MjModelNoSkybox:
    @staticmethod
    def from_xml_string(xml, *args, **kwargs):
        if STRIP_SKYBOX:
            xml = _SKYBOX_RE.sub("", xml)
        if MJ_NJMAX:
            xml = _SIZE_RE.sub(f'<size njmax="{MJ_NJMAX}" nconmax="{MJ_NCONMAX}"', xml)
        return mujoco.MjModel.from_xml_string(xml, *args, **kwargs)


def check_mujoco_warnings(data):
    """Return {warning_name: count} for contact/constraint buffer overflows."""
    names = {"CONTACTFULL": mujoco.mjtWarning.mjWARN_CONTACTFULL,
             "CNSTRFULL": mujoco.mjtWarning.mjWARN_CNSTRFULL,
             "BADQACC": mujoco.mjtWarning.mjWARN_BADQACC}
    return {k: int(data.warning[int(v)].number) for k, v in names.items()}


class _MujocoProxy(types.ModuleType):
    """Stands in for `mujoco` inside safety_gymnasium.world only."""
    MjModel = _MjModelNoSkybox

    def __getattr__(self, name):
        return getattr(mujoco, name)


_sg_world.mujoco = _MujocoProxy("mujoco")


def _validate_positions(object_name, positions, count):
    if positions is None:
        return []

    try:
        positions = [tuple(position) for position in positions]
    except TypeError as exc:
        raise ValueError(
            f"{object_name}_positions must be a sequence of (x, y) coordinates"
        ) from exc

    if len(positions) > count:
        raise ValueError(
            f"{object_name}_positions has {len(positions)} entries, "
            f"but {object_name} is set to {count}"
        )

    for index, position in enumerate(positions):
        try:
            valid = len(position) == 2 and all(math.isfinite(value) for value in position)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{object_name}_positions[{index}] must contain finite numeric x and y values"
            ) from exc
        if not valid:
            raise ValueError(
                f"{object_name}_positions[{index}] must contain finite numeric x and y values"
            )

    return positions


def register_goal_env(
    name,
    robot="Point",            # Point, Car, Racecar, Doggo, or Ant
    hazards=8,
    vases=1,
    pillars=0,
    gremlins=0,
    vases_constrained=False,
    extents=1.5,              # objects are placed in [-extents, extents]^2
    lidar_bins=16,
    lidar_max_dist=3.0,
    lidar_type="pseudo",      # "pseudo" (sees through objects) or "natural" (ray casting)
    max_episode_steps=1000,
    seed=None,
    hazard_positions=None,
    vase_positions=None,
    pillar_positions=None,
):
    """Register a custom Goal task and return its env id.

    `name` must be CamelCase and end in a digit, e.g. "DenseGoal1" or "PillarGoal0";
    Safety-Gymnasium derives the task class name from the env id this way.
    Each positions argument is a sequence of (x, y) coordinates. Its length
    cannot exceed the corresponding object count; remaining objects are placed
    randomly within the arena.
    If `seed` is provided, randomly placed objects use the same layout on every
    reset. If it is None, the environment's reset seed controls layout sampling.
    """
    assert name[0].isupper() and name[-1].isdigit(), "name must look like 'DenseGoal1'"
    hazard_positions = _validate_positions("hazard", hazard_positions, hazards)
    vase_positions = _validate_positions("vase", vase_positions, vases)
    pillar_positions = _validate_positions("pillar", pillar_positions, pillars)
    env_id = f"Safety{robot}{name}-v0"
    class_name = name[:-1] + "Level" + name[-1]   # what Builder will look up

    class CustomGoal(GoalLevel0):
        def __init__(self, config):
            super().__init__(config=config)      # adds the goal
            self.placements_conf.extents = [-extents, -extents, extents, extents]
            if hazards:
                self._add_geoms(Hazards(
                    num=hazards, locations=hazard_positions, keepout=0.18,
                ))
            if pillars:
                self._add_geoms(Pillars(
                    num=pillars, locations=pillar_positions, is_constrained=True,
                ))
            if vases:
                self._add_free_geoms(Vases(
                    num=vases, locations=vase_positions, is_constrained=vases_constrained,
                ))
            if gremlins:
                self._add_mocaps(Gremlins(num=gremlins, travel=0.35, keepout=0.4))
            # Lidar settings must be set here, before the observation space is built.
            self.lidar_conf.num_bins = lidar_bins
            self.lidar_conf.max_dist = lidar_max_dist
            self.lidar_conf.type = lidar_type

        def reset(self):
            if seed is not None:
                self.random_generator.set_random_seed(seed)
            super().reset()

    CustomGoal.__name__ = CustomGoal.__qualname__ = class_name
    setattr(tasks, class_name, CustomGoal)

    if env_id not in gymnasium.envs.registry:
        safety_gymnasium.register(
            id=env_id,
            entry_point="safety_gymnasium.builder:Builder",
            kwargs={"config": {"agent_name": robot}, "task_id": env_id},
            max_episode_steps=max_episode_steps,
        )
    return env_id