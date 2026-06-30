"""Configuration dataclasses for the Panda RL Arena environment.

All tunable parameters live here so that an experiment is fully described
by a single ArenaConfig instance. The config can be built in code, loaded
from a YAML file, or overridden field by field. Keeping every knob in one
place is what makes a run reproducible, you serialize the config next to
the results and you can rebuild the exact same environment later.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Tuple

try:
    import yaml
except ImportError:  # pyyaml is optional for the pure logic path
    yaml = None


# Action mode selects how the agent commands the robot.
ACTION_DISCRETE = "discrete"
ACTION_CONTINUOUS = "continuous"

# Observation mode selects what the environment returns each step.
OBS_STATE = "state"
OBS_IMAGE = "image"


@dataclass
class RewardConfig:
    """Reward shaping terms.

    reach_target is a large positive bonus paid once when the robot enters a
    target zone. collision is a negative penalty per detected obstacle
    contact. step_penalty is a small constant subtracted every step to push
    the agent toward efficient trajectories. progress_weight rewards closing
    distance to the target so that the learning signal is dense rather than
    sparse.
    """

    reach_target: float = 100.0
    collision: float = -10.0
    step_penalty: float = -0.05
    progress_weight: float = 1.0


@dataclass
class RobotConfig:
    """Kinematic parameters for the spherical robot.

    radius is the collision sphere radius. linear_speed is the distance moved
    per second at full forward command. angular_speed is the turn rate in
    degrees per second at full turn command. The values are combined with the
    fixed simulation dt to advance the pose deterministically.
    """

    radius: float = 0.5
    linear_speed: float = 4.0
    angular_speed: float = 120.0
    start_height: float = 0.5


@dataclass
class ArenaConfig:
    """Top level configuration for one ArenaEnv instance."""

    # Arena geometry. The floor spans [-half, half] in X and Y. Z is up.
    arena_size: float = 20.0
    wall_height: float = 2.0

    # Static obstacles.
    obstacle_count: int = 6
    obstacle_min_radius: float = 0.6
    obstacle_max_radius: float = 1.4

    # Target zone.
    target_radius: float = 1.5

    # Episode limits.
    max_steps: int = 400
    max_collisions: int = 10

    # Simulation timing. dt is fixed and never read from a wall clock so that
    # the same action sequence always produces the same trajectory.
    dt: float = 0.1

    # Modes.
    action_mode: str = ACTION_DISCRETE
    obs_mode: str = OBS_STATE

    # Raycasts used by the state observation and the heuristic agent. Rays are
    # spread evenly across the field of view in front of the robot.
    ray_count: int = 8
    ray_fov: float = 180.0
    ray_max_dist: float = 15.0

    # Rendering resolution for image observations and the demo capture.
    render_width: int = 128
    render_height: int = 128

    # Seed used when reset is called without an explicit seed.
    seed: int = 0

    robot: RobotConfig = field(default_factory=RobotConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    @property
    def half_size(self) -> float:
        """Half the arena width, the absolute coordinate of each wall."""
        return self.arena_size / 2.0

    def validate(self) -> "ArenaConfig":
        """Sanity check the configuration and return self for chaining."""
        if self.action_mode not in (ACTION_DISCRETE, ACTION_CONTINUOUS):
            raise ValueError(f"unknown action_mode {self.action_mode!r}")
        if self.obs_mode not in (OBS_STATE, OBS_IMAGE):
            raise ValueError(f"unknown obs_mode {self.obs_mode!r}")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.arena_size <= 0:
            raise ValueError("arena_size must be positive")
        if self.obstacle_min_radius > self.obstacle_max_radius:
            raise ValueError("obstacle_min_radius cannot exceed obstacle_max_radius")
        return self

    def to_dict(self) -> dict:
        """Return a plain nested dict, handy for logging next to results."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ArenaConfig":
        """Build a config from a nested dict, rebuilding nested dataclasses."""
        data = dict(data)
        robot = data.pop("robot", None)
        reward = data.pop("reward", None)
        cfg = cls(**data)
        if robot is not None:
            cfg.robot = RobotConfig(**robot)
        if reward is not None:
            cfg.reward = RewardConfig(**reward)
        return cfg.validate()

    @classmethod
    def from_yaml(cls, path: str) -> "ArenaConfig":
        """Load a config from a YAML file."""
        if yaml is None:
            raise RuntimeError("pyyaml is not installed, cannot load YAML config")
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.from_dict(data)

    def to_yaml(self, path: str) -> None:
        """Write this config to a YAML file."""
        if yaml is None:
            raise RuntimeError("pyyaml is not installed, cannot write YAML config")
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)
