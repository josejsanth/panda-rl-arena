# panda-rl-arena

A deterministic reinforcement learning environment built on Panda3D. An agent
drives a spherical robot inside a closed 3D arena and has to reach a target
zone while avoiding static obstacles. The project is meant as a clean, small,
and fully reproducible example of how to wrap a real 3D engine behind a
Gymnasium style interface.

Running the demo renders the arena from the offscreen camera: a gray floor,
yellow walls, red obstacles, a green target zone, and the blue robot that
starts in the near corner. The demo writes the rollout to an animated GIF
under examples/out.

## Why executable environments matter

You cannot evaluate or train a control policy from a static dataset alone. A
policy has to act, observe the consequences of its action, and act again, so
the thing it interacts with has to be executable. A good simulated
environment gives you several properties that are hard to get from the real
world:

- Safety and cost. Thousands of episodes cost nothing and break nothing.
- Speed. A fixed timestep simulation runs far faster than real time and
  parallelizes across processes.
- Reproducibility. With a seed and a fixed timestep the exact same run can be
  replayed, which is the only way to debug a policy or compare two algorithms
  fairly.
- Controllable difficulty. Obstacle count, arena size, and reward shaping are
  all configuration, so you can build a curriculum.

This project focuses on getting those properties right rather than on the
learning algorithm itself. The included agents are baselines (random and a
heuristic) used to validate that the environment behaves the way an RL
algorithm would expect.

## What the environment does

- The robot is a sphere with a collision radius. It moves with a forward
  speed and a turn rate.
- Each episode places the robot near one corner and the target near the
  opposite corner, with a handful of obstacles rejection sampled into the
  free space.
- Reward has four terms: a large bonus for entering the target zone, a
  penalty per obstacle contact, a small per step penalty to encourage
  efficiency, and a dense progress term that rewards closing distance to the
  target.
- An episode terminates when the target is reached or the collision budget is
  exhausted, and truncates at the step limit.

## Installation

The system Python may be too new for Panda3D wheels. This project was built
and tested on Python 3.11.

```bash
# from the project root
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# sanity check that Panda3D imported
python -c "import panda3d; from panda3d.core import NodePath; print('ok')"
```

If you use pyenv:

```bash
pyenv install 3.11.9
~/.pyenv/versions/3.11.9/bin/python -m venv .venv
```

## Running

Run the test suite:

```bash
python -m pytest -v
```

Run one heuristic episode and save a GIF of the rollout (requires a graphics
context, otherwise it logs the trajectory):

```bash
python examples/demo.py --seed 0 --mode discrete --out examples/out
```

Use the environment directly:

```python
from pandarl import ArenaEnv, ArenaConfig

env = ArenaEnv(ArenaConfig(seed=0))
obs = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample(env._rng)   # replace with a policy
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

If gymnasium is installed you can get a `gymnasium.Env` facade:

```python
from pandarl.env.gym_wrapper import make_gym_env
env = make_gym_env(ArenaConfig(seed=0))
```

## Interface

The core class mirrors the Gymnasium API without depending on it.

```
class ArenaEnv:
    reset(seed) -> observation
    step(action) -> (observation, reward, terminated, truncated, info)
    render(mode)
    close()
```

Action space (set by `ArenaConfig.action_mode`):

- discrete: 0 forward, 1 turn left, 2 turn right, 3 stop.
- continuous: a length two vector, linear velocity and angular velocity, each
  in the range minus one to one and scaled by the robot speeds.

Observation space (set by `ArenaConfig.obs_mode`):

- state: a compact float32 vector of normalized robot position, heading as a
  sine and cosine pair, the unit vector to the target, the normalized
  distance to the target, and the fan of normalized raycast distances. This
  path needs no graphics context.
- image: a dict with an RGB frame (H, W, 3) uint8 and a depth map (H, W)
  float32. This path needs a graphics context.

## Architecture

```
pandarl/
  config.py            ArenaConfig and friends, every tunable knob in one place
  sim/
    kinematics.py      pure numpy pose integration in Panda3D conventions
    raycast.py         pure numpy ray versus circle and ray versus wall
    world.py           scene graph, layout generation, collision detection
  render/
    geometry.py        procedural colored geometry, no model files needed
    capture.py         offscreen buffer, RGB, depth, and segmentation capture
  env/
    arena_env.py       ArenaEnv, action and observation spaces, reward, termination
    spaces.py          minimal Discrete and Box descriptors
    gym_wrapper.py     optional gymnasium facade, imported only if available
  agents/
    random_agent.py    samples the action space
    heuristic_agent.py go to target with reactive obstacle avoidance
tests/                 pytest suite
examples/demo.py       heuristic rollout, saves a GIF when GL is available
```

The most important architectural decision is the split between the logic path
and the render path. The simulation core (kinematics, raycasts, layout, and
collision detection) runs with no graphics context at all, so determinism and
logic tests pass on a headless box with no GPU. Only the RGB, depth, and
segmentation capture needs a graphics context, and that module is imported
lazily the first time a frame is requested.

## Panda3D specifics

These are the engine details that the implementation has to respect, and
where most of the care went.

### Z-up and HPR

Panda3D is right handed and Z-up: the floor is the XY plane and height is Z.
Orientation is expressed as HPR (heading, pitch, roll) in degrees, not as
yaw, pitch, roll. Heading is rotation about the Z axis. At heading zero a
node faces along plus Y. Turning to a positive heading rotates
counterclockwise seen from above, which sweeps the forward vector toward
minus X.

### Movement math

The project uses a single explicit forward convention, documented in
`sim/kinematics.py`:

```
forward(H) = (-sin(radians(H)), cos(radians(H)), 0)
```

This matches what `NodePath.getQuat(render).getForward()` returns for a node
that only has a heading applied, so the pure numpy math and the scene graph
stay in agreement. A step turns the robot by its angular velocity, then
translates it along the new forward vector by linear velocity times the fixed
timestep. The result is clamped to keep the robot inside the four walls.

### Offscreen headless rendering

For training you do not want a visible window. `render/capture.py` builds a
`GraphicsBuffer` through `graphicsEngine.makeOutput` with the refuse window
flag, binds a color texture and a depth texture to it, and renders the arena
scene graph through a dedicated camera. The RGB frame and the depth map are
read back from those textures into numpy arrays. The segmentation mask is a
second pass with lighting disabled, so every object shows its flat category
color, which is then mapped to a small set of integer class ids (floor, wall,
obstacle, target, robot). The same code runs a visible window in human mode
by selecting an onscreen window type.

### Collisions

Robot to obstacle and robot to target contacts are detected with
`CollisionTraverser` plus `CollisionHandlerQueue`. The robot carries one from
collider sphere, and the obstacles and the target are into colliders on
distinct bit masks, so a single traversal reports whether the robot is
touching an obstacle, the target, or both. The traversal is pure CPU work on
the scene graph and needs no window, which is why collision tests run
headless. The raycasts used for the state observation are computed
analytically in numpy rather than through the engine, which keeps the state
path light and GL free.

### Optimization

The floor and the four walls never move, so `flattenStrong` is applied to the
static geometry once at build time. This collapses many small nodes into as
few Geoms as possible and cuts the per frame draw call count with no change in
behavior. The obstacles are also static within an episode and are flattened
the same way.

## How determinism is guaranteed

Three things together make a run bit for bit reproducible:

1. Seeded randomness. Every random choice (layout, obstacle placement, agent
   sampling) draws from a numpy Generator created from the seed in `reset`.
   No global random state is used.
2. Fixed timestep. The world advances by a fixed `dt` from the config. The
   simulation never reads a wall clock and never relies on the Panda3D task
   manager for timing, so frame rate and machine speed do not affect the
   result.
3. No hidden state. Every episode is fully rebuilt in `reset`, and the pose
   integration is a pure function of the previous pose, the action, and `dt`.

The determinism test in `tests/test_determinism.py` runs the same seed and
the same action sequence twice and asserts that the observation, position,
and reward arrays are exactly equal.

## Tests

```
tests/test_determinism.py     identical trajectories for identical seed and actions
tests/test_episode_limits.py  reach, collision budget, and step limit termination
tests/test_collision.py       known contact configurations are detected
tests/test_observations.py    state vector shape and dtype, image shapes when GL present
```

The image and segmentation tests skip cleanly when no graphics context is
available, so the suite stays green on a headless machine.
