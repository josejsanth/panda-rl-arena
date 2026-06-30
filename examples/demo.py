"""Run one heuristic episode and save a visual artifact of the rollout.

When a graphics context is available this captures an RGB frame per step and
writes an animated GIF plus a segmentation preview. With no GL it degrades
gracefully and just logs the trajectory to the console, so the demo is always
runnable. The simulation itself is identical in both cases, only the capture
differs.

Usage:
    python examples/demo.py --seed 0 --mode discrete --out examples/out
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Allow running directly from the repository without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pandarl import ArenaConfig, ArenaEnv
from pandarl.config import ACTION_CONTINUOUS, ACTION_DISCRETE
from pandarl.agents import HeuristicAgent


def _has_gl(env: ArenaEnv) -> bool:
    try:
        env._ensure_renderer("rgb_array")
        return True
    except Exception as exc:  # pragma: no cover, depends on the host
        print(f"no graphics context, running headless ({exc})")
        return False


def run(seed: int, mode: str, out_dir: str, max_steps: int) -> int:
    cfg = ArenaConfig(
        action_mode=mode,
        max_steps=max_steps,
        max_collisions=30,
        render_width=256,
        render_height=256,
        seed=seed,
    ).validate()

    env = ArenaEnv(cfg)
    agent = HeuristicAgent(cfg)
    agent.reset()
    obs = env.reset(seed=seed)

    use_gl = _has_gl(env)
    frames = []
    total_reward = 0.0
    info = {}

    for step in range(cfg.max_steps):
        action = agent.act(obs)
        if use_gl:
            frames.append(env.render("rgb_array"))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if step % 10 == 0 or terminated or truncated:
            pos = info["position"][:2]
            print(
                f"step {step:3d}  pos ({pos[0]:6.2f}, {pos[1]:6.2f})  "
                f"dist {info['distance_to_target']:6.2f}  "
                f"reward {total_reward:7.2f}  collisions {info['collisions']}"
            )
        if terminated or truncated:
            break

    print(
        f"episode finished: reached={info.get('reached')} "
        f"steps={info.get('steps')} collisions={info.get('collisions')} "
        f"total_reward={total_reward:.2f}"
    )

    if use_gl and frames:
        _save_artifacts(env, frames, out_dir, seed)
    env.close()
    return 0


def _save_artifacts(env: ArenaEnv, frames, out_dir: str, seed: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    gif_path = os.path.join(out_dir, f"rollout_seed{seed}.gif")
    try:
        import imageio.v2 as imageio

        imageio.mimsave(gif_path, frames, duration=0.06)
        print(f"saved rollout gif to {gif_path} ({len(frames)} frames)")
    except Exception as exc:  # pragma: no cover, depends on imageio backend
        print(f"could not write gif ({exc}), writing first frame as png")
        try:
            import imageio.v2 as imageio

            imageio.imwrite(os.path.join(out_dir, f"frame_seed{seed}.png"), frames[0])
        except Exception as inner:
            print(f"could not write png either ({inner})")

    # Also save a segmentation preview so the three categories are visible.
    try:
        import imageio.v2 as imageio

        renderer = env._ensure_renderer("rgb_array")
        seg = renderer.capture_segmentation()
        # Scale class ids to a visible grayscale range.
        seg_img = (seg.astype(np.float32) / max(1, seg.max()) * 255.0).astype(np.uint8)
        imageio.imwrite(os.path.join(out_dir, f"segmentation_seed{seed}.png"), seg_img)
        print(f"saved segmentation preview to {out_dir}")
    except Exception as exc:  # pragma: no cover
        print(f"could not write segmentation preview ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Panda RL Arena heuristic demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=[ACTION_DISCRETE, ACTION_CONTINUOUS],
        default=ACTION_DISCRETE,
    )
    parser.add_argument("--out", type=str, default="examples/out")
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()
    return run(args.seed, args.mode, args.out, args.max_steps)


if __name__ == "__main__":
    raise SystemExit(main())
