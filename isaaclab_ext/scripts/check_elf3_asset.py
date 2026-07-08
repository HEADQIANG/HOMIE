from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path


def _add_extension_to_path():
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "isaaclab_ext" / "source" / "openhomie_isaaclab"
    sys.path.insert(0, str(package_root))


parser = argparse.ArgumentParser(description="Check Elf3 asset loading in Isaac Lab.")
parser.add_argument("--task", default="OpenHomie-Elf3-Homie-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--reset_count", type=int, default=100)
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402

_add_extension_to_path()
import openhomie_isaaclab.tasks.locomotion.elf3  # noqa: E402,F401
from openhomie_isaaclab.tasks.locomotion.elf3.elf3_homie_env_cfg import Elf3HomieEnvCfg  # noqa: E402
from openhomie_isaaclab.tasks.locomotion.elf3.elf3_homie_mdp import ELF3_JOINT_NAMES  # noqa: E402


def main():
    print(f"creating env: {args_cli.task}", flush=True)
    cfg = Elf3HomieEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=cfg, render_mode=None)
    print("env created", flush=True)
    print("resetting env", flush=True)
    env.reset()
    print("env reset ok", flush=True)

    robot = env.unwrapped.scene.articulations["robot"]
    print("joint_names:", robot.joint_names, flush=True)
    print("body_names:", robot.body_names, flush=True)
    if sorted(robot.joint_names) != sorted(ELF3_JOINT_NAMES):
        raise RuntimeError(f"Elf3 joint names mismatch: {robot.joint_names}")

    homie_to_runtime = [robot.joint_names.index(name) for name in ELF3_JOINT_NAMES]
    print("homie_to_runtime_dof_indices:", homie_to_runtime, flush=True)

    for _ in range(args_cli.reset_count):
        env.reset()
    print(f"Elf3 asset reset check ok: {args_cli.reset_count} resets")
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
