from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path


def _add_extension_to_path():
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "isaaclab_ext" / "source" / "openhomie_isaaclab"
    sys.path.insert(0, str(package_root))


parser = argparse.ArgumentParser(description="Run random Elf3 HOMIE actions in Isaac Lab.")
parser.add_argument("--task", default="OpenHomie-Elf3-Homie-Direct-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

_add_extension_to_path()
import openhomie_isaaclab.tasks.locomotion.elf3  # noqa: E402,F401
from openhomie_isaaclab.tasks.locomotion.elf3.elf3_homie_env_cfg import Elf3HomieEnvCfg  # noqa: E402


def main():
    print(f"creating env: {args_cli.task}", flush=True)
    cfg = Elf3HomieEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=cfg, render_mode=None)
    print("env created", flush=True)
    print("resetting env", flush=True)
    obs, _ = env.reset()
    print("initial policy obs:", tuple(obs["policy"].shape))
    print("initial critic obs:", tuple(obs["critic"].shape))

    for _ in range(args_cli.steps):
        actions = torch.randn(args_cli.num_envs, env.unwrapped.cfg.num_policy_actions, device=env.unwrapped.device)
        obs, reward, terminated, truncated, _ = env.step(actions)

    print("final policy obs:", tuple(obs["policy"].shape))
    print("final critic obs:", tuple(obs["critic"].shape))
    print("reward:", tuple(reward.shape), float(torch.mean(reward)))
    print("done counts:", int(torch.count_nonzero(terminated)), int(torch.count_nonzero(truncated)))
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
