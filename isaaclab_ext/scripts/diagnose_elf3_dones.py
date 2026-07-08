from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path


def _add_extension_to_path():
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "isaaclab_ext" / "source" / "openhomie_isaaclab"
    sys.path.insert(0, str(package_root))


parser = argparse.ArgumentParser(description="Print Elf3 HOMIE done diagnostics in Isaac Lab.")
parser.add_argument("--task", default="OpenHomie-Elf3-Homie-Direct-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=3)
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


def _print_done_state(env, label: str):
    unwrapped = env.unwrapped
    contact_forces = unwrapped._contact_sensor.data.net_forces_w_history
    torso_force = torch.norm(contact_forces[:, :, unwrapped._torso_id], dim=-1).amax(dim=(1, 2))
    gravity_xy = torch.norm(unwrapped._robot.data.projected_gravity_b[:, :2], dim=1)
    root_z = unwrapped._robot.data.root_pos_w[:, 2]
    died, time_out = unwrapped._get_dones()
    print(
        label,
        {
            "root_z": root_z.detach().cpu().tolist(),
            "gravity_xy": gravity_xy.detach().cpu().tolist(),
            "torso_force": torso_force.detach().cpu().tolist(),
            "died": died.detach().cpu().tolist(),
            "time_out": time_out.detach().cpu().tolist(),
            "commands": unwrapped._commands.detach().cpu().tolist(),
        },
        flush=True,
    )


def main():
    cfg = Elf3HomieEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=cfg, render_mode=None)
    env.reset()
    _print_done_state(env, "after_reset")
    for step_idx in range(args_cli.steps):
        action = torch.zeros(args_cli.num_envs, env.unwrapped.cfg.num_policy_actions, device=env.unwrapped.device)
        _, reward, terminated, truncated, _ = env.step(action)
        _print_done_state(env, f"after_step_{step_idx + 1}")
        print(
            "step_return",
            {
                "reward": reward.detach().cpu().tolist(),
                "terminated": terminated.detach().cpu().tolist(),
                "truncated": truncated.detach().cpu().tolist(),
            },
            flush=True,
        )
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
