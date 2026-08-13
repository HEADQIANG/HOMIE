import json
import os
from pathlib import Path

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.command_curriculum import CROUCH_FULL, CROUCH_LOW, WALK, apply_stage
from legged_gym.utils.curriculum_evaluation import (
    evaluate_suite,
    mae,
    percentile90,
    rms,
)
from legged_gym.utils.height_trajectory import height_at_time, set_policy_commands
from legged_gym.utils.helpers import get_load_path
from legged_gym.utils.training_manifest import validate_evaluation_manifest

import numpy as np
import torch


CUSTOM_PARAMETERS = [
    {"name": "--output", "type": str, "required": True},
    {
        "name": "--allow_legacy_checkpoint",
        "action": "store_true",
        "default": False,
        "help": "Allow evaluating a checkpoint without a training manifest",
    },
]


def _actual_height(env):
    return torch.max(
        env.root_states[:, 2] - env.feet_pos[:, 0, 2],
        env.root_states[:, 2] - env.feet_pos[:, 1, 2],
    ) + env.cfg.asset.ankle_sole_distance


def _append_alive(values, tensor, alive):
    if torch.any(alive):
        values.extend(tensor[alive].detach().cpu().reshape(-1).tolist())


def _optional_statistic(function, values):
    return function(values) if values else None


def _set_commands(env, obs, *, x, y, yaw, height, mode):
    set_policy_commands(
        commands=env.commands,
        actor_obs=obs,
        actor_proprioceptive_obs_length=env.actor_proprioceptive_obs_length,
        one_step_obs=env.num_one_step_obs,
        command_scale=env.commands_scale,
        x_vel=x,
        y_vel=y,
        yaw_vel=yaw,
        height=height,
        command_modes=env.command_modes,
        mode=mode,
    )


def _step(env, policy, obs, alive):
    actions = policy(obs.detach())
    obs, _, _, _, _, termination_ids, _ = env.step(actions.detach())
    alive[termination_ids] = False
    return obs


def evaluate_walk(env, policy, obs, stage, seed=20260813):
    generator = torch.Generator(device=env.device).manual_seed(seed)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    samples = {key: [] for key in (
        "height", "x", "y", "yaw", "roll", "pitch"
    )}
    duration_steps = int(round(10.0 / env.dt))
    resample_steps = max(1, int(round(4.0 / env.dt)))
    targets = [None, None, None]
    velocity_keys = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")

    for step in range(duration_steps):
        if step % resample_steps == 0:
            for index, key in enumerate(velocity_keys):
                lower, upper = stage[key]
                targets[index] = lower + torch.rand(
                    env.num_envs, generator=generator, device=env.device
                ) * (upper - lower)
        _set_commands(
            env,
            obs,
            x=targets[0],
            y=targets[1],
            yaw=targets[2],
            height=stage["walk_height"],
            mode=WALK,
        )
        obs = _step(env, policy, obs, alive)
        _append_alive(
            samples["height"],
            _actual_height(env) - stage["walk_height"],
            alive,
        )
        _append_alive(samples["x"], env.base_lin_vel[:, 0] - targets[0], alive)
        _append_alive(samples["y"], env.base_lin_vel[:, 1] - targets[1], alive)
        _append_alive(samples["yaw"], env.base_ang_vel[:, 2] - targets[2], alive)
        _append_alive(samples["roll"], env.roll.squeeze(1), alive)
        _append_alive(samples["pitch"], env.pitch.squeeze(1), alive)

    return obs, {
        "survival": float(alive.float().mean().item()),
        "height_mae": _optional_statistic(mae, samples["height"]),
        "x_mae": _optional_statistic(mae, samples["x"]),
        "y_mae": _optional_statistic(mae, samples["y"]),
        "yaw_mae": _optional_statistic(mae, samples["yaw"]),
        "roll_rms": _optional_statistic(rms, samples["roll"]),
        "pitch_rms": _optional_statistic(rms, samples["pitch"]),
    }


def evaluate_static_heights(env, policy, stage):
    heights = sorted(set([0.30, 0.35, 0.45, 0.60, stage["walk_height"]]))
    all_errors = []
    per_height = []
    low_survivals = []
    hold_steps = int(round(4.0 / env.dt))
    sample_start = int(round(3.0 / env.dt))

    for height in heights:
        obs, _ = env.reset()
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        errors = []
        mode = CROUCH_LOW if height <= 0.45 else CROUCH_FULL
        for step in range(hold_steps):
            _set_commands(
                env, obs, x=0.0, y=0.0, yaw=0.0, height=height, mode=mode
            )
            obs = _step(env, policy, obs, alive)
            if step >= sample_start:
                _append_alive(errors, _actual_height(env) - height, alive)
        all_errors.extend(errors)
        survival = float(alive.float().mean().item())
        if height <= 0.45:
            low_survivals.append(survival)
        per_height.append(
            {
                "height": height,
                "survival": survival,
                "height_mae": _optional_statistic(mae, errors),
                "height_p90": _optional_statistic(
                    percentile90, np.abs(errors).tolist()
                ),
            }
        )

    return obs, {
        "height_mae": _optional_statistic(mae, all_errors),
        "height_p90": _optional_statistic(
            percentile90, np.abs(all_errors).tolist()
        ),
        "low_survival": min(low_survivals),
        "per_height": per_height,
    }


def evaluate_recovery(env, policy, stage):
    obs, _ = env.reset()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    low_errors = []
    final_errors = []
    duration_steps = int(round(13.0 / env.dt))

    for step in range(duration_steps):
        elapsed = step * env.dt
        height = height_at_time(
            elapsed_s=elapsed,
            height_start=stage["walk_height"],
            height_min=0.30,
            initial_hold_s=1.0,
            down_s=4.0,
            low_hold_s=2.0,
            up_s=4.0,
        )
        mode = CROUCH_LOW if height <= 0.45 else CROUCH_FULL
        _set_commands(
            env, obs, x=0.0, y=0.0, yaw=0.0, height=height, mode=mode
        )
        obs = _step(env, policy, obs, alive)
        error = _actual_height(env) - height
        if 5.0 <= elapsed < 7.0:
            _append_alive(low_errors, error, alive)
        if 11.0 <= elapsed < 13.0:
            _append_alive(final_errors, error, alive)

    return obs, {
        "survival": float(alive.float().mean().item()),
        "low_height_mae": _optional_statistic(mae, low_errors),
        "final_height_mae": _optional_statistic(mae, final_errors),
    }


def _disable_randomization(env_cfg):
    env_cfg.noise.add_noise = False
    env_cfg.commands.use_random = False
    env_cfg.commands.heading_command = False
    env_cfg.env.freeze_upper_body = True
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    for name in dir(env_cfg.domain_rand):
        if name.startswith("randomize_"):
            setattr(env_cfg.domain_rand, name, False)
    env_cfg.domain_rand.push_robots = False
    if hasattr(env_cfg.domain_rand, "disturbance"):
        env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.delay = False


def evaluate(args):
    output_path = Path(args.output)
    if output_path.exists():
        raise ValueError(f"Output already exists: {output_path}")
    if args.command_stage is None:
        raise ValueError("--command_stage is required")
    if args.load_run is None or args.checkpoint is None:
        raise ValueError("--load_run and --checkpoint are required")
    if args.checkpoint < 0:
        raise ValueError("--checkpoint must be non-negative")

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    curriculum_cfg = env_cfg.commands.crouch_walk_curriculum
    stage = apply_stage(curriculum_cfg, args.command_stage)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, args.num_envs or 256)
    _disable_randomization(env_cfg)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner, _ = task_registry.make_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg, log_root=None
    )
    checkpoint = get_load_path(
        os.path.join(
            LEGGED_GYM_ROOT_DIR, "logs", train_cfg.runner.experiment_name
        ),
        load_run=args.load_run,
        checkpoint=args.checkpoint,
    )
    validate_evaluation_manifest(
        checkpoint,
        stage,
        allow_legacy=args.allow_legacy_checkpoint,
    )
    runner.load(checkpoint, load_optimizer=False, restore_iteration=False)
    policy = runner.get_inference_policy(device=env.device)
    obs, _ = env.reset()

    obs, walk = evaluate_walk(env, policy, obs, stage)
    obs, static = evaluate_static_heights(env, policy, stage)
    _, recovery = evaluate_recovery(env, policy, stage)
    result = evaluate_suite(
        {"walk": walk, "static": static, "recovery": recovery}, stage
    )
    report = {
        "schema": 1,
        "stage": stage,
        "checkpoint": checkpoint,
        "walk": walk,
        "static": static,
        "recovery": recovery,
        "thresholds": result["thresholds"],
        "passed": result["passed"],
        "failures": result["failures"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as output_file:
        json.dump(report, output_file, sort_keys=True, indent=2)
        output_file.write("\n")
    print("PASS" if report["passed"] else "FAIL")
    for failure in report["failures"]:
        print(failure)
    return report


if __name__ == "__main__":
    evaluate(get_args(custom_parameters=CUSTOM_PARAMETERS))
