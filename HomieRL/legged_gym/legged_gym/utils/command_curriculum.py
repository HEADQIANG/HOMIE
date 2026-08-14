import math

import torch


WALK = 0
HIGH_STAND = 1
CROUCH_LOW = 2
CROUCH_FULL = 3
MODE_NAMES = ("walk", "high_stand", "crouch_low", "crouch_full")


def validate_curriculum_config(cfg):
    probabilities = list(cfg.mode_probabilities)
    if len(probabilities) != 4 or any(
        not math.isfinite(value) or value < 0 for value in probabilities
    ):
        raise ValueError(
            "mode_probabilities must contain four finite non-negative values"
        )
    if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("mode_probabilities must sum to 1.0")

    crouch_min_height = cfg.crouch_min_height
    crouch_focus_max_height = cfg.crouch_focus_max_height
    if not all(
        math.isfinite(value)
        for value in (crouch_min_height, crouch_focus_max_height)
    ):
        raise ValueError("crouch height bounds must be finite")
    if crouch_min_height > crouch_focus_max_height:
        raise ValueError(
            "crouch_min_height must not exceed crouch_focus_max_height"
        )

    required = {"walk_height", "lin_vel_x", "lin_vel_y", "ang_vel_yaw"}
    for name, preset in cfg.stage_presets.items():
        missing = required - set(preset)
        if missing:
            raise ValueError(f"stage {name} missing keys: {sorted(missing)}")

        walk_height = preset["walk_height"]
        if not math.isfinite(walk_height):
            raise ValueError(f"stage {name} walk_height must be finite")
        if crouch_focus_max_height > walk_height:
            raise ValueError(
                "crouch_focus_max_height must not exceed walk_height"
            )

        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
            bounds = preset[key]
            if len(bounds) != 2 or not all(
                math.isfinite(value) for value in bounds
            ):
                raise ValueError(
                    f"stage {name} {key} must contain two finite values"
                )
            if bounds[0] > bounds[1]:
                raise ValueError(
                    f"stage {name} {key} lower bound must not exceed upper bound"
                )


def resolve_stage(cfg, stage_name):
    validate_curriculum_config(cfg)
    if stage_name not in cfg.stage_presets:
        raise ValueError(f"Unknown command stage: {stage_name}")

    preset = cfg.stage_presets[stage_name]
    return {
        "name": stage_name,
        "walk_height": float(preset["walk_height"]),
        "lin_vel_x": list(preset["lin_vel_x"]),
        "lin_vel_y": list(preset["lin_vel_y"]),
        "ang_vel_yaw": list(preset["ang_vel_yaw"]),
    }


def apply_stage(cfg, stage_name):
    preset = resolve_stage(cfg, stage_name)
    cfg.command_stage = stage_name
    return preset


def configure_inference_stage(commands_cfg, stage_name, task_name):
    curriculum_cfg = getattr(commands_cfg, "crouch_walk_curriculum", None)
    enabled = curriculum_cfg is not None and getattr(
        curriculum_cfg, "enabled", False
    )
    if not enabled:
        if stage_name is not None:
            raise ValueError(
                f"Task {task_name} does not enable the crouch/walk curriculum"
            )
        return None
    if stage_name is None:
        raise ValueError("--command_stage is required")
    return apply_stage(curriculum_cfg, stage_name)


def resolve_inference_height_start(
    *, stage, requested_height, base_height_target
):
    if requested_height is not None:
        return requested_height
    if stage is not None:
        return stage["walk_height"]
    return base_height_target


def sample_modes(draws, probabilities):
    boundaries = torch.as_tensor(
        probabilities, device=draws.device, dtype=draws.dtype
    ).cumsum(0)[:-1]
    return torch.bucketize(draws.contiguous(), boundaries, right=True).long()


def build_commands(
    *,
    modes,
    stage,
    crouch_min_height,
    crouch_focus_max_height,
    velocity_draws,
    height_draws,
):
    if velocity_draws.shape != (modes.numel(), 3):
        raise ValueError("velocity_draws shape must be [num_modes, 3]")
    if height_draws.shape != modes.shape:
        raise ValueError("height_draws shape must match modes")
    if not torch.isfinite(velocity_draws).all() or not torch.isfinite(
        height_draws
    ).all():
        raise ValueError("command random draws must be finite")

    commands = torch.zeros(
        modes.numel(), 4, device=modes.device, dtype=velocity_draws.dtype
    )
    walk = modes == WALK
    for column, key in enumerate(
        ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
    ):
        lower, upper = stage[key]
        commands[walk, column] = lower + velocity_draws[walk, column] * (
            upper - lower
        )

    commands[modes <= HIGH_STAND, 3] = stage["walk_height"]
    crouch_low = modes == CROUCH_LOW
    commands[crouch_low, 3] = crouch_min_height + height_draws[crouch_low] * (
        crouch_focus_max_height - crouch_min_height
    )
    crouch_full = modes == CROUCH_FULL
    commands[crouch_full, 3] = crouch_min_height + height_draws[crouch_full] * (
        stage["walk_height"] - crouch_min_height
    )
    return commands


def walk_mask(modes):
    return modes == WALK


def high_mask(modes):
    return modes <= HIGH_STAND


def stand_mask(modes):
    return modes == HIGH_STAND


def shape_tracking_reward(raw, modes):
    return raw - (modes >= CROUCH_LOW).to(raw.dtype)


def weight_height_reward(raw, modes):
    return raw * (1.0 + (modes >= CROUCH_LOW).to(raw.dtype))


def compute_command_metrics(
    modes, commands, actual_height, linear_velocity, yaw_velocity
):
    result = {}
    masks = {
        "walk": modes == WALK,
        "high_stand": modes == HIGH_STAND,
        "crouch_low": modes == CROUCH_LOW,
        "crouch_full": modes == CROUCH_FULL,
    }
    height_error = torch.abs(actual_height - commands[:, 3])
    for name, mask in masks.items():
        result[f"{name}_fraction"] = mask.float().mean()
        if torch.any(mask):
            result[f"{name}_height_mae"] = height_error[mask].mean()

    walk = masks["walk"]
    if torch.any(walk):
        result["walk_x_velocity_mae"] = torch.abs(
            linear_velocity[walk, 0] - commands[walk, 0]
        ).mean()
        result["walk_y_velocity_mae"] = torch.abs(
            linear_velocity[walk, 1] - commands[walk, 1]
        ).mean()
        result["walk_yaw_velocity_mae"] = torch.abs(
            yaw_velocity[walk] - commands[walk, 2]
        ).mean()
    return result
