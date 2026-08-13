import math


def training_height_bounds(*, base_height_target, height_offsets):
    return (
        base_height_target + min(height_offsets),
        base_height_target + max(height_offsets),
    )


def validate_height_trajectory(
    *,
    height_start,
    height_min,
    initial_hold_s,
    down_s,
    low_hold_s,
    up_s,
    training_height_min,
    training_height_max,
):
    parameters = {
        "height_start": height_start,
        "height_min": height_min,
        "initial_hold_s": initial_hold_s,
        "down_s": down_s,
        "low_hold_s": low_hold_s,
        "up_s": up_s,
        "training_height_min": training_height_min,
        "training_height_max": training_height_max,
    }
    for name, value in parameters.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if not training_height_min <= height_start <= training_height_max:
        raise ValueError(
            f"height_start must be within [{training_height_min}, {training_height_max}]"
        )
    if not training_height_min <= height_min <= training_height_max:
        raise ValueError(
            f"height_min must be within [{training_height_min}, {training_height_max}]"
        )
    if height_min > height_start:
        raise ValueError("height_min must not exceed height_start")
    if initial_hold_s < 0:
        raise ValueError("initial_hold_s must be non-negative")
    if down_s <= 0:
        raise ValueError("down_s must be positive")
    if low_hold_s < 0:
        raise ValueError("low_hold_s must be non-negative")
    if up_s <= 0:
        raise ValueError("up_s must be positive")


def set_policy_commands(
    *,
    commands,
    actor_obs,
    actor_proprioceptive_obs_length,
    one_step_obs,
    command_scale,
    x_vel,
    y_vel,
    yaw_vel,
    height,
    command_modes=None,
    mode=None,
):
    if (command_modes is None) != (mode is None):
        raise ValueError("command_modes and mode must be provided together")
    commands[:, 0] = x_vel
    commands[:, 1] = y_vel
    commands[:, 2] = yaw_vel
    commands[:, 4] = height

    latest_obs_start = actor_proprioceptive_obs_length - one_step_obs
    actor_obs[:, latest_obs_start:latest_obs_start + 3] = commands[:, :3] * command_scale
    actor_obs[:, latest_obs_start + 3] = commands[:, 4]
    if command_modes is not None:
        command_modes.fill_(mode)


def height_at_time(
    *,
    elapsed_s,
    height_start,
    height_min,
    initial_hold_s,
    down_s,
    low_hold_s,
    up_s,
):
    down_end_s = initial_hold_s + down_s
    low_hold_end_s = down_end_s + low_hold_s
    up_end_s = low_hold_end_s + up_s

    if elapsed_s <= initial_hold_s:
        return height_start
    if elapsed_s < down_end_s:
        progress = (elapsed_s - initial_hold_s) / down_s
        return height_start + progress * (height_min - height_start)
    if elapsed_s <= low_hold_end_s:
        return height_min
    if elapsed_s < up_end_s:
        progress = (elapsed_s - low_hold_end_s) / up_s
        return height_min + progress * (height_start - height_min)
    return height_start
