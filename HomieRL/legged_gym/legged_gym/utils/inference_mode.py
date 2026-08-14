import math


CROUCH = "crouch"
WALK = "walk"
MODES = (CROUCH, WALK)
WALK_DEFAULTS = {"x_vel": 0.2, "y_vel": 0.0, "yaw_vel": 0.0}
STAGE_RANGES = {
    "x_vel": "lin_vel_x",
    "y_vel": "lin_vel_y",
    "yaw_vel": "ang_vel_yaw",
}


def resolve_play_command(
    *, play_mode, height_trajectory, x_vel, y_vel, yaw_vel, stage
):
    if play_mode not in (None, *MODES):
        raise ValueError(f"Unknown play mode: {play_mode}")
    if play_mode == WALK and height_trajectory:
        raise ValueError(
            "--height_trajectory cannot be used with --play_mode walk"
        )

    mode = play_mode or (CROUCH if height_trajectory else WALK)
    requested = {"x_vel": x_vel, "y_vel": y_vel, "yaw_vel": yaw_vel}
    for name, value in requested.items():
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if mode == CROUCH:
        if any(value not in (None, 0.0) for value in requested.values()):
            raise ValueError("crouch mode requires zero velocity")
        return {
            "mode": CROUCH,
            "x_vel": 0.0,
            "y_vel": 0.0,
            "yaw_vel": 0.0,
        }

    command = {"mode": WALK}
    defaults = WALK_DEFAULTS
    if stage is None:
        defaults = {**WALK_DEFAULTS, "x_vel": 0.0}
    for name, default in defaults.items():
        command[name] = default if requested[name] is None else requested[name]
    if stage is not None:
        for name, range_name in STAGE_RANGES.items():
            lower, upper = stage[range_name]
            if not lower <= command[name] <= upper:
                raise ValueError(
                    f"{name}={command[name]} is outside stage "
                    f"{stage['name']} {range_name} range [{lower}, {upper}]"
                )
    return command
