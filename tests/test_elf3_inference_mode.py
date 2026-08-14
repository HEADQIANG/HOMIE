import importlib.util
import math
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT
    / "HomieRL"
    / "legged_gym"
    / "legged_gym"
    / "utils"
    / "inference_mode.py"
)


def load_module():
    assert MODULE_PATH.exists(), "inference mode module is missing"
    spec = importlib.util.spec_from_file_location(
        "inference_mode_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_stage(
    name="H3", x=(-0.2, 0.3), y=(-0.1, 0.1), yaw=(-0.2, 0.2)
):
    return {
        "name": name,
        "walk_height": 0.96,
        "lin_vel_x": list(x),
        "lin_vel_y": list(y),
        "ang_vel_yaw": list(yaw),
    }


def resolve(module, **overrides):
    params = {
        "play_mode": None,
        "height_trajectory": False,
        "x_vel": None,
        "y_vel": None,
        "yaw_vel": None,
        "stage": make_stage(),
    }
    params.update(overrides)
    return module.resolve_play_command(**params)


def test_default_mode_walks_forward_at_point_two():
    module = load_module()

    command = resolve(module)

    assert command == {
        "mode": "walk",
        "x_vel": 0.2,
        "y_vel": 0.0,
        "yaw_vel": 0.0,
    }


def test_explicit_walk_uses_requested_velocities():
    module = load_module()

    command = resolve(
        module,
        play_mode="walk",
        x_vel=-0.1,
        y_vel=0.05,
        yaw_vel=0.1,
    )

    assert command == {
        "mode": "walk",
        "x_vel": -0.1,
        "y_vel": 0.05,
        "yaw_vel": 0.1,
    }


@pytest.mark.parametrize("play_mode", ["crouch", None])
def test_crouch_defaults_to_zero_velocity(play_mode):
    module = load_module()

    command = resolve(
        module,
        play_mode=play_mode,
        height_trajectory=play_mode is None,
    )

    assert command == {
        "mode": "crouch",
        "x_vel": 0.0,
        "y_vel": 0.0,
        "yaw_vel": 0.0,
    }


def test_walk_rejects_legacy_height_trajectory_flag():
    module = load_module()

    with pytest.raises(ValueError, match="height_trajectory"):
        resolve(module, play_mode="walk", height_trajectory=True)


def test_unknown_mode_is_rejected():
    module = load_module()

    with pytest.raises(ValueError, match="Unknown play mode"):
        resolve(module, play_mode="dance")


@pytest.mark.parametrize("velocity_name", ["x_vel", "y_vel", "yaw_vel"])
def test_crouch_rejects_explicit_nonzero_velocity(velocity_name):
    module = load_module()

    with pytest.raises(ValueError, match="crouch mode requires zero velocity"):
        resolve(module, play_mode="crouch", **{velocity_name: 0.01})


@pytest.mark.parametrize("velocity_name", ["x_vel", "y_vel", "yaw_vel"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_velocity_must_be_finite(velocity_name, value):
    module = load_module()

    with pytest.raises(ValueError, match=f"{velocity_name} must be finite"):
        resolve(module, play_mode="walk", **{velocity_name: value})


STAGES = [
    ("H0", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H1", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H2", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H3", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H4", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("V1", (-0.4, 0.6), (-0.2, 0.2), (-0.4, 0.4)),
    ("V2", (-0.6, 0.9), (-0.35, 0.35), (-0.6, 0.6)),
    ("V3", (-0.8, 1.2), (-0.5, 0.5), (-0.8, 0.8)),
]


@pytest.mark.parametrize(("name", "x", "y", "yaw"), STAGES)
def test_walk_accepts_all_stage_velocity_boundaries(name, x, y, yaw):
    module = load_module()
    stage = make_stage(name=name, x=x, y=y, yaw=yaw)

    lower = resolve(
        module,
        play_mode="walk",
        x_vel=x[0],
        y_vel=y[0],
        yaw_vel=yaw[0],
        stage=stage,
    )
    upper = resolve(
        module,
        play_mode="walk",
        x_vel=x[1],
        y_vel=y[1],
        yaw_vel=yaw[1],
        stage=stage,
    )

    assert (lower["x_vel"], lower["y_vel"], lower["yaw_vel"]) == (
        x[0],
        y[0],
        yaw[0],
    )
    assert (upper["x_vel"], upper["y_vel"], upper["yaw_vel"]) == (
        x[1],
        y[1],
        yaw[1],
    )


@pytest.mark.parametrize(
    ("velocity_name", "value", "range_name"),
    [
        ("x_vel", 0.31, "lin_vel_x"),
        ("y_vel", -0.11, "lin_vel_y"),
        ("yaw_vel", 0.21, "ang_vel_yaw"),
    ],
)
def test_walk_rejects_velocity_outside_stage_range(
    velocity_name, value, range_name
):
    module = load_module()

    with pytest.raises(ValueError, match=f"{velocity_name}.*H3.*{range_name}"):
        resolve(module, play_mode="walk", **{velocity_name: value})


def test_non_curriculum_walk_only_requires_finite_velocity():
    module = load_module()

    command = resolve(
        module,
        play_mode="walk",
        x_vel=2.0,
        y_vel=-1.0,
        yaw_vel=3.0,
        stage=None,
    )

    assert (command["x_vel"], command["y_vel"], command["yaw_vel"]) == (
        2.0,
        -1.0,
        3.0,
    )


def test_non_curriculum_default_preserves_zero_velocity():
    module = load_module()

    command = resolve(module, stage=None)

    assert command == {
        "mode": "walk",
        "x_vel": 0.0,
        "y_vel": 0.0,
        "yaw_vel": 0.0,
    }
