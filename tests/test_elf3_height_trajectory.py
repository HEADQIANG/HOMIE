import importlib.util
import math
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY_MODULE = (
    ROOT / "HomieRL" / "legged_gym" / "legged_gym" / "utils" / "height_trajectory.py"
)


def _load_trajectory_module():
    assert TRAJECTORY_MODULE.exists(), "ELF3 height trajectory module is missing"
    spec = importlib.util.spec_from_file_location("height_trajectory_under_test", TRAJECTORY_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("elapsed_s", "expected_height"),
    [
        (0.0, 1.0),
        (1.0, 1.0),
        (2.5, 0.625),
        (4.0, 0.25),
        (5.0, 0.25),
        (6.5, 0.625),
        (8.0, 1.0),
        (20.0, 1.0),
    ],
)
def test_height_at_time_follows_one_shot_crouch_profile(elapsed_s, expected_height):
    trajectory = _load_trajectory_module()

    actual_height = trajectory.height_at_time(
        elapsed_s=elapsed_s,
        height_start=1.0,
        height_min=0.25,
        initial_hold_s=1.0,
        down_s=3.0,
        low_hold_s=1.0,
        up_s=3.0,
    )

    assert math.isclose(actual_height, expected_height, abs_tol=1e-9)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"height_start": 0.24}, "height_start must be within"),
        ({"height_start": 1.01}, "height_start must be within"),
        ({"height_min": 0.24}, "height_min must be within"),
        ({"height_min": 1.01}, "height_min must be within"),
        ({"height_start": 0.4, "height_min": 0.5}, "height_min must not exceed height_start"),
        ({"initial_hold_s": -0.1}, "initial_hold_s must be non-negative"),
        ({"down_s": 0.0}, "down_s must be positive"),
        ({"down_s": -0.1}, "down_s must be positive"),
        ({"low_hold_s": -0.1}, "low_hold_s must be non-negative"),
        ({"up_s": 0.0}, "up_s must be positive"),
        ({"up_s": -0.1}, "up_s must be positive"),
    ],
)
def test_validate_height_trajectory_rejects_invalid_parameters(overrides, message):
    trajectory = _load_trajectory_module()
    params = {
        "height_start": 1.0,
        "height_min": 0.25,
        "initial_hold_s": 1.0,
        "down_s": 3.0,
        "low_hold_s": 1.0,
        "up_s": 3.0,
        "training_height_min": 0.25,
        "training_height_max": 1.0,
    }
    params.update(overrides)

    with pytest.raises(ValueError, match=message):
        trajectory.validate_height_trajectory(**params)


def test_validate_height_trajectory_accepts_training_boundaries():
    trajectory = _load_trajectory_module()

    trajectory.validate_height_trajectory(
        height_start=1.0,
        height_min=0.25,
        initial_hold_s=0.0,
        down_s=3.0,
        low_hold_s=0.0,
        up_s=3.0,
        training_height_min=0.25,
        training_height_max=1.0,
    )


def test_training_height_bounds_are_derived_from_base_target_and_offsets():
    trajectory = _load_trajectory_module()

    actual_min, actual_max = trajectory.training_height_bounds(
        base_height_target=1.0,
        height_offsets=[-0.75, 0.0],
    )

    assert math.isclose(actual_min, 0.25, abs_tol=1e-9)
    assert math.isclose(actual_max, 1.0, abs_tol=1e-9)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"height_start": math.nan}, "height_start must be finite"),
        ({"height_min": math.inf}, "height_min must be finite"),
        ({"initial_hold_s": math.nan}, "initial_hold_s must be finite"),
        ({"down_s": math.inf}, "down_s must be finite"),
        ({"low_hold_s": math.nan}, "low_hold_s must be finite"),
        ({"up_s": math.inf}, "up_s must be finite"),
    ],
)
def test_validate_height_trajectory_rejects_non_finite_parameters(overrides, message):
    trajectory = _load_trajectory_module()
    params = {
        "height_start": 1.0,
        "height_min": 0.25,
        "initial_hold_s": 1.0,
        "down_s": 3.0,
        "low_hold_s": 1.0,
        "up_s": 3.0,
        "training_height_min": 0.25,
        "training_height_max": 1.0,
    }
    params.update(overrides)

    with pytest.raises(ValueError, match=message):
        trajectory.validate_height_trajectory(**params)


def test_set_policy_commands_updates_environment_and_latest_observation_only():
    trajectory = _load_trajectory_module()
    commands = torch.full((2, 5), -99.0)
    actor_obs = torch.arange(2 * 14, dtype=torch.float32).reshape(2, 14)
    original_obs = actor_obs.clone()
    command_scale = torch.tensor([2.0, 3.0, 4.0])

    trajectory.set_policy_commands(
        commands=commands,
        actor_obs=actor_obs,
        actor_proprioceptive_obs_length=12,
        one_step_obs=6,
        command_scale=command_scale,
        x_vel=0.1,
        y_vel=-0.2,
        yaw_vel=0.3,
        height=0.49,
    )

    torch.testing.assert_close(commands[:, :3], torch.tensor([[0.1, -0.2, 0.3]]).repeat(2, 1))
    torch.testing.assert_close(commands[:, 4], torch.full((2,), 0.49))
    torch.testing.assert_close(actor_obs[:, :6], original_obs[:, :6])
    torch.testing.assert_close(
        actor_obs[:, 6:10],
        torch.tensor([[0.2, -0.6, 1.2, 0.49]]).repeat(2, 1),
    )
    torch.testing.assert_close(actor_obs[:, 10:], original_obs[:, 10:])


def test_set_policy_commands_synchronizes_curriculum_mode():
    trajectory = _load_trajectory_module()
    commands = torch.zeros(2, 5)
    actor_obs = torch.zeros(2, 14)
    command_modes = torch.full((2,), -1, dtype=torch.long)

    trajectory.set_policy_commands(
        commands=commands,
        actor_obs=actor_obs,
        actor_proprioceptive_obs_length=12,
        one_step_obs=6,
        command_scale=torch.ones(3),
        x_vel=0.0,
        y_vel=0.0,
        yaw_vel=0.0,
        height=0.4,
        command_modes=command_modes,
        mode=2,
    )

    assert command_modes.tolist() == [2, 2]


@pytest.mark.parametrize(
    ("command_modes", "mode"),
    [(torch.zeros(2, dtype=torch.long), None), (None, 2)],
)
def test_set_policy_commands_requires_both_mode_arguments(command_modes, mode):
    trajectory = _load_trajectory_module()

    with pytest.raises(ValueError, match="command_modes and mode"):
        trajectory.set_policy_commands(
            commands=torch.zeros(2, 5),
            actor_obs=torch.zeros(2, 14),
            actor_proprioceptive_obs_length=12,
            one_step_obs=6,
            command_scale=torch.ones(3),
            x_vel=0.0,
            y_vel=0.0,
            yaw_vel=0.0,
            height=0.4,
            command_modes=command_modes,
            mode=mode,
        )
