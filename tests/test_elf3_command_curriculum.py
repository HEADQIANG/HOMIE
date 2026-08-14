import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT
    / "HomieRL"
    / "legged_gym"
    / "legged_gym"
    / "utils"
    / "command_curriculum.py"
)


def load_module():
    assert MODULE_PATH.exists(), "command curriculum module is missing"
    spec = importlib.util.spec_from_file_location(
        "command_curriculum_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_cfg():
    return SimpleNamespace(
        enabled=True,
        command_stage="H0",
        crouch_min_height=0.30,
        crouch_focus_max_height=0.45,
        mode_probabilities=[0.60, 0.15, 0.15, 0.10],
        stage_presets={
            "H0": {
                "walk_height": 0.74,
                "lin_vel_x": [-0.20, 0.30],
                "lin_vel_y": [-0.10, 0.10],
                "ang_vel_yaw": [-0.20, 0.20],
            },
            "H4": {
                "walk_height": 1.00,
                "lin_vel_x": [-0.20, 0.30],
                "lin_vel_y": [-0.10, 0.10],
                "ang_vel_yaw": [-0.20, 0.20],
            },
        },
    )


def test_resolve_stage_returns_validated_copy():
    curriculum = load_module()

    preset = curriculum.resolve_stage(make_cfg(), "H4")

    assert preset == {
        "name": "H4",
        "walk_height": 1.0,
        "lin_vel_x": [-0.20, 0.30],
        "lin_vel_y": [-0.10, 0.10],
        "ang_vel_yaw": [-0.20, 0.20],
    }
    preset["lin_vel_x"][0] = -99.0
    assert make_cfg().stage_presets["H4"]["lin_vel_x"][0] == -0.20


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda cfg: setattr(
                cfg, "mode_probabilities", [0.50, 0.10, 0.25, 0.10]
            ),
            "sum to 1.0",
        ),
        (
            lambda cfg: setattr(
                cfg, "mode_probabilities", [0.50, 0.10, -0.10, 0.50]
            ),
            "finite non-negative",
        ),
        (
            lambda cfg: setattr(cfg, "crouch_min_height", 0.50),
            "must not exceed",
        ),
        (
            lambda cfg: cfg.stage_presets.update(
                {"bad": {"walk_height": 0.80}}
            ),
            "missing keys",
        ),
        (
            lambda cfg: cfg.stage_presets["H0"].update(
                {"lin_vel_x": [0.30, -0.20]}
            ),
            "lower bound must not exceed",
        ),
        (
            lambda cfg: cfg.stage_presets["H0"].update(
                {"ang_vel_yaw": [float("nan"), 0.20]}
            ),
            "two finite values",
        ),
        (
            lambda cfg: cfg.stage_presets["H0"].update(
                {"walk_height": float("inf")}
            ),
            "walk_height must be finite",
        ),
    ],
)
def test_validate_curriculum_rejects_invalid_configuration(mutation, message):
    curriculum = load_module()
    cfg = make_cfg()
    mutation(cfg)

    with pytest.raises(ValueError, match=message):
        curriculum.validate_curriculum_config(cfg)


def test_resolve_stage_rejects_unknown_name():
    curriculum = load_module()

    with pytest.raises(ValueError, match="Unknown command stage"):
        curriculum.resolve_stage(make_cfg(), "V9")


def test_configure_inference_stage_requires_explicit_stage():
    curriculum = load_module()
    commands_cfg = SimpleNamespace(crouch_walk_curriculum=make_cfg())

    with pytest.raises(ValueError, match="--command_stage is required"):
        curriculum.configure_inference_stage(
            commands_cfg=commands_cfg,
            stage_name=None,
            task_name="elf3",
        )


@pytest.mark.parametrize(
    ("stage_name", "walk_height"), [("H0", 0.74), ("H4", 1.0)]
)
def test_configure_inference_stage_applies_selected_stage(
    stage_name, walk_height
):
    curriculum = load_module()
    cfg = make_cfg()

    stage = curriculum.configure_inference_stage(
        commands_cfg=SimpleNamespace(crouch_walk_curriculum=cfg),
        stage_name=stage_name,
        task_name="elf3",
    )

    assert stage["name"] == stage_name
    assert stage["walk_height"] == walk_height
    assert cfg.command_stage == stage_name


def test_configure_inference_stage_preserves_non_curriculum_tasks():
    curriculum = load_module()
    commands_cfg = SimpleNamespace()

    assert curriculum.configure_inference_stage(
        commands_cfg=commands_cfg,
        stage_name=None,
        task_name="g1",
    ) is None

    with pytest.raises(ValueError, match="does not enable"):
        curriculum.configure_inference_stage(
            commands_cfg=commands_cfg,
            stage_name="H0",
            task_name="g1",
        )


@pytest.mark.parametrize(
    ("stage", "requested_height", "expected"),
    [
        ({"walk_height": 0.82}, None, 0.82),
        ({"walk_height": 0.82}, 0.75, 0.75),
        (None, None, 1.0),
        (None, 0.90, 0.90),
    ],
)
def test_resolve_inference_height_start(stage, requested_height, expected):
    curriculum = load_module()

    actual = curriculum.resolve_inference_height_start(
        stage=stage,
        requested_height=requested_height,
        base_height_target=1.0,
    )

    assert actual == expected


def test_sample_modes_maps_probability_boundaries():
    curriculum = load_module()
    draws = torch.tensor(
        [0.0, 0.59, 0.60, 0.749, 0.75, 0.899, 0.901, 0.999]
    )

    modes = curriculum.sample_modes(draws, [0.60, 0.15, 0.15, 0.10])

    assert modes.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_sample_modes_matches_configured_distribution():
    curriculum = load_module()
    generator = torch.Generator().manual_seed(20260813)
    draws = torch.rand(100_000, generator=generator)
    probabilities = torch.tensor([0.60, 0.15, 0.15, 0.10])

    modes = curriculum.sample_modes(draws, probabilities.tolist())
    fractions = torch.bincount(modes, minlength=4).float() / modes.numel()

    torch.testing.assert_close(
        fractions,
        probabilities,
        atol=0.005,
        rtol=0.0,
    )


def test_build_commands_applies_mutually_exclusive_mode_ranges():
    curriculum = load_module()
    modes = torch.tensor([curriculum.WALK, curriculum.HIGH_STAND,
                          curriculum.CROUCH_LOW, curriculum.CROUCH_FULL])
    stage = curriculum.resolve_stage(make_cfg(), "H4")
    velocity_draws = torch.tensor(
        [[0.25, 0.75, 1.0], [0.8, 0.8, 0.8],
         [0.6, 0.6, 0.6], [0.4, 0.4, 0.4]]
    )
    height_draws = torch.tensor([0.9, 0.8, 0.5, 0.5])

    commands = curriculum.build_commands(
        modes=modes,
        stage=stage,
        crouch_min_height=0.30,
        crouch_focus_max_height=0.45,
        velocity_draws=velocity_draws,
        height_draws=height_draws,
    )

    torch.testing.assert_close(
        commands[0], torch.tensor([-0.075, 0.05, 0.20, 1.00])
    )
    torch.testing.assert_close(commands[1], torch.tensor([0.0, 0.0, 0.0, 1.00]))
    torch.testing.assert_close(commands[2], torch.tensor([0.0, 0.0, 0.0, 0.375]))
    torch.testing.assert_close(commands[3], torch.tensor([0.0, 0.0, 0.0, 0.65]))


@pytest.mark.parametrize(
    ("velocity_draws", "height_draws", "message"),
    [
        (torch.zeros(3, 3), torch.zeros(4), "velocity_draws shape"),
        (torch.zeros(4, 3), torch.zeros(4, 1), "height_draws shape"),
        (
            torch.tensor([[float("nan"), 0.0, 0.0]]).repeat(4, 1),
            torch.zeros(4),
            "must be finite",
        ),
    ],
)
def test_build_commands_rejects_invalid_draws(
    velocity_draws, height_draws, message
):
    curriculum = load_module()

    with pytest.raises(ValueError, match=message):
        curriculum.build_commands(
            modes=torch.arange(4),
            stage=curriculum.resolve_stage(make_cfg(), "H4"),
            crouch_min_height=0.30,
            crouch_focus_max_height=0.45,
            velocity_draws=velocity_draws,
            height_draws=height_draws,
        )


def test_reward_shaping_removes_crouch_velocity_bonus():
    curriculum = load_module()
    modes = torch.arange(4)

    shaped = curriculum.shape_tracking_reward(
        torch.tensor([1.0, 0.8, 1.0, 0.25]), modes
    )

    torch.testing.assert_close(shaped, torch.tensor([1.0, 0.8, 0.0, -0.75]))


def test_height_reward_is_doubled_for_crouch_modes():
    curriculum = load_module()

    weighted = curriculum.weight_height_reward(
        torch.full((4,), 0.5), torch.arange(4)
    )

    torch.testing.assert_close(weighted, torch.tensor([0.5, 0.5, 1.0, 1.0]))


def test_command_mode_masks_select_expected_modes():
    curriculum = load_module()
    modes = torch.arange(4)

    assert curriculum.walk_mask(modes).tolist() == [True, False, False, False]
    assert curriculum.high_mask(modes).tolist() == [True, True, False, False]
    assert curriculum.stand_mask(modes).tolist() == [False, True, False, False]


def test_compute_command_metrics_reports_per_mode_errors_and_fractions():
    curriculum = load_module()
    modes = torch.tensor([0, 0, 1, 2, 3])
    commands = torch.tensor(
        [
            [0.2, -0.1, 0.3, 1.0],
            [-0.2, 0.1, -0.1, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.4],
            [0.0, 0.0, 0.0, 0.6],
        ]
    )
    actual_height = torch.tensor([0.9, 1.1, 0.95, 0.3, 0.8])
    linear_velocity = torch.tensor(
        [[0.1, -0.3], [0.0, 0.2], [9.0, 9.0], [9.0, 9.0], [9.0, 9.0]]
    )
    yaw_velocity = torch.tensor([0.1, -0.2, 9.0, 9.0, 9.0])

    metrics = curriculum.compute_command_metrics(
        modes, commands, actual_height, linear_velocity, yaw_velocity
    )

    expected = {
        "walk_fraction": 0.4,
        "high_stand_fraction": 0.2,
        "crouch_low_fraction": 0.2,
        "crouch_full_fraction": 0.2,
        "walk_height_mae": 0.1,
        "high_stand_height_mae": 0.05,
        "crouch_low_height_mae": 0.1,
        "crouch_full_height_mae": 0.2,
        "walk_x_velocity_mae": 0.15,
        "walk_y_velocity_mae": 0.15,
        "walk_yaw_velocity_mae": 0.15,
    }
    assert set(metrics) == set(expected)
    for key, value in expected.items():
        torch.testing.assert_close(metrics[key], torch.tensor(value))
        assert metrics[key].ndim == 0


def test_compute_command_metrics_omits_empty_mode_mae_without_nan():
    curriculum = load_module()

    metrics = curriculum.compute_command_metrics(
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, 4),
        torch.zeros(2),
        torch.zeros(2, 2),
        torch.zeros(2),
    )

    assert "high_stand_height_mae" not in metrics
    assert "crouch_low_height_mae" not in metrics
    assert "crouch_full_height_mae" not in metrics
    assert all(torch.isfinite(value) for value in metrics.values())
