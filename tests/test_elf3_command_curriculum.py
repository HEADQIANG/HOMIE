import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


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
        mode_probabilities=[0.50, 0.10, 0.25, 0.15],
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
