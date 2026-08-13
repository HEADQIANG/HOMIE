import importlib.util
import json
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
    / "training_manifest.py"
)


def load_module():
    assert MODULE_PATH.exists(), "training manifest module is missing"
    spec = importlib.util.spec_from_file_location(
        "training_manifest_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_curriculum():
    return SimpleNamespace(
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
            }
        },
    )


def make_algorithm():
    return SimpleNamespace(
        learning_rate=1e-4,
        schedule="fixed",
        entropy_coef=0.001,
    )


def test_write_manifest_is_stable_idempotent_and_refuses_changes(tmp_path):
    manifest_module = load_module()
    manifest = {"schema": 1, "stage": {"name": "H0"}}

    path = manifest_module.write_manifest(tmp_path, manifest)
    first = path.read_text()
    same_path = manifest_module.write_manifest(tmp_path, manifest)

    assert path == tmp_path / "training_manifest.json"
    assert same_path == path
    assert path.read_text() == first
    assert json.loads(first) == manifest
    assert first.endswith("\n")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        manifest_module.write_manifest(
            tmp_path, {"schema": 1, "stage": {"name": "H1"}}
        )


def test_build_manifest_records_expanded_training_contract(tmp_path):
    manifest_module = load_module()
    rewards = SimpleNamespace(
        scales=SimpleNamespace(
            tracking_x_vel=1.5,
            tracking_y_vel=1.0,
            tracking_ang_vel=2.0,
            tracking_base_height=2.0,
        ),
        tracking_sigma=0.25,
        base_height_target=1.0,
    )

    manifest = manifest_module.build_manifest(
        curriculum_cfg=make_curriculum(),
        command_resampling_time=4.0,
        seed=7,
        rewards_cfg=rewards,
        algorithm_cfg=make_algorithm(),
        source_checkpoint="/logs/source/model_15800.pt",
        load_mode="warm_start",
        repo_root=tmp_path,
    )

    assert manifest["schema"] == 1
    assert manifest["stage"] == {
        "name": "H0",
        "walk_height": 0.74,
        "lin_vel_x": [-0.20, 0.30],
        "lin_vel_y": [-0.10, 0.10],
        "ang_vel_yaw": [-0.20, 0.20],
    }
    assert manifest["mode_probabilities"] == [0.60, 0.15, 0.15, 0.10]
    assert manifest["crouch"] == {
        "min_height": 0.30,
        "focus_max_height": 0.45,
    }
    assert manifest["command_resampling_time"] == 4.0
    assert manifest["source_checkpoint"] == "/logs/source/model_15800.pt"
    assert manifest["load_mode"] == "warm_start"
    assert manifest["seed"] == 7
    assert manifest["reward"]["scales"]["tracking_base_height"] == 2.0
    assert manifest["reward"]["crouch_height_mode_weight"] == 2.0
    assert manifest["reward"]["crouch_velocity_baseline"] == -1.0
    assert manifest["ppo"] == {
        "learning_rate": 1e-4,
        "schedule": "fixed",
        "entropy_coef": 0.001,
    }
    assert manifest["evaluation_thresholds"]["walk_survival_min"] == 0.95
    assert set(manifest["git"]) == {"commit", "dirty"}


def test_resume_contract_rejects_stage_probability_or_crouch_changes():
    manifest_module = load_module()
    base = {
        "stage": {"name": "H0", "walk_height": 0.74},
        "mode_probabilities": [0.60, 0.15, 0.15, 0.10],
        "crouch": {"min_height": 0.30, "focus_max_height": 0.45},
        "ppo": {
            "learning_rate": 1e-4,
            "schedule": "fixed",
            "entropy_coef": 0.001,
        },
    }

    manifest_module.validate_resume_contract(base, dict(base))
    for key, changed in [
        ("stage", {"name": "H1", "walk_height": 0.82}),
        ("mode_probabilities", [0.50, 0.20, 0.20, 0.10]),
        ("crouch", {"min_height": 0.25, "focus_max_height": 0.45}),
        (
            "ppo",
            {
                "learning_rate": 2e-4,
                "schedule": "fixed",
                "entropy_coef": 0.001,
            },
        ),
    ]:
        current = dict(base)
        current[key] = changed
        with pytest.raises(ValueError, match=key):
            manifest_module.validate_resume_contract(base, current)


def test_task_registry_writes_and_validates_manifest_before_loading():
    registry_path = (
        ROOT
        / "HomieRL"
        / "legged_gym"
        / "legged_gym"
        / "utils"
        / "task_registry.py"
    )
    source = registry_path.read_text()

    assert "build_manifest" in source
    assert "write_manifest" in source
    assert "read_manifest" in source
    assert "validate_resume_contract" in source
    assert "env.cfg.commands" in source
    assert '"crouch_walk_curriculum"' in source
    assert source.index("validate_resume_contract") < source.index(
        "runner.load("
    )
    assert "if log_dir is not None and curriculum_cfg is not None" in source
    assert "algorithm_cfg=train_cfg.algorithm" in source


def test_evaluation_manifest_requires_matching_stage_or_explicit_legacy_opt_out(
    tmp_path,
):
    manifest_module = load_module()
    checkpoint = tmp_path / "model_200.pt"
    checkpoint.touch()
    expected_stage = {
        "name": "H0",
        "walk_height": 0.74,
        "lin_vel_x": [-0.20, 0.30],
        "lin_vel_y": [-0.10, 0.10],
        "ang_vel_yaw": [-0.20, 0.20],
    }

    with pytest.raises(ValueError, match="manifest is missing"):
        manifest_module.validate_evaluation_manifest(
            checkpoint, expected_stage, allow_legacy=False
        )
    assert manifest_module.validate_evaluation_manifest(
        checkpoint, expected_stage, allow_legacy=True
    ) is None

    manifest_module.write_manifest(
        tmp_path, {"schema": 1, "stage": dict(expected_stage)}
    )
    loaded = manifest_module.validate_evaluation_manifest(
        checkpoint, expected_stage, allow_legacy=False
    )
    assert loaded["stage"] == expected_stage

    changed = dict(expected_stage)
    changed["name"] = "H1"
    with pytest.raises(ValueError, match="stage does not match"):
        manifest_module.validate_evaluation_manifest(
            checkpoint, changed, allow_legacy=False
        )
