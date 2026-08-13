import json
import os
import subprocess
import tempfile
from pathlib import Path

MANIFEST_NAME = "training_manifest.json"

EVALUATION_THRESHOLDS = {
    "walk_survival_min": 0.95,
    "walk_height_mae_max": 0.05,
    "walk_roll_rms_max": 0.12,
    "walk_pitch_rms_max": 0.12,
    "static_height_mae_max": 0.05,
    "static_height_p90_max": 0.08,
    "static_low_survival_min": 0.90,
    "recovery_survival_min": 0.90,
    "recovery_low_height_mae_max": 0.06,
    "recovery_final_height_mae_max": 0.05,
}


def _public_values(obj):
    values = {}
    for name in dir(obj):
        if name.startswith("_"):
            continue
        value = getattr(obj, name)
        if isinstance(value, (bool, int, float, str)):
            values[name] = value
    return values


def _git_state(repo_root):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _expanded_stage(curriculum_cfg):
    name = curriculum_cfg.command_stage
    if name not in curriculum_cfg.stage_presets:
        raise ValueError(f"Unknown command stage: {name}")
    preset = curriculum_cfg.stage_presets[name]
    return {
        "name": name,
        "walk_height": float(preset["walk_height"]),
        "lin_vel_x": list(preset["lin_vel_x"]),
        "lin_vel_y": list(preset["lin_vel_y"]),
        "ang_vel_yaw": list(preset["ang_vel_yaw"]),
    }


def build_manifest(
    *,
    curriculum_cfg,
    command_resampling_time,
    seed,
    rewards_cfg,
    algorithm_cfg,
    source_checkpoint,
    load_mode,
    repo_root,
):
    return {
        "schema": 1,
        "stage": _expanded_stage(curriculum_cfg),
        "mode_probabilities": list(curriculum_cfg.mode_probabilities),
        "crouch": {
            "min_height": float(curriculum_cfg.crouch_min_height),
            "focus_max_height": float(
                curriculum_cfg.crouch_focus_max_height
            ),
        },
        "command_resampling_time": float(command_resampling_time),
        "source_checkpoint": (
            str(source_checkpoint) if source_checkpoint is not None else None
        ),
        "load_mode": load_mode,
        "seed": int(seed),
        "reward": {
            "scales": _public_values(rewards_cfg.scales),
            "tracking_sigma": float(rewards_cfg.tracking_sigma),
            "base_height_target": float(rewards_cfg.base_height_target),
            "crouch_height_mode_weight": 2.0,
            "crouch_velocity_baseline": -1.0,
        },
        "ppo": {
            "learning_rate": float(algorithm_cfg.learning_rate),
            "schedule": str(algorithm_cfg.schedule),
            "entropy_coef": float(algorithm_cfg.entropy_coef),
        },
        "evaluation_thresholds": dict(EVALUATION_THRESHOLDS),
        "git": _git_state(repo_root),
    }


def write_manifest(log_dir, manifest):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / MANIFEST_NAME
    serialized = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() == serialized:
            return path
        raise ValueError(
            f"Manifest differs at {path}; refusing to overwrite"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{MANIFEST_NAME}.", dir=str(log_dir), text=True
    )
    try:
        with os.fdopen(descriptor, "w") as temporary_file:
            temporary_file.write(serialized)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return path


def read_manifest(path):
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Training manifest is missing: {path}")
    with path.open() as manifest_file:
        return json.load(manifest_file)


def validate_resume_contract(source, current):
    for key in ("stage", "mode_probabilities", "crouch", "ppo"):
        if source.get(key) != current.get(key):
            raise ValueError(f"Resume manifest {key} does not match")


def validate_evaluation_manifest(checkpoint, expected_stage, allow_legacy=False):
    manifest_path = Path(checkpoint).parent / MANIFEST_NAME
    if not manifest_path.exists():
        if allow_legacy:
            return None
        raise ValueError(f"Training manifest is missing: {manifest_path}")
    manifest = read_manifest(manifest_path)
    if manifest.get("stage") != expected_stage:
        raise ValueError("Checkpoint manifest stage does not match evaluation stage")
    return manifest
