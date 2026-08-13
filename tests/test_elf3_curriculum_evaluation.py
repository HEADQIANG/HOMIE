import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT
    / "HomieRL"
    / "legged_gym"
    / "legged_gym"
    / "utils"
    / "curriculum_evaluation.py"
)


def load_module():
    assert MODULE_PATH.exists(), "curriculum evaluation module is missing"
    spec = importlib.util.spec_from_file_location(
        "curriculum_evaluation_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H0 = {
    "lin_vel_x": [-0.20, 0.30],
    "lin_vel_y": [-0.10, 0.10],
    "ang_vel_yaw": [-0.20, 0.20],
}
V3 = {
    "lin_vel_x": [-0.80, 1.20],
    "lin_vel_y": [-0.50, 0.50],
    "ang_vel_yaw": [-0.80, 0.80],
}


def passing_metrics():
    return {
        "walk": {
            "survival": 0.96,
            "height_mae": 0.04,
            "x_mae": 0.09,
            "y_mae": 0.07,
            "yaw_mae": 0.11,
            "roll_rms": 0.11,
            "pitch_rms": 0.11,
        },
        "static": {
            "height_mae": 0.04,
            "height_p90": 0.07,
            "low_survival": 0.91,
        },
        "recovery": {
            "survival": 0.91,
            "low_height_mae": 0.05,
            "final_height_mae": 0.04,
        },
    }


def test_basic_statistics():
    evaluation = load_module()

    assert evaluation.mae([1.0, -2.0, 3.0]) == pytest.approx(2.0)
    assert evaluation.rms([3.0, 4.0]) == pytest.approx((12.5) ** 0.5)
    assert evaluation.percentile90([0.0, 1.0, 2.0, 3.0, 4.0]) == pytest.approx(3.6)


def test_velocity_thresholds_expand_with_stage_span():
    evaluation = load_module()

    assert evaluation.velocity_thresholds(H0) == {
        "x_mae": pytest.approx(0.10),
        "y_mae": pytest.approx(0.08),
        "yaw_mae": pytest.approx(0.12),
    }
    assert evaluation.velocity_thresholds(V3) == {
        "x_mae": pytest.approx(0.40),
        "y_mae": pytest.approx(0.20),
        "yaw_mae": pytest.approx(0.32),
    }


def test_evaluate_suite_accepts_metrics_at_all_gates():
    evaluation = load_module()

    result = evaluation.evaluate_suite(passing_metrics(), H0)

    assert result["passed"] is True
    assert result["failures"] == []
    assert result["thresholds"]["walk.x_mae"] == pytest.approx(0.10)
    assert result["thresholds"]["recovery.survival"] == pytest.approx(0.90)


def test_evaluate_suite_treats_missing_samples_as_failure():
    evaluation = load_module()
    metrics = passing_metrics()
    metrics["recovery"]["low_height_mae"] = None

    result = evaluation.evaluate_suite(metrics, H0)

    assert result["passed"] is False
    assert result["failures"] == ["recovery.low_height_mae"]


@pytest.mark.parametrize(
    ("section", "key", "bad_value", "failure"),
    [
        ("walk", "survival", 0.94, "walk.survival"),
        ("walk", "height_mae", 0.051, "walk.height_mae"),
        ("walk", "x_mae", 0.101, "walk.x_mae"),
        ("walk", "y_mae", 0.081, "walk.y_mae"),
        ("walk", "yaw_mae", 0.121, "walk.yaw_mae"),
        ("walk", "roll_rms", 0.121, "walk.roll_rms"),
        ("walk", "pitch_rms", 0.121, "walk.pitch_rms"),
        ("static", "height_mae", 0.051, "static.height_mae"),
        ("static", "height_p90", 0.081, "static.height_p90"),
        ("static", "low_survival", 0.89, "static.low_survival"),
        ("recovery", "survival", 0.89, "recovery.survival"),
        ("recovery", "low_height_mae", 0.061, "recovery.low_height_mae"),
        ("recovery", "final_height_mae", 0.051, "recovery.final_height_mae"),
    ],
)
def test_evaluate_suite_reports_stable_failure_keys(
    section, key, bad_value, failure
):
    evaluation = load_module()
    metrics = passing_metrics()
    metrics[section][key] = bad_value

    result = evaluation.evaluate_suite(metrics, H0)

    assert result["passed"] is False
    assert result["failures"] == [failure]


def test_promotion_requires_last_three_results_to_pass():
    evaluation = load_module()

    assert not evaluation.eligible_for_promotion([{"passed": True}] * 2)
    assert not evaluation.eligible_for_promotion(
        [{"passed": True}, {"passed": False}, {"passed": True}]
    )
    assert evaluation.eligible_for_promotion(
        [{"passed": False}, {"passed": True}, {"passed": True}, {"passed": True}]
    )
