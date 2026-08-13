import math

import numpy as np


FIXED_THRESHOLDS = {
    "walk.survival": (0.95, "min"),
    "walk.height_mae": (0.05, "max"),
    "walk.roll_rms": (0.12, "max"),
    "walk.pitch_rms": (0.12, "max"),
    "static.height_mae": (0.05, "max"),
    "static.height_p90": (0.08, "max"),
    "static.low_survival": (0.90, "min"),
    "recovery.survival": (0.90, "min"),
    "recovery.low_height_mae": (0.06, "max"),
    "recovery.final_height_mae": (0.05, "max"),
}


def _finite_array(values):
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("metric values must be non-empty and finite")
    return array


def mae(values):
    return float(np.mean(np.abs(_finite_array(values))))


def rms(values):
    values = _finite_array(values)
    return float(math.sqrt(np.mean(np.square(values))))


def percentile90(values):
    return float(np.percentile(_finite_array(values), 90))


def velocity_thresholds(stage):
    def span(key):
        lower, upper = stage[key]
        return upper - lower

    return {
        "x_mae": max(0.10, 0.20 * span("lin_vel_x")),
        "y_mae": max(0.08, 0.20 * span("lin_vel_y")),
        "yaw_mae": max(0.12, 0.20 * span("ang_vel_yaw")),
    }


def evaluate_suite(metrics, velocity_limits):
    velocity = velocity_thresholds(velocity_limits)
    thresholds = {
        key: value for key, (value, _) in FIXED_THRESHOLDS.items()
    }
    for key, value in velocity.items():
        thresholds[f"walk.{key}"] = value

    directions = {
        key: direction for key, (_, direction) in FIXED_THRESHOLDS.items()
    }
    directions.update({f"walk.{key}": "max" for key in velocity})
    failures = []
    for path, threshold in thresholds.items():
        section, key = path.split(".", 1)
        value = metrics[section][key]
        if value is None or not math.isfinite(value):
            failures.append(path)
        elif directions[path] == "min" and value < threshold:
            failures.append(path)
        elif directions[path] == "max" and value > threshold:
            failures.append(path)
    return {
        "passed": not failures,
        "failures": failures,
        "thresholds": thresholds,
    }


def eligible_for_promotion(results):
    return len(results) >= 3 and all(
        item["passed"] for item in results[-3:]
    )
