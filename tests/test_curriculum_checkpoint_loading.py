import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
RSL_RL = ROOT / "HomieRL" / "rsl_rl"
LEGGED_GYM = ROOT / "HomieRL" / "legged_gym"
sys.path.insert(0, str(RSL_RL))

from rsl_rl.runners.him_on_policy_runner import HIMOnPolicyRunner


class Recorder:
    def __init__(self):
        self.loaded = None

    def load_state_dict(self, state):
        self.loaded = state


def make_runner():
    runner = HIMOnPolicyRunner.__new__(HIMOnPolicyRunner)
    runner.device = "cpu"
    runner.current_learning_iteration = 0
    runner.alg = SimpleNamespace(
        actor_critic=SimpleNamespace(
            load_state_dict=Recorder().load_state_dict,
            estimator=SimpleNamespace(optimizer=Recorder()),
        ),
        optimizer=Recorder(),
    )
    return runner


def make_checkpoint(path):
    checkpoint = {
        "model_state_dict": {"actor.weight": torch.tensor([1.0])},
        "optimizer_state_dict": {"step": 10},
        "estimator_optimizer_state_dict": {"step": 20},
        "iter": 15800,
        "infos": {"source": "old"},
    }
    torch.save(checkpoint, path)
    return checkpoint


def test_warm_start_loads_only_model_weights(tmp_path):
    path = tmp_path / "model.pt"
    checkpoint = make_checkpoint(path)
    runner = make_runner()

    infos = runner.load(
        path, load_optimizer=False, restore_iteration=False
    )

    assert runner.current_learning_iteration == 0
    assert runner.alg.optimizer.loaded is None
    assert runner.alg.actor_critic.estimator.optimizer.loaded is None
    assert infos == checkpoint["infos"]


def test_resume_restores_optimizers_and_iteration(tmp_path):
    path = tmp_path / "model.pt"
    checkpoint = make_checkpoint(path)
    runner = make_runner()

    runner.load(path, load_optimizer=True, restore_iteration=True)

    assert runner.current_learning_iteration == 15800
    assert runner.alg.optimizer.loaded == checkpoint["optimizer_state_dict"]
    assert (
        runner.alg.actor_critic.estimator.optimizer.loaded
        == checkpoint["estimator_optimizer_state_dict"]
    )


def test_task_registry_dispatches_resume_and_warm_start_differently():
    source = (
        LEGGED_GYM / "legged_gym" / "utils" / "task_registry.py"
    ).read_text()

    assert 'getattr(args, "warm_start", False)' in source
    assert "train_cfg.runner.warm_start_path" in source
    assert "load_optimizer=True, restore_iteration=True" in source
    assert "load_optimizer=False" in source
    assert "restore_iteration=False" in source
