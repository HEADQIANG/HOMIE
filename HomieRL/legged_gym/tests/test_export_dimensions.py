import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _install_isaacgym_stub():
    isaacgym = types.ModuleType("isaacgym")
    isaacgym.gymapi = types.SimpleNamespace()
    isaacgym.gymutil = types.SimpleNamespace()
    sys.modules["isaacgym"] = isaacgym


def _load_module(module_name, relative_path):
    _install_isaacgym_stub()
    sys.path.insert(0, str(PROJECT_ROOT))
    module_path = PROJECT_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _IdentityActor(torch.nn.Module):
    def forward(self, x):
        return x


class _Encoder(torch.nn.Module):
    def forward(self, obs_history):
        batch_size = obs_history.shape[0]
        return torch.ones(batch_size, 5)


class _ActorCritic:
    def __init__(self):
        self.actor = _IdentityActor()
        self.estimator = types.SimpleNamespace(encoder=_Encoder())


class ExportDimensionTest(unittest.TestCase):
    def test_him_exporter_uses_configured_one_step_observation_width(self):
        helpers = _load_module("helpers_under_test", "legged_gym/utils/helpers.py")
        exporter = helpers.PolicyExporterHIM(
            _ActorCritic(),
            num_one_step_observations=80,
        )

        obs_history = torch.arange(2 * 480, dtype=torch.float32).reshape(2, 480)
        actor_input = exporter(obs_history)

        self.assertEqual(actor_input.shape, (2, 85))
        torch.testing.assert_close(actor_input[:, :80], obs_history[:, -80:])

    def test_onnx_dummy_input_uses_env_observation_width(self):
        export_onnx = _load_module(
            "export_onnx_under_test",
            "legged_gym/scripts/export_onnx.py",
        )
        env_cfg = types.SimpleNamespace(
            env=types.SimpleNamespace(num_observations=480),
        )

        dummy_input = export_onnx.make_dummy_input(env_cfg)

        self.assertEqual(dummy_input.shape, (1, 480))


if __name__ == "__main__":
    unittest.main()
