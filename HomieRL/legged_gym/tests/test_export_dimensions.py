import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _install_isaacgym_stub(parse_arguments=None):
    isaacgym = types.ModuleType("isaacgym")
    isaacgym.gymapi = types.SimpleNamespace()
    isaacgym.gymutil = types.SimpleNamespace(parse_arguments=parse_arguments)
    sys.modules["isaacgym"] = isaacgym


def _load_module(module_name, relative_path, parse_arguments=None):
    _install_isaacgym_stub(parse_arguments=parse_arguments)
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
    def test_get_args_appends_script_parameters_without_mutating_input(self):
        captured = {}

        def parse_arguments(**kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(rl_device="cuda:0")

        helpers = _load_module(
            "helpers_args_under_test",
            "legged_gym/utils/helpers.py",
            parse_arguments=parse_arguments,
        )
        script_parameters = [{"name": "--height_trajectory", "action": "store_true"}]

        args = helpers.get_args(custom_parameters=script_parameters)

        parameter_names = [parameter["name"] for parameter in captured["custom_parameters"]]
        self.assertIn("--task", parameter_names)
        self.assertIn("--command_stage", parameter_names)
        self.assertIn("--warm_start", parameter_names)
        self.assertEqual(parameter_names[-1], "--height_trajectory")
        self.assertEqual(script_parameters, [{"name": "--height_trajectory", "action": "store_true"}])
        self.assertEqual(args.sim_device, "cuda:0")

    def test_checkpoint_loading_arguments_are_explicit_and_mutually_exclusive(self):
        helpers = _load_module("helpers_validation_under_test", "legged_gym/utils/helpers.py")

        valid = types.SimpleNamespace(
            resume=False, warm_start=True, load_run="run", checkpoint=15800
        )
        self.assertIs(helpers.validate_checkpoint_args(valid), valid)

        cases = [
            (
                types.SimpleNamespace(
                    resume=True,
                    warm_start=True,
                    load_run="run",
                    checkpoint=15800,
                ),
                "mutually exclusive",
            ),
            (
                types.SimpleNamespace(
                    resume=False, warm_start=True, load_run=None, checkpoint=15800
                ),
                "load_run",
            ),
            (
                types.SimpleNamespace(
                    resume=True, warm_start=False, load_run="run", checkpoint=None
                ),
                "checkpoint",
            ),
            (
                types.SimpleNamespace(
                    resume=True, warm_start=False, load_run="run", checkpoint=-1
                ),
                "non-negative",
            ),
        ]
        for args, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    helpers.validate_checkpoint_args(args)

    def test_train_applies_command_stage_before_environment_creation(self):
        train_source = (
            PROJECT_ROOT / "legged_gym" / "scripts" / "train.py"
        ).read_text()

        self.assertIn("task_registry.get_cfgs", train_source)
        self.assertIn("apply_stage", train_source)
        self.assertIn("env_cfg=env_cfg", train_source)
        self.assertIn("train_cfg=train_cfg", train_source)
        self.assertLess(
            train_source.index("apply_stage"),
            train_source.index("task_registry.make_env"),
        )

    def test_play_applies_inference_stage_before_height_and_environment(self):
        play_source = (
            PROJECT_ROOT / "legged_gym" / "scripts" / "play.py"
        ).read_text()

        self.assertIn("configure_inference_stage(", play_source)
        self.assertIn("resolve_inference_height_start(", play_source)
        self.assertLess(
            play_source.index("configure_inference_stage("),
            play_source.index("training_height_bounds("),
        )
        self.assertLess(
            play_source.index("configure_inference_stage("),
            play_source.index("task_registry.make_env"),
        )
        self.assertIn("stage=stage", play_source)
        self.assertIn("requested_height=args.height_start", play_source)

    def test_play_exposes_and_resolves_dual_inference_modes(self):
        play_source = (
            PROJECT_ROOT / "legged_gym" / "scripts" / "play.py"
        ).read_text()

        for parameter in ("--play_mode", "--x_vel", "--y_vel", "--yaw_vel"):
            self.assertIn(parameter, play_source)
        self.assertIn("resolve_play_command(", play_source)
        self.assertLess(
            play_source.index("resolve_play_command("),
            play_source.index("task_registry.make_env"),
        )

    def test_him_exporter_uses_configured_one_step_observation_width(self):
        helpers = _load_module("helpers_under_test", "legged_gym/utils/helpers.py")
        exporter = helpers.PolicyExporterHIM(
            _ActorCritic(),
            num_one_step_observations=78,
        )

        obs_history = torch.arange(2 * 468, dtype=torch.float32).reshape(2, 468)
        actor_input = exporter(obs_history)

        self.assertEqual(actor_input.shape, (2, 83))
        torch.testing.assert_close(actor_input[:, :78], obs_history[:, -78:])

    def test_onnx_dummy_input_uses_env_observation_width(self):
        export_onnx = _load_module(
            "export_onnx_under_test",
            "legged_gym/scripts/export_onnx.py",
        )
        env_cfg = types.SimpleNamespace(
            env=types.SimpleNamespace(num_observations=468),
        )

        dummy_input = export_onnx.make_dummy_input(env_cfg)

        self.assertEqual(dummy_input.shape, (1, 468))


if __name__ == "__main__":
    unittest.main()
