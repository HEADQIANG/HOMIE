import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _install_isaacgym_stub():
    isaacgym = types.ModuleType("isaacgym")
    isaacgym.__path__ = []
    isaacgym.gymapi = types.SimpleNamespace()
    isaacgym.gymutil = types.SimpleNamespace()
    isaacgym.gymtorch = types.SimpleNamespace()
    torch_utils = types.ModuleType("isaacgym.torch_utils")
    torch_utils.quat_apply = lambda quat, vec: vec
    torch_utils.normalize = lambda value, *args, **kwargs: value
    torch_utils.quat_rotate_inverse = lambda quat, vec: vec
    sys.modules["isaacgym"] = isaacgym
    sys.modules["isaacgym.gymapi"] = isaacgym.gymapi
    sys.modules["isaacgym.gymutil"] = isaacgym.gymutil
    sys.modules["isaacgym.gymtorch"] = isaacgym.gymtorch
    sys.modules["isaacgym.torch_utils"] = torch_utils


_install_isaacgym_stub()


def _load_module(module_name, relative_path):
    module_path = PROJECT_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_elf3_config_module():
    module_names = [
        "legged_gym",
        "legged_gym.envs",
        "legged_gym.envs.base",
        "legged_gym.envs.elf3",
        "legged_gym.envs.base.base_config",
        "legged_gym.envs.base.legged_robot_config",
        "legged_gym.envs.elf3.elf3_29dof_config",
    ]
    previous_modules = {name: sys.modules.get(name) for name in module_names}
    try:
        legged_gym = types.ModuleType("legged_gym")
        legged_gym.__path__ = [str(PROJECT_ROOT / "legged_gym")]
        envs = types.ModuleType("legged_gym.envs")
        envs.__path__ = [str(PROJECT_ROOT / "legged_gym/envs")]
        base = types.ModuleType("legged_gym.envs.base")
        base.__path__ = [str(PROJECT_ROOT / "legged_gym/envs/base")]
        elf3 = types.ModuleType("legged_gym.envs.elf3")
        elf3.__path__ = [str(PROJECT_ROOT / "legged_gym/envs/elf3")]
        sys.modules["legged_gym"] = legged_gym
        sys.modules["legged_gym.envs"] = envs
        sys.modules["legged_gym.envs.base"] = base
        sys.modules["legged_gym.envs.elf3"] = elf3

        _load_module(
            "legged_gym.envs.base.base_config",
            "legged_gym/envs/base/base_config.py",
        )
        _load_module(
            "legged_gym.envs.base.legged_robot_config",
            "legged_gym/envs/base/legged_robot_config.py",
        )
        return _load_module(
            "legged_gym.envs.elf3.elf3_29dof_config",
            "legged_gym/envs/elf3/elf3_29dof_config.py",
        )
    finally:
        for name, module in previous_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_legged_robot_module():
    module_names = [
        "legged_gym",
        "legged_gym.envs",
        "legged_gym.envs.base",
        "legged_gym.envs.base.base_task",
        "legged_gym.envs.base.legged_robot_config",
        "legged_gym.utils",
        "legged_gym.utils.math",
        "legged_gym.utils.helpers",
        "legged_gym.utils.sole_geometry",
        "legged_gym.envs.base.legged_robot",
    ]
    previous_modules = {name: sys.modules.get(name) for name in module_names}
    try:
        legged_gym = types.ModuleType("legged_gym")
        legged_gym.__path__ = [str(PROJECT_ROOT / "legged_gym")]
        legged_gym.LEGGED_GYM_ROOT_DIR = str(PROJECT_ROOT)
        legged_gym.envs = types.SimpleNamespace()
        envs = types.ModuleType("legged_gym.envs")
        envs.__path__ = [str(PROJECT_ROOT / "legged_gym/envs")]
        base = types.ModuleType("legged_gym.envs.base")
        base.__path__ = [str(PROJECT_ROOT / "legged_gym/envs/base")]
        utils = types.ModuleType("legged_gym.utils")
        utils.__path__ = [str(PROJECT_ROOT / "legged_gym/utils")]
        math_module = types.ModuleType("legged_gym.utils.math")
        math_module.quat_apply_yaw = lambda quat, vec: vec
        math_module.wrap_to_pi = lambda value: value
        math_module.torch_rand_sqrt_float = lambda *args, **kwargs: None
        helpers_module = types.ModuleType("legged_gym.utils.helpers")
        helpers_module.class_to_dict = lambda obj: obj
        base_task_module = types.ModuleType("legged_gym.envs.base.base_task")
        base_task_module.BaseTask = type("BaseTask", (), {})

        sys.modules["legged_gym"] = legged_gym
        sys.modules["legged_gym.envs"] = envs
        sys.modules["legged_gym.envs.base"] = base
        sys.modules["legged_gym.utils"] = utils
        sys.modules["legged_gym.utils.math"] = math_module
        sys.modules["legged_gym.utils.helpers"] = helpers_module
        sys.modules["legged_gym.envs.base.base_task"] = base_task_module
        sys.modules["legged_gym.utils.sole_geometry"] = sole_geometry
        _load_module(
            "legged_gym.envs.base.legged_robot_config",
            "legged_gym/envs/base/legged_robot_config.py",
        )
        return _load_module(
            "legged_gym.envs.base.legged_robot",
            "legged_gym/envs/base/legged_robot.py",
        )
    finally:
        for name, module in previous_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


sole_geometry = _load_module(
    "sole_geometry_under_test",
    "legged_gym/utils/sole_geometry.py",
)
make_sole_offsets = sole_geometry.make_sole_offsets
sole_points_from_link_pose = sole_geometry.sole_points_from_link_pose
Elf3RoughCfg = _load_elf3_config_module().Elf3RoughCfg


class VirtualSolePointsTest(unittest.TestCase):
    def test_make_sole_offsets_uses_foot_dimensions_and_center_offset(self):
        offsets = make_sole_offsets(
            length=0.24,
            width=0.08,
            center_offset=[0.03, 0.0, -0.041],
            device="cpu",
        )

        expected = torch.tensor(
            [
                [0.15, 0.04, -0.041],
                [0.15, -0.04, -0.041],
                [-0.09, 0.04, -0.041],
                [-0.09, -0.04, -0.041],
            ],
            dtype=torch.float,
        )
        torch.testing.assert_close(offsets, expected)

    def test_sole_points_follow_link_orientation(self):
        foot_pos = torch.tensor([[0.0, 0.0, 0.5]], dtype=torch.float)
        pitch_90_deg_xyzw = torch.tensor(
            [[0.0, 2.0 ** -0.5, 0.0, 2.0 ** -0.5]],
            dtype=torch.float,
        )
        offsets = make_sole_offsets(
            length=0.24,
            width=0.08,
            center_offset=[0.03, 0.0, -0.041],
            device="cpu",
        )

        sole_points = sole_points_from_link_pose(
            foot_pos,
            pitch_90_deg_xyzw,
            offsets,
        )

        self.assertEqual(sole_points.shape, (1, 4, 3))
        self.assertGreater(torch.var(sole_points[0, :, 2], unbiased=False).item(), 0.0)

    def test_elf3_enables_virtual_sole_points_with_small_weights(self):
        cfg = Elf3RoughCfg()

        self.assertTrue(cfg.asset.use_virtual_sole_points)
        self.assertEqual(cfg.asset.sole_length, 0.24)
        self.assertEqual(cfg.asset.sole_width, 0.08)
        self.assertEqual(cfg.rewards.scales.feet_ground_parallel, -0.05)
        self.assertEqual(cfg.rewards.scales.feet_parallel, -0.075)

    def test_get_feet_heights_keeps_link_height_when_virtual_sole_points_enabled(self):
        legged_robot = _load_legged_robot_module()
        robot = object.__new__(legged_robot.LeggedRobot)
        robot.cfg = types.SimpleNamespace(
            asset=types.SimpleNamespace(use_virtual_sole_points=True),
            terrain=types.SimpleNamespace(mesh_type="plane"),
        )
        robot.left_foot_indices = torch.tensor([0])
        robot.right_foot_indices = torch.tensor([1])
        robot.rigid_body_states = torch.zeros(1, 2, 13)
        robot.rigid_body_states[0, 0, 2] = 0.25
        robot.rigid_body_states[0, 1, 2] = 0.35
        robot.virtual_sole_offsets = torch.tensor(
            [
                [0.0, 0.0, -10.0],
                [0.0, 0.0, -20.0],
                [0.0, 0.0, -30.0],
                [0.0, 0.0, -40.0],
            ],
            dtype=torch.float,
        )

        feet_height, feet_height_var = legged_robot.LeggedRobot._get_feet_heights(robot)

        torch.testing.assert_close(feet_height, torch.tensor([[0.25, 0.35]]))
        torch.testing.assert_close(feet_height_var, torch.zeros(1, 2))

    def test_feet_parallel_uses_virtual_sole_points_only_when_both_feet_contact(self):
        legged_robot = _load_legged_robot_module()
        robot = object.__new__(legged_robot.LeggedRobot)
        robot.cfg = types.SimpleNamespace(
            asset=types.SimpleNamespace(use_virtual_sole_points=True),
        )
        robot.left_foot_indices = torch.tensor([0])
        robot.right_foot_indices = torch.tensor([1])
        robot.rigid_body_states = torch.zeros(1, 2, 13)
        robot.rigid_body_states[0, 0, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        robot.rigid_body_states[0, 1, :3] = torch.tensor([0.5, 0.0, 0.0])
        robot.rigid_body_states[0, 1, 3:7] = torch.tensor(
            [0.0, 0.0, 2.0 ** -0.5, 2.0 ** -0.5]
        )
        robot.virtual_sole_offsets = make_sole_offsets(
            length=0.24,
            width=0.08,
            center_offset=[0.03, 0.0, -0.041],
            device="cpu",
        )
        robot.commands = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.8]])

        robot.contact_filt = torch.tensor([[True, False]])
        no_reward = legged_robot.LeggedRobot._reward_feet_parallel(robot)
        robot.contact_filt = torch.tensor([[True, True]])
        gated_reward = legged_robot.LeggedRobot._reward_feet_parallel(robot)

        torch.testing.assert_close(no_reward, torch.zeros(1))
        self.assertGreater(gated_reward.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
