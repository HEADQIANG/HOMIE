import ast
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
LEGGED_GYM = ROOT / "HomieRL" / "legged_gym"
RSL_RL = ROOT / "HomieRL" / "rsl_rl"
ELF3_URDF = LEGGED_GYM / "resources" / "robots" / "elf3_description" / "urdf" / "elf3.urdf"
ELF3_CFG = LEGGED_GYM / "legged_gym" / "envs" / "elf3" / "elf3_29dof_config.py"
BASE_CFG = LEGGED_GYM / "legged_gym" / "envs" / "base" / "legged_robot_config.py"
LEGGED_ROBOT = LEGGED_GYM / "legged_gym" / "envs" / "base" / "legged_robot.py"
PLAY_SCRIPT = LEGGED_GYM / "legged_gym" / "scripts" / "play.py"
EVALUATE_SCRIPT = (
    LEGGED_GYM / "legged_gym" / "scripts" / "evaluate_elf3_curriculum.py"
)
if str(LEGGED_GYM) not in sys.path:
    sys.path.insert(0, str(LEGGED_GYM))
if str(RSL_RL) not in sys.path:
    sys.path.insert(0, str(RSL_RL))

ELF3_JOINTS = [
    "waist_y_joint",
    "waist_z_joint",
    "l_hip_y_joint",
    "l_hip_x_joint",
    "l_hip_z_joint",
    "l_knee_y_joint",
    "l_ankle_y_joint",
    "l_ankle_x_joint",
    "r_hip_y_joint",
    "r_hip_x_joint",
    "r_hip_z_joint",
    "r_knee_y_joint",
    "r_ankle_y_joint",
    "r_ankle_x_joint",
    "l_shoulder_y_joint",
    "l_shoulder_x_joint",
    "l_shoulder_z_joint",
    "l_elbow_y_joint",
    "l_wrist_x_joint",
    "l_wrist_y_joint",
    "l_wrist_z_joint",
    "r_shoulder_y_joint",
    "r_shoulder_x_joint",
    "r_shoulder_z_joint",
    "r_elbow_y_joint",
    "r_wrist_x_joint",
    "r_wrist_y_joint",
    "r_wrist_z_joint",
]

POLICY_JOINTS = ELF3_JOINTS[2:14]
UPPER_INDICES = [0, 1, *range(14, 28)]
ELF3_DOF_MIRROR_INDICES = [
    0,
    1,
    8,
    9,
    10,
    11,
    12,
    13,
    2,
    3,
    4,
    5,
    6,
    7,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
]
ELF3_DOF_MIRROR_SIGNS = [
    1,
    -1,
    1,
    -1,
    -1,
    1,
    1,
    -1,
    1,
    -1,
    -1,
    1,
    1,
    -1,
    1,
    -1,
    -1,
    1,
    -1,
    1,
    -1,
    1,
    -1,
    -1,
    1,
    -1,
    1,
    -1,
]
ELF3_ACTION_MIRROR_INDICES = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
ELF3_ACTION_MIRROR_SIGNS = [1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1]


def _active_joint_names(urdf_path):
    root = ET.parse(urdf_path).getroot()
    return [joint.get("name") for joint in root.findall("joint") if joint.get("type") != "fixed"]


def _load_class_attrs(path, class_name):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return _class_to_dict(node)
    raise AssertionError(f"{class_name} not found in {path}")


def _class_to_dict(class_node):
    result = {}
    for stmt in class_node.body:
        if isinstance(stmt, ast.Assign):
            value = _eval_config_expr(stmt.value, result)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = value
        elif isinstance(stmt, ast.ClassDef):
            result[stmt.name] = _class_to_dict(stmt)
    return result


def _eval_config_expr(node, scope):
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError):
        pass

    if isinstance(node, ast.Name):
        return scope[node.id]
    if isinstance(node, ast.BinOp):
        left = _eval_config_expr(node.left, scope)
        right = _eval_config_expr(node.right, scope)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
    raise AssertionError(f"Unsupported config expression: {ast.dump(node)}")


def _find_class_source(path, class_name):
    source = path.read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{class_name} not found in {path}")


def _method_source(path, method_name):
    source = path.read_text()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{method_name} not found in {path}")


def _run_legged_robot_behavior_script(script):
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), env["PATH"]))
    python_path = os.pathsep.join((str(LEGGED_GYM), str(RSL_RL)))
    if env.get("PYTHONPATH"):
        python_path = os.pathsep.join((python_path, env["PYTHONPATH"]))
    env["PYTHONPATH"] = python_path
    subprocess.run([sys.executable, "-c", script], check=True, env=env)


def test_elf3_asset_is_copied_with_expected_urdf_invariants():
    assert ELF3_URDF.exists()

    root = ET.parse(ELF3_URDF).getroot()
    assert _active_joint_names(ELF3_URDF) == ELF3_JOINTS

    waist_x_joint = root.find("./joint[@name='waist_x_joint']")
    assert waist_x_joint is not None
    assert waist_x_joint.get("type") == "fixed"
    assert waist_x_joint.find("origin").get("xyz") == "0 0 0"
    assert waist_x_joint.find("origin").get("rpy") == "0 0 0"
    parent = waist_x_joint.find("parent")
    child = waist_x_joint.find("child")
    assert parent is not None
    assert parent.get("link") == "waist_y_link"
    assert child is not None
    assert child.get("link") == "waist_x_link"
    assert waist_x_joint.find("axis") is None
    assert waist_x_joint.find("limit") is None

    link_names = {link.get("name") for link in root.findall("link")}
    for link in [
        "torso_link",
        "imu_link",
        "waist_x_link",
        "l_ankle_x_link",
        "r_ankle_x_link",
        "l_wrist_z_link",
        "r_wrist_z_link",
    ]:
        assert link in link_names

    for mesh in root.findall(".//mesh"):
        filename = mesh.get("filename")
        assert filename
        mesh_path = (ELF3_URDF.parent / filename).resolve()
        assert mesh_path.exists(), filename


def test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping():
    cfg = _load_class_attrs(ELF3_CFG, "Elf3RoughCfg")
    env = cfg["env"]
    assert env["num_dofs"] == 28
    assert env["num_actions"] == 12
    assert env["num_one_step_observations"] == 78
    assert env["num_observations"] == 468
    assert env["num_one_step_privileged_obs"] == 81
    assert env["num_privileged_obs"] == 81
    assert cfg["commands"]["ranges"]["height"] == [-0.70, 0.0]
    curriculum = cfg["commands"]["crouch_walk_curriculum"]
    assert curriculum["enabled"] is True
    assert curriculum["command_stage"] == "H0"
    assert curriculum["crouch_min_height"] == 0.30
    assert curriculum["crouch_focus_max_height"] == 0.45
    assert curriculum["mode_probabilities"] == [0.60, 0.15, 0.15, 0.10]
    assert list(curriculum["stage_presets"]) == [
        "H0",
        "H1",
        "H2",
        "H3",
        "H4",
        "V1",
        "V2",
        "V3",
    ]
    assert cfg["rewards"]["base_height_target"] == 1.0

    init_state = cfg["init_state"]
    assert "waist_x_joint" not in init_state["default_joint_angles"]

    control = cfg["control"]
    assert "waist_x" not in control["stiffness"]
    assert "waist_x" not in control["damping"]

    asset = cfg["asset"]
    assert asset["collapse_fixed_joints"] is False
    assert asset["policy_controlled_joints"] == POLICY_JOINTS
    active_joints = _active_joint_names(ELF3_URDF)
    lower_indices = [active_joints.index(name) for name in asset["policy_controlled_joints"]]
    upper_indices = [idx for idx in range(len(active_joints)) if idx not in lower_indices]

    assert lower_indices == list(range(2, 14))
    assert upper_indices == UPPER_INDICES
    assert asset["upper_body_link"] == "torso_link"
    assert asset["imu_link"] == "imu_link"
    assert asset["left_hand_link"] == "l_wrist_z_link"
    assert asset["right_hand_link"] == "r_wrist_z_link"
    assert cfg["rewards"]["scales"]["feet_ground_parallel"] == -0.05
    assert cfg["rewards"]["scales"]["feet_parallel"] == -0.075

    ppo = _load_class_attrs(ELF3_CFG, "Elf3RoughCfgPPO")
    assert ppo["algorithm"]["learning_rate"] == 1e-4
    assert ppo["algorithm"]["schedule"] == "fixed"
    assert ppo["algorithm"]["entropy_coef"] == 0.001
    assert ppo["algorithm"]["use_flip"] is True
    assert ppo["algorithm"]["symmetry_scale"] == 1.0
    mirror = ppo["algorithm"]["mirror"]
    assert mirror["dof_mirror_indices"] == ELF3_DOF_MIRROR_INDICES
    assert mirror["dof_mirror_signs"] == ELF3_DOF_MIRROR_SIGNS
    assert mirror["action_mirror_indices"] == ELF3_ACTION_MIRROR_INDICES
    assert mirror["action_mirror_signs"] == ELF3_ACTION_MIRROR_SIGNS
    assert mirror["obs_mirror_signs"] == [1, -1, -1, 1, -1, 1, -1, 1, -1, 1]
    assert mirror["critic_tail_mirror_signs"] == [1, -1, 1]


def test_command_curriculum_is_explicitly_gated_in_shared_environment():
    source = LEGGED_ROBOT.read_text()
    parse_cfg = _method_source(LEGGED_ROBOT, "_parse_cfg")
    init_buffers = _method_source(LEGGED_ROBOT, "_init_buffers")
    resample = _method_source(LEGGED_ROBOT, "_resample_commands")

    assert "command_curriculum_enabled" in parse_cfg
    assert "resolve_stage" in parse_cfg
    assert "self.command_modes" in init_buffers
    assert "self.command_modes" not in _method_source(
        LEGGED_ROBOT, "compute_observations"
    )
    assert "if not self.cfg.commands.use_random:" in resample
    assert "if self.command_curriculum_enabled:" in resample
    assert "sample_modes" in resample
    assert "build_commands" in resample
    assert "self.commands[env_ids, 0:3]" in resample
    assert "self.commands[env_ids, 4]" in resample
    assert source.count("command_curriculum_enabled") >= 3


def test_curriculum_rewards_use_mode_masks_without_height_gates():
    source = LEGGED_ROBOT.read_text()
    assert "def _walk_command_mask" in source
    assert "def _high_command_mask" in source
    assert "def _stand_command_mask" in source

    shaped_rewards = (
        "_reward_tracking_x_vel",
        "_reward_tracking_y_vel",
        "_reward_tracking_ang_vel",
    )
    for name in shaped_rewards:
        method = _method_source(LEGGED_ROBOT, name)
        assert "shape_tracking_reward" in method

    assert "weight_height_reward" in _method_source(
        LEGGED_ROBOT, "_reward_tracking_base_height"
    )

    masks = {
        "_reward_lin_vel_z": "_high_command_mask",
        "_reward_deviation_hip_joint": "_high_command_mask",
        "_reward_deviation_ankle_joint": "_high_command_mask",
        "_reward_feet_clearance": "_walk_command_mask",
        "_reward_feet_parallel": "_high_command_mask",
        "_reward_stand_still": "_stand_command_mask",
    }
    for name, mask_name in masks.items():
        method = _method_source(LEGGED_ROBOT, name)
        assert mask_name in method
        assert "0.71" not in method
        assert "0.735" not in method

    for name in ("_reward_feet_distance_lateral", "_reward_knee_distance_lateral"):
        method = _method_source(LEGGED_ROBOT, name)
        assert "_high_command_mask" in method
        assert "0.735" not in method

    assert "_high_command_mask" not in _method_source(
        LEGGED_ROBOT, "_reward_deviation_knee_joint"
    )


def test_curriculum_metrics_are_exposed_and_logged_per_iteration():
    post_step = _method_source(LEGGED_ROBOT, "post_physics_step")
    runner = (RSL_RL / "rsl_rl" / "runners" / "him_on_policy_runner.py").read_text()

    assert "compute_command_metrics" in post_step
    assert 'self.extras["metrics"]' in post_step
    assert post_step.index("compute_command_metrics") < post_step.index(
        "self.reset_idx(env_ids)"
    )
    assert "metric_values = {}" in runner
    assert 'infos.get("metrics", {})' in runner
    assert "Metric/" in runner


def test_curriculum_evaluation_script_has_three_suites_and_stable_output():
    assert EVALUATE_SCRIPT.exists()
    source = EVALUATE_SCRIPT.read_text()

    for function_name in (
        "evaluate_walk",
        "evaluate_static_heights",
        "evaluate_recovery",
    ):
        assert f"def {function_name}" in source
    for argument in ("--command_stage", "--load_run", "--checkpoint", "--output"):
        assert argument in source
    assert "json.dump" in source
    assert '"schema"' in source
    assert '"thresholds"' in source
    assert '"failures"' in source
    assert '"PASS"' in source
    assert '"FAIL"' in source
    assert "env_cfg.noise.add_noise = False" in source
    assert "env_cfg.commands.use_random = False" in source
    assert "env_cfg.terrain.mesh_type = \"plane\"" in source
    assert "env_cfg.env.freeze_upper_body = True" in source
    assert "--allow_legacy_checkpoint" in source
    assert "validate_evaluation_manifest" in source
    assert "args.checkpoint < 0" in source


def test_training_fails_fast_on_non_finite_commands_rewards_and_metrics():
    step = _method_source(LEGGED_ROBOT, "step")
    compute_reward = _method_source(LEGGED_ROBOT, "compute_reward")
    post_step = _method_source(LEGGED_ROBOT, "post_physics_step")

    assert "_assert_finite_tensor" in step
    assert '"commands"' in step
    assert "_assert_finite_tensor" in compute_reward
    assert "reward term" in compute_reward
    assert '"total reward"' in compute_reward
    assert "_assert_finite_tensor" in post_step
    assert "metric" in post_step
    assert "ipdb" not in compute_reward


def test_elf3_task_is_registered_without_replacing_g1():
    envs_init = (LEGGED_GYM / "legged_gym" / "envs" / "__init__.py").read_text()
    assert "G1RoughCfg" in envs_init
    assert "Elf3RoughCfg" in envs_init
    assert 'task_registry.register( "g1"' in envs_init or 'task_registry.register("g1"' in envs_init
    assert 'task_registry.register( "elf3"' in envs_init or 'task_registry.register("elf3"' in envs_init


def test_legged_robot_uses_explicit_lower_upper_indices_not_g1_prefix_slices():
    source = LEGGED_ROBOT.read_text()
    assert "policy_controlled_joints" in source
    assert "lower_dof_indices" in source
    assert "upper_dof_indices" in source
    assert "self.policy_actions" in source
    assert 'self.actions[:, :12]' not in source
    assert 'dof_props["driveMode"][12:]' not in source
    assert "left_hand_palm_link" not in source
    assert "right_hand_palm_link" not in source


def test_training_defaults_keep_command_sampling_and_upper_curriculum_enabled():
    config_source = _find_class_source(BASE_CFG, "LeggedRobotCfg")

    assert "use_random = True" in config_source
    assert "freeze_upper_body = False" in config_source
    assert "randomize_initial_root_velocity = True" in config_source


def test_legged_robot_can_disable_command_sampling_and_freeze_upper_body():
    source = LEGGED_ROBOT.read_text()

    assert "if not self.cfg.commands.use_random:" in source
    assert "if self.cfg.env.freeze_upper_body:" in source
    assert "self.random_upper_actions.zero_()" in source
    assert "self.current_upper_actions.zero_()" in source
    assert "self.delta_upper_actions.zero_()" in source


def test_frozen_upper_body_actions_are_cleared_each_control_step():
    _run_legged_robot_behavior_script(
        """
from isaacgym import gymapi
import torch
from types import SimpleNamespace
from legged_gym.envs.base.legged_robot import LeggedRobot

robot = LeggedRobot.__new__(LeggedRobot)
robot.cfg = SimpleNamespace(
    env=SimpleNamespace(freeze_upper_body=True),
    domain_rand=SimpleNamespace(upper_interval=1),
)
robot.random_upper_actions = torch.ones(2, 3)
robot.current_upper_actions = torch.full((2, 3), 2.0)
robot.delta_upper_actions = torch.full((2, 3), 3.0)
robot._update_upper_body_actions()
assert torch.count_nonzero(robot.random_upper_actions) == 0
assert torch.count_nonzero(robot.current_upper_actions) == 0
assert torch.count_nonzero(robot.delta_upper_actions) == 0
"""
    )


def test_root_state_reset_can_disable_initial_velocity_randomization():
    _run_legged_robot_behavior_script(
        """
from isaacgym import gymapi
import torch
from types import SimpleNamespace
from legged_gym.envs.base import legged_robot as legged_robot_module

class GymRecorder:
    def set_actor_root_state_tensor_indexed(self, *args):
        self.args = args

robot = legged_robot_module.LeggedRobot.__new__(legged_robot_module.LeggedRobot)
robot.cfg = SimpleNamespace(
    domain_rand=SimpleNamespace(randomize_initial_root_velocity=False)
)
robot.custom_origins = False
robot.root_states = torch.full((2, 13), 7.0)
robot.base_init_state = torch.zeros(13)
robot.env_origins = torch.zeros(2, 3)
robot.device = "cpu"
robot.gym = GymRecorder()
robot.sim = object()
legged_robot_module.gymtorch.unwrap_tensor = lambda tensor: tensor
robot._reset_root_states(torch.tensor([0, 1], dtype=torch.long))
assert torch.count_nonzero(robot.root_states[:, 7:13]) == 0
"""
    )


def test_elf3_play_exposes_one_shot_height_trajectory_cli():
    source = PLAY_SCRIPT.read_text()

    for parameter in [
        "--height_trajectory",
        "--height_start",
        "--height_min",
        "--height_initial_hold_s",
        "--height_down_s",
        "--height_low_hold_s",
        "--height_up_s",
        "--freeze_upper_body",
    ]:
        assert parameter in source
    assert "get_args(custom_parameters=PLAY_CUSTOM_PARAMETERS)" in source
    assert "training_height_bounds(" in source
    assert "validate_height_trajectory(" in source
    assert "height_at_time(" in source
    assert "elapsed_s=step * env.dt" in source
    assert "set_policy_commands(" in source
    assert source.index("set_policy_commands(") < source.index("actions = policy(")


def test_elf3_play_uses_deterministic_inference_configuration():
    source = PLAY_SCRIPT.read_text()

    assert "env_cfg.commands.use_random = False" in source
    assert "env_cfg.env.freeze_upper_body = args.freeze_upper_body" in source
    assert "env.action_curriculum_ratio = 0.0" in source
    for setting in [
        "randomize_joint_injection",
        "randomize_actuation_offset",
        "randomize_payload_mass",
        "randomize_com_displacement",
        "randomize_body_displacement",
        "randomize_link_mass",
        "randomize_friction",
        "randomize_restitution",
        "randomize_kp",
        "randomize_kd",
        "randomize_initial_joint_pos",
        "randomize_initial_root_velocity",
        "push_robots",
        "delay",
    ]:
        assert f"env_cfg.domain_rand.{setting} = False" in source
    assert "obs, _ = env.reset()" in source


def test_elf3_play_switches_between_crouch_and_walk_commands():
    source = PLAY_SCRIPT.read_text()

    assert 'play_command["mode"] == CROUCH' in source
    assert 'x_vel=play_command["x_vel"]' in source
    assert 'y_vel=play_command["y_vel"]' in source
    assert 'yaw_vel=play_command["yaw_vel"]' in source
    assert "play(args)" in source
    assert "play(args, x_vel=" not in source


def test_documented_elf3_play_commands_include_explicit_stage():
    for path in (ROOT / "README.md", ROOT / "docs" / "elf3_homie.md"):
        lines = path.read_text().splitlines()
        commands = []
        for index, line in enumerate(lines):
            if "play.py" not in line:
                continue
            command = []
            for command_line in lines[index : index + 20]:
                if command and (
                    not command_line.strip() or command_line.strip() == "```"
                ):
                    break
                command.append(command_line)
            block = "\n".join(command)
            if "--task elf3" in block:
                commands.append(block)

        assert commands, path
        for command in commands:
            assert "--command_stage" in command, path
            assert "--play_mode" in command, path


def test_readme_documents_both_elf3_play_modes():
    source = (ROOT / "README.md").read_text()

    assert "--play_mode crouch" in source
    assert "--play_mode walk" in source
    assert "--x_vel 0.2" in source


def test_elf3_policy_action_scatter_targets_only_leg_dofs():
    lower_indices = torch.tensor(list(range(2, 14)), dtype=torch.long)
    upper_indices = torch.tensor(UPPER_INDICES, dtype=torch.long)
    policy_actions = torch.arange(12, dtype=torch.float).unsqueeze(0)
    current_upper_actions = -torch.arange(len(UPPER_INDICES), dtype=torch.float).unsqueeze(0)

    full_actions = torch.zeros(1, 28)
    full_actions[:, lower_indices] = policy_actions
    full_actions[:, upper_indices] = current_upper_actions

    assert torch.equal(full_actions[:, 2:14], policy_actions)
    assert torch.equal(full_actions[:, upper_indices], current_upper_actions)
    assert full_actions[0, 0].item() == 0.0
    assert full_actions[0, 1].item() == -1.0


def test_elf3_mirror_transform_double_flip_restores_obs_and_actions():
    from rsl_rl.algorithms.him_ppo import MirrorTransform

    mirror = MirrorTransform(
        {
            "dof_mirror_indices": ELF3_DOF_MIRROR_INDICES,
            "dof_mirror_signs": ELF3_DOF_MIRROR_SIGNS,
            "action_mirror_indices": ELF3_ACTION_MIRROR_INDICES,
            "action_mirror_signs": ELF3_ACTION_MIRROR_SIGNS,
            "obs_mirror_signs": [1, -1, -1, 1, -1, 1, -1, 1, -1, 1],
            "critic_tail_mirror_signs": [1, -1, 1],
        },
        num_one_step_obs=78,
        num_one_step_critic_obs=81,
        actor_history_length=6,
        critic_history_length=1,
        device="cpu",
    )
    actor_obs = torch.arange(2 * 468, dtype=torch.float).view(2, 468)
    critic_obs = torch.arange(2 * 81, dtype=torch.float).view(2, 81)
    actions = torch.arange(2 * 12, dtype=torch.float).view(2, 12)

    assert torch.equal(mirror.flip_actor_obs(mirror.flip_actor_obs(actor_obs)), actor_obs)
    assert torch.equal(mirror.flip_critic_obs(mirror.flip_critic_obs(critic_obs)), critic_obs)
    assert torch.equal(mirror.flip_actions(mirror.flip_actions(actions)), actions)


def test_elf3_mirror_transform_maps_one_step_layout_with_expected_signs():
    from rsl_rl.algorithms.him_ppo import MirrorTransform

    mirror = MirrorTransform(
        {
            "dof_mirror_indices": ELF3_DOF_MIRROR_INDICES,
            "dof_mirror_signs": ELF3_DOF_MIRROR_SIGNS,
            "action_mirror_indices": ELF3_ACTION_MIRROR_INDICES,
            "action_mirror_signs": ELF3_ACTION_MIRROR_SIGNS,
            "obs_mirror_signs": [1, -1, -1, 1, -1, 1, -1, 1, -1, 1],
            "critic_tail_mirror_signs": [1, -1, 1],
        },
        num_one_step_obs=78,
        num_one_step_critic_obs=81,
        actor_history_length=1,
        critic_history_length=1,
        device="cpu",
    )
    one_step = torch.arange(78, dtype=torch.float).unsqueeze(0)
    flipped = mirror.flip_actor_obs(one_step)
    expected = torch.zeros_like(one_step)
    obs_signs = torch.tensor([1, -1, -1, 1, -1, 1, -1, 1, -1, 1], dtype=torch.float)
    dof_indices = torch.tensor(ELF3_DOF_MIRROR_INDICES)
    dof_signs = torch.tensor(ELF3_DOF_MIRROR_SIGNS, dtype=torch.float)
    action_indices = torch.tensor(ELF3_ACTION_MIRROR_INDICES)
    action_signs = torch.tensor(ELF3_ACTION_MIRROR_SIGNS, dtype=torch.float)

    expected[:, :10] = one_step[:, :10] * obs_signs
    expected[:, 10:38] = one_step[:, 10 + dof_indices] * dof_signs
    expected[:, 38:66] = one_step[:, 38 + dof_indices] * dof_signs
    expected[:, 66:78] = one_step[:, 66 + action_indices] * action_signs

    assert torch.equal(flipped, expected)

    actions = torch.arange(12, dtype=torch.float).unsqueeze(0)
    expected_actions = actions[:, action_indices] * action_signs
    assert torch.equal(mirror.flip_actions(actions), expected_actions)


def test_him_ppo_uses_config_driven_flip_facade_and_keeps_storage_gated():
    ppo_path = RSL_RL / "rsl_rl" / "algorithms" / "him_ppo.py"
    storage_path = RSL_RL / "rsl_rl" / "storage" / "him_rollout_storage.py"
    ppo_source = ppo_path.read_text()
    storage_source = storage_path.read_text()

    act_source = _find_class_source(ppo_path, "HIMPPO")
    assert "self.transition_sym = HIMRolloutStorage.Transition() if self.use_flip else None" in act_source
    assert "obs_sym = self.flip_actor_obs(obs)" in ppo_source
    assert "critic_obs_sym = self.flip_critic_obs(critic_obs)" in ppo_source
    assert "next_critic_obs_sym = self.flip_critic_obs(next_critic_obs)" in ppo_source
    assert "self.flip_actions(self.actor_critic.act_inference(obs_batch))" in ppo_source
    assert "def flip_g1_actor_obs" in ppo_source
    assert "def flip_g1_critic_obs" in ppo_source
    assert "def flip_g1_actions" in ppo_source
    assert "HIMRolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device, self.use_flip)" in ppo_source
    assert "def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, device='cpu', use_flip=True)" in storage_source
    assert "if not self.use_flip:" in storage_source
