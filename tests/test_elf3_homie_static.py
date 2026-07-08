import ast
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
LEGGED_GYM = ROOT / "HomieRL" / "legged_gym"
RSL_RL = ROOT / "HomieRL" / "rsl_rl"
ELF3_URDF = LEGGED_GYM / "resources" / "robots" / "elf3_description" / "urdf" / "elf3.urdf"
ELF3_CFG = LEGGED_GYM / "legged_gym" / "envs" / "elf3" / "elf3_29dof_config.py"

ELF3_JOINTS = [
    "waist_y_joint",
    "waist_x_joint",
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

POLICY_JOINTS = ELF3_JOINTS[3:15]
UPPER_INDICES = [0, 1, 2, *range(15, 29)]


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


def test_elf3_asset_is_copied_with_expected_urdf_invariants():
    assert ELF3_URDF.exists()

    root = ET.parse(ELF3_URDF).getroot()
    assert _active_joint_names(ELF3_URDF) == ELF3_JOINTS

    link_names = {link.get("name") for link in root.findall("link")}
    for link in [
        "torso_link",
        "imu_link",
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
    assert env["num_dofs"] == 29
    assert env["num_actions"] == 12
    assert env["num_one_step_observations"] == 80
    assert env["num_observations"] == 480
    assert env["num_one_step_privileged_obs"] == 83
    assert env["num_privileged_obs"] == 83

    asset = cfg["asset"]
    assert asset["policy_controlled_joints"] == POLICY_JOINTS
    active_joints = _active_joint_names(ELF3_URDF)
    lower_indices = [active_joints.index(name) for name in asset["policy_controlled_joints"]]
    upper_indices = [idx for idx in range(len(active_joints)) if idx not in lower_indices]

    assert lower_indices == list(range(3, 15))
    assert upper_indices == UPPER_INDICES
    assert asset["upper_body_link"] == "torso_link"
    assert asset["imu_link"] == "imu_link"
    assert asset["left_hand_link"] == "l_wrist_z_link"
    assert asset["right_hand_link"] == "r_wrist_z_link"
    assert cfg["rewards"]["scales"]["feet_ground_parallel"] == 0.0
    assert cfg["rewards"]["scales"]["feet_parallel"] == 0.0

    ppo = _load_class_attrs(ELF3_CFG, "Elf3RoughCfgPPO")
    assert ppo["algorithm"]["use_flip"] is False
    assert ppo["algorithm"]["symmetry_scale"] == 0.0


def test_elf3_task_is_registered_without_replacing_g1():
    envs_init = (LEGGED_GYM / "legged_gym" / "envs" / "__init__.py").read_text()
    assert "G1RoughCfg" in envs_init
    assert "Elf3RoughCfg" in envs_init
    assert 'task_registry.register( "g1"' in envs_init or 'task_registry.register("g1"' in envs_init
    assert 'task_registry.register( "elf3"' in envs_init or 'task_registry.register("elf3"' in envs_init


def test_legged_robot_uses_explicit_lower_upper_indices_not_g1_prefix_slices():
    source = (LEGGED_GYM / "legged_gym" / "envs" / "base" / "legged_robot.py").read_text()
    assert "policy_controlled_joints" in source
    assert "lower_dof_indices" in source
    assert "upper_dof_indices" in source
    assert "self.policy_actions" in source
    assert 'self.actions[:, :12]' not in source
    assert 'dof_props["driveMode"][12:]' not in source
    assert "left_hand_palm_link" not in source
    assert "right_hand_palm_link" not in source


def test_elf3_policy_action_scatter_targets_only_leg_dofs():
    lower_indices = torch.tensor(list(range(3, 15)), dtype=torch.long)
    upper_indices = torch.tensor(UPPER_INDICES, dtype=torch.long)
    policy_actions = torch.arange(12, dtype=torch.float).unsqueeze(0)
    current_upper_actions = -torch.arange(len(UPPER_INDICES), dtype=torch.float).unsqueeze(0)

    full_actions = torch.zeros(1, 29)
    full_actions[:, lower_indices] = policy_actions
    full_actions[:, upper_indices] = current_upper_actions

    assert torch.equal(full_actions[:, 3:15], policy_actions)
    assert torch.equal(full_actions[:, upper_indices], current_upper_actions)
    assert full_actions[0, 0].item() == 0.0
    assert full_actions[0, 1].item() == -1.0
    assert full_actions[0, 2].item() == -2.0


def test_him_ppo_use_flip_false_does_not_call_g1_flip_paths():
    ppo_path = RSL_RL / "rsl_rl" / "algorithms" / "him_ppo.py"
    storage_path = RSL_RL / "rsl_rl" / "storage" / "him_rollout_storage.py"
    ppo_source = ppo_path.read_text()
    storage_source = storage_path.read_text()

    act_source = _find_class_source(ppo_path, "HIMPPO")
    assert "self.transition_sym = HIMRolloutStorage.Transition() if self.use_flip else None" in act_source
    assert "if self.use_flip:\n            obs_sym = self.flip_g1_actor_obs(obs)" in ppo_source
    assert "if self.use_flip:\n            next_critic_obs_sym = self.flip_g1_critic_obs(next_critic_obs)" in ppo_source
    assert "HIMRolloutStorage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device, self.use_flip)" in ppo_source
    assert "def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, device='cpu', use_flip=True)" in storage_source
    assert "if not self.use_flip:" in storage_source
