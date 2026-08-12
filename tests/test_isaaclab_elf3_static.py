import ast
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
EXT_ROOT = ROOT / "isaaclab_ext" / "source" / "openhomie_isaaclab"
PKG_ROOT = EXT_ROOT / "openhomie_isaaclab"
ELF3_ROOT = PKG_ROOT / "tasks" / "locomotion" / "elf3"
ASSET_ROOT = PKG_ROOT / "assets" / "elf3"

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
LOWER_INDICES = list(range(3, 15))
UPPER_INDICES = [0, 1, 2, *range(15, 29)]


def _import_elf3_constants():
    sys.path.insert(0, str(EXT_ROOT))
    try:
        from openhomie_isaaclab.tasks.locomotion.elf3 import elf3_homie_mdp
    finally:
        sys.path.pop(0)
    return elf3_homie_mdp


def _load_class_attrs(path, class_name):
    tree = ast.parse(path.read_text())
    scope = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = _eval_config_expr(node.value, scope)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    scope[target.id] = value
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return _class_to_dict(node, scope)
    raise AssertionError(f"{class_name} not found in {path}")


def _class_to_dict(class_node, parent_scope=None):
    result = dict(parent_scope or {})
    for stmt in class_node.body:
        if isinstance(stmt, ast.Assign):
            value = _eval_config_expr(stmt.value, result)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            result[stmt.target.id] = _eval_config_expr(stmt.value, result)
        elif isinstance(stmt, ast.ClassDef):
            result[stmt.name] = _class_to_dict(stmt, result)
    return result


def _eval_config_expr(node, scope):
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError):
        pass

    if isinstance(node, ast.Name):
        return scope[node.id]
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.BinOp):
        left = _eval_config_expr(node.left, scope)
        right = _eval_config_expr(node.right, scope)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    if isinstance(node, ast.Call):
        if node.keywords:
            values = {
                keyword.arg: _eval_config_expr(keyword.value, scope)
                for keyword in node.keywords
                if keyword.arg is not None
            }
            values["call"] = getattr(node.func, "id", getattr(node.func, "attr", "unknown"))
            return values
        if isinstance(node.func, ast.Name) and node.func.id in {"list", "range"}:
            args = [_eval_config_expr(arg, scope) for arg in node.args]
            return list(range(*args)) if node.func.id == "range" else list(args[0])
        if isinstance(node.func, ast.Attribute) and node.func.attr == "replace":
            return {"call": "replace"}
        return {"call": getattr(node.func, "id", getattr(node.func, "attr", "unknown"))}
    if isinstance(node, ast.List):
        values = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                values.extend(_eval_config_expr(elt.value, scope))
            else:
                values.append(_eval_config_expr(elt, scope))
        return values
    if isinstance(node, ast.Tuple):
        return tuple(_eval_config_expr(elt, scope) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _eval_config_expr(key, scope): _eval_config_expr(value, scope)
            for key, value in zip(node.keys, node.values)
            if key is not None
        }
    raise AssertionError(f"Unsupported config expression: {ast.dump(node)}")


def test_isaaclab_extension_exposes_elf3_joint_and_obs_invariants():
    mdp = _import_elf3_constants()

    assert mdp.ELF3_JOINT_NAMES == ELF3_JOINTS
    assert mdp.POLICY_JOINT_NAMES == POLICY_JOINTS
    assert mdp.LOWER_DOF_INDICES == LOWER_INDICES
    assert mdp.UPPER_DOF_INDICES == UPPER_INDICES
    assert mdp.NUM_ROBOT_DOFS == 29
    assert mdp.NUM_POLICY_ACTIONS == 12
    assert mdp.NUM_ONE_STEP_ACTOR_OBS == 80
    assert mdp.NUM_ACTOR_HISTORY == 6
    assert mdp.NUM_ACTOR_OBS == 480
    assert mdp.NUM_ONE_STEP_CRITIC_OBS == 83
    assert mdp.NUM_CRITIC_OBS == 83
    assert mdp.USE_FLIP is False


def test_isaaclab_action_scatter_keeps_policy_on_leg_joints_only():
    mdp = _import_elf3_constants()
    policy_actions = torch.arange(12, dtype=torch.float32).reshape(1, 12)
    upper_actions = -torch.arange(17, dtype=torch.float32).reshape(1, 17)

    full_actions = mdp.scatter_policy_actions(policy_actions, upper_actions)

    assert full_actions.shape == (1, 29)
    assert torch.equal(full_actions[:, LOWER_INDICES], policy_actions)
    assert torch.equal(full_actions[:, UPPER_INDICES], upper_actions)


def test_isaaclab_extension_registers_openhomie_elf3_task():
    init_source = (ELF3_ROOT / "__init__.py").read_text()
    assert "OpenHomie-Elf3-Homie-Direct-v0" in init_source
    assert "Elf3HomieEnv" in init_source
    assert "Elf3HomieEnvCfg" in init_source
    assert "Elf3HomiePPORunnerCfg" in init_source


def test_isaaclab_env_maps_runtime_joint_order_back_to_homie_order():
    env_source = (ELF3_ROOT / "elf3_homie_env.py").read_text()

    assert "_homie_to_runtime_dof_indices" in env_source
    assert "_runtime_to_homie_dof_indices" in env_source
    assert "self._robot.data.joint_pos[:, self._homie_to_runtime_dof_indices]" in env_source
    assert "homie_target[:, self._runtime_to_homie_dof_indices]" in env_source
    assert "self._robot.joint_names != ELF3_JOINT_NAMES" not in env_source


def test_isaaclab_env_resamples_commands_on_reset_for_training():
    env_source = (ELF3_ROOT / "elf3_homie_env.py").read_text()

    assert "def _resample_commands" in env_source
    assert "lin_vel_x_range" in env_source
    assert "lin_vel_y_range" in env_source
    assert "ang_vel_yaw_range" in env_source
    assert "height_range" in env_source
    assert "self._commands[env_ids]" in env_source


def test_isaaclab_env_cfg_matches_first_training_dimensions():
    cfg = _load_class_attrs(ELF3_ROOT / "elf3_homie_env_cfg.py", "Elf3HomieEnvCfg")

    assert cfg["num_robot_dofs"] == 29
    assert cfg["num_policy_actions"] == 12
    assert cfg["num_one_step_actor_obs"] == 80
    assert cfg["num_actor_history"] == 6
    assert cfg["num_actor_obs"] == 480
    assert cfg["num_one_step_critic_obs"] == 83
    assert cfg["num_critic_history"] == 1
    assert cfg["num_critic_obs"] == 83
    assert cfg["decimation"] == 4
    assert cfg["clip_actions"] == 100.0
    assert cfg["clip_observations"] == 100.0
    assert cfg["action_scale"] == 0.25
    assert cfg["episode_length_s"] == 20.0
    assert cfg["action_space"] == 12
    assert cfg["observation_space"] == 480
    assert cfg["state_space"] == 83
    assert cfg["terminate_on_torso_contact"] is False
    assert cfg["base_height_target"] == 1.0
    assert cfg["height_range"] == (-0.75, 0.0)


def test_isaaclab_rsl_rl_cfg_is_standard_ppo_without_symmetry():
    ppo_cfg = _load_class_attrs(ELF3_ROOT / "agents" / "rsl_rl_ppo_cfg.py", "Elf3HomiePPORunnerCfg")

    assert ppo_cfg["num_steps_per_env"] == 50
    assert ppo_cfg["max_iterations"] == 50000
    assert ppo_cfg["experiment_name"] == "elf3_homie_isaaclab"
    assert ppo_cfg["policy"]["actor_hidden_dims"] == [512, 256, 256]
    assert ppo_cfg["policy"]["critic_hidden_dims"] == [512, 256, 256]
    assert ppo_cfg["policy"]["activation"] == "elu"
    assert ppo_cfg["algorithm"]["num_learning_epochs"] == 5
    assert ppo_cfg["algorithm"]["num_mini_batches"] == 4
    assert ppo_cfg["algorithm"]["learning_rate"] == 1e-3
    assert ppo_cfg["algorithm"]["gamma"] == 0.99
    assert ppo_cfg["algorithm"]["lam"] == 0.95
    assert ppo_cfg["algorithm"]["desired_kl"] == 0.01
    assert ppo_cfg["algorithm"]["entropy_coef"] == 0.01
    assert ppo_cfg["algorithm"]["max_grad_norm"] == 1.0
    assert "symmetry" not in ppo_cfg


def test_isaaclab_elf3_assets_are_copied_into_extension():
    assert (ASSET_ROOT / "elf3.urdf").exists()
    assert (ASSET_ROOT / "meshes" / "torso_link.STL").exists()


def test_isaaclab_training_shim_registers_extension_before_delegating_to_isaaclab_train():
    train_script = ROOT / "isaaclab_ext" / "scripts" / "train_elf3_rsl_rl.py"
    source = train_script.read_text()

    assert "openhomie_isaaclab.tasks.locomotion.elf3" in source
    assert "scripts/reinforcement_learning/rsl_rl/train.py" in source
    assert "runpy.run_path" in source
