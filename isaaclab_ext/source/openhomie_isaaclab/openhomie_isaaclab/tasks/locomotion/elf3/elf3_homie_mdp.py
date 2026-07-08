from __future__ import annotations

import torch


ELF3_JOINT_NAMES = [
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

POLICY_JOINT_NAMES = [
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
]

LOWER_DOF_INDICES = [ELF3_JOINT_NAMES.index(name) for name in POLICY_JOINT_NAMES]
UPPER_DOF_INDICES = [idx for idx in range(len(ELF3_JOINT_NAMES)) if idx not in LOWER_DOF_INDICES]

NUM_ROBOT_DOFS = 29
NUM_POLICY_ACTIONS = 12
NUM_ONE_STEP_ACTOR_OBS = 80
NUM_ACTOR_HISTORY = 6
NUM_ACTOR_OBS = 480
NUM_ONE_STEP_CRITIC_OBS = 83
NUM_CRITIC_HISTORY = 1
NUM_CRITIC_OBS = 83
USE_FLIP = False


def scatter_policy_actions(policy_actions: torch.Tensor, upper_actions: torch.Tensor | None = None) -> torch.Tensor:
    """Scatter 12-D leg policy actions into the 29-D Elf3 joint vector."""
    if policy_actions.shape[-1] != NUM_POLICY_ACTIONS:
        raise ValueError(f"Expected policy action dim {NUM_POLICY_ACTIONS}, got {policy_actions.shape[-1]}.")

    full_actions = policy_actions.new_zeros(*policy_actions.shape[:-1], NUM_ROBOT_DOFS)
    lower_idx = torch.as_tensor(LOWER_DOF_INDICES, dtype=torch.long, device=policy_actions.device)
    full_actions.index_copy_(-1, lower_idx, policy_actions)

    if upper_actions is not None:
        if upper_actions.shape[-1] != len(UPPER_DOF_INDICES):
            raise ValueError(f"Expected upper action dim {len(UPPER_DOF_INDICES)}, got {upper_actions.shape[-1]}.")
        upper_idx = torch.as_tensor(UPPER_DOF_INDICES, dtype=torch.long, device=policy_actions.device)
        full_actions.index_copy_(-1, upper_idx, upper_actions.to(policy_actions.device))

    return full_actions

