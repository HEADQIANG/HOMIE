from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from openhomie_isaaclab.assets.elf3 import ELF3_URDF_PATH

from .elf3_homie_mdp import (
    NUM_ACTOR_HISTORY,
    NUM_ACTOR_OBS,
    NUM_CRITIC_HISTORY,
    NUM_CRITIC_OBS,
    NUM_ONE_STEP_ACTOR_OBS,
    NUM_ONE_STEP_CRITIC_OBS,
    NUM_POLICY_ACTIONS,
    NUM_ROBOT_DOFS,
)


DEFAULT_JOINT_POS = {
    "waist_y_joint": 0.0,
    "waist_x_joint": 0.0,
    "waist_z_joint": 0.0,
    "l_hip_y_joint": -0.4,
    "l_hip_x_joint": 0.0,
    "l_hip_z_joint": 0.0,
    "l_knee_y_joint": 0.8,
    "l_ankle_y_joint": -0.4,
    "l_ankle_x_joint": 0.0,
    "r_hip_y_joint": -0.4,
    "r_hip_x_joint": 0.0,
    "r_hip_z_joint": 0.0,
    "r_knee_y_joint": 0.8,
    "r_ankle_y_joint": -0.4,
    "r_ankle_x_joint": 0.0,
    "l_shoulder_y_joint": 0.5,
    "l_shoulder_x_joint": 0.3,
    "l_shoulder_z_joint": -0.1,
    "l_elbow_y_joint": -0.2,
    "l_wrist_x_joint": 0.0,
    "l_wrist_y_joint": 0.0,
    "l_wrist_z_joint": 0.0,
    "r_shoulder_y_joint": 0.5,
    "r_shoulder_x_joint": -0.3,
    "r_shoulder_z_joint": 0.1,
    "r_elbow_y_joint": -0.2,
    "r_wrist_x_joint": 0.0,
    "r_wrist_y_joint": 0.0,
    "r_wrist_z_joint": 0.0,
}


STIFFNESS = {
    ".*waist_y_joint": 500.0,
    ".*waist_x_joint": 500.0,
    ".*waist_z_joint": 300.0,
    ".*hip_y_joint": 300.0,
    ".*hip_x_joint": 100.0,
    ".*hip_z_joint": 100.0,
    ".*knee_y_joint": 300.0,
    ".*ankle_y_joint": 50.0,
    ".*ankle_x_joint": 50.0,
    ".*shoulder_y_joint": 100.0,
    ".*shoulder_x_joint": 80.0,
    ".*shoulder_z_joint": 80.0,
    ".*elbow_y_joint": 100.0,
    ".*wrist_x_joint": 20.0,
    ".*wrist_y_joint": 20.0,
    ".*wrist_z_joint": 20.0,
}


DAMPING = {
    ".*waist_y_joint": 3.0,
    ".*waist_x_joint": 3.0,
    ".*waist_z_joint": 3.0,
    ".*hip_y_joint": 2.5,
    ".*hip_x_joint": 2.0,
    ".*hip_z_joint": 2.0,
    ".*knee_y_joint": 2.5,
    ".*ankle_y_joint": 2.0,
    ".*ankle_x_joint": 2.0,
    ".*shoulder_y_joint": 2.5,
    ".*shoulder_x_joint": 2.0,
    ".*shoulder_z_joint": 2.0,
    ".*elbow_y_joint": 2.5,
    ".*wrist_x_joint": 1.0,
    ".*wrist_y_joint": 1.0,
    ".*wrist_z_joint": 1.0,
}


@configclass
class Elf3HomieEnvCfg(DirectRLEnvCfg):
    episode_length_s = 20.0
    decimation = 4
    action_scale = 0.25
    action_space = 12
    observation_space = 480
    state_space = 83

    num_robot_dofs = 29
    num_policy_actions = 12
    num_one_step_actor_obs = 80
    num_actor_history = 6
    num_actor_obs = 480
    num_one_step_critic_obs = 83
    num_critic_history = 1
    num_critic_obs = 83
    clip_actions = 100.0
    clip_observations = 100.0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=3.0, replicate_physics=True)

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(ELF3_URDF_PATH),
            fix_base=False,
            merge_fixed_joints=False,
            self_collision=True,
            collision_from_visuals=False,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                target_type="position",
                drive_type="force",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=STIFFNESS, damping=DAMPING),
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.75),
            joint_pos=DEFAULT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.975,
        actuators={
            "all_joints": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=STIFFNESS,
                damping=DAMPING,
                effort_limit_sim={".*": 300.0},
                velocity_limit_sim={".*": 100.0},
            ),
        },
    )
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=True,
    )

    lin_vel_scale = 2.0
    ang_vel_scale = 0.5
    dof_pos_scale = 1.0
    dof_vel_scale = 0.05
    base_height_target = 1.0
    tracking_sigma = 0.25
    torso_contact_threshold = 10.0
    terminate_on_torso_contact = False
    gravity_xy_termination = 0.8
    lin_vel_x_range = (-0.8, 1.2)
    lin_vel_y_range = (-0.5, 0.5)
    ang_vel_yaw_range = (-0.8, 0.8)
    height_range = (-0.75, 0.0)

    tracking_x_vel_reward_scale = 1.5
    tracking_y_vel_reward_scale = 1.0
    tracking_ang_vel_reward_scale = 2.0
    tracking_base_height_reward_scale = 2.0
    lin_vel_z_reward_scale = -0.5
    ang_vel_xy_reward_scale = -0.025
    orientation_reward_scale = -1.5
    action_rate_reward_scale = -0.01
    alive_reward_scale = 0.05
