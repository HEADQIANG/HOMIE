from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class Elf3RoughCfg(LeggedRobotCfg):
    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.75]
        default_joint_angles = {
            "waist_y_joint": 0.0,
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

    class control(LeggedRobotCfg.control):
        control_type = "M"
        stiffness = {
            "waist_y": 500,
            "waist_z": 300,
            "hip_y": 300,
            "hip_x": 100,
            "hip_z": 100,
            "knee_y": 300,
            "ankle_y": 50,
            "ankle_x": 50,
            "shoulder_y": 100,
            "shoulder_x": 80,
            "shoulder_z": 80,
            "elbow_y": 100,
            "wrist_x": 20,
            "wrist_y": 20,
            "wrist_z": 20,
        }
        damping = {
            "waist_y": 3,
            "waist_z": 3,
            "hip_y": 2.5,
            "hip_x": 2,
            "hip_z": 2,
            "knee_y": 2.5,
            "ankle_y": 2,
            "ankle_x": 2,
            "shoulder_y": 2.5,
            "shoulder_x": 2,
            "shoulder_z": 2,
            "elbow_y": 2.5,
            "wrist_x": 1,
            "wrist_y": 1,
            "wrist_z": 1,
        }
        action_scale = 0.25
        decimation = 4
        hip_reduction = 1.0

    class commands(LeggedRobotCfg.commands):
        curriculum = False
        max_curriculum = 1.4
        num_commands = 5
        resampling_time = 4.0
        heading_command = False
        heading_to_ang_vel = False

        class crouch_walk_curriculum:
            enabled = True
            command_stage = "H0"
            crouch_min_height = 0.30
            crouch_focus_max_height = 0.45
            mode_probabilities = [0.60, 0.15, 0.15, 0.10]
            stage_presets = {
                "H0": {
                    "walk_height": 0.74,
                    "lin_vel_x": [-0.20, 0.30],
                    "lin_vel_y": [-0.10, 0.10],
                    "ang_vel_yaw": [-0.20, 0.20],
                },
                "H1": {
                    "walk_height": 0.82,
                    "lin_vel_x": [-0.20, 0.30],
                    "lin_vel_y": [-0.10, 0.10],
                    "ang_vel_yaw": [-0.20, 0.20],
                },
                "H2": {
                    "walk_height": 0.90,
                    "lin_vel_x": [-0.20, 0.30],
                    "lin_vel_y": [-0.10, 0.10],
                    "ang_vel_yaw": [-0.20, 0.20],
                },
                "H3": {
                    "walk_height": 0.96,
                    "lin_vel_x": [-0.20, 0.30],
                    "lin_vel_y": [-0.10, 0.10],
                    "ang_vel_yaw": [-0.20, 0.20],
                },
                "H4": {
                    "walk_height": 1.00,
                    "lin_vel_x": [-0.20, 0.30],
                    "lin_vel_y": [-0.10, 0.10],
                    "ang_vel_yaw": [-0.20, 0.20],
                },
                "V1": {
                    "walk_height": 1.00,
                    "lin_vel_x": [-0.40, 0.60],
                    "lin_vel_y": [-0.20, 0.20],
                    "ang_vel_yaw": [-0.40, 0.40],
                },
                "V2": {
                    "walk_height": 1.00,
                    "lin_vel_x": [-0.60, 0.90],
                    "lin_vel_y": [-0.35, 0.35],
                    "ang_vel_yaw": [-0.60, 0.60],
                },
                "V3": {
                    "walk_height": 1.00,
                    "lin_vel_x": [-0.80, 1.20],
                    "lin_vel_y": [-0.50, 0.50],
                    "ang_vel_yaw": [-0.80, 0.80],
                },
            }

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-0.8, 1.2]
            lin_vel_y = [-0.5, 0.5]
            ang_vel_yaw = [-0.8, 0.8]
            heading = [-3.14, 3.14]
            height = [-0.70, 0.0]

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/elf3_description/urdf/elf3.urdf"
        name = "elf3"
        collapse_fixed_joints = False
        foot_name = "ankle_x_link"
        left_foot_name = "l_ankle_x_link"
        right_foot_name = "r_ankle_x_link"
        penalize_contacts_on = ["hip", "knee"]
        terminate_after_contacts_on = ["torso"]
        curriculum_joints = []
        policy_controlled_joints = [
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
        left_leg_joints = [
            "l_hip_y_joint",
            "l_hip_x_joint",
            "l_hip_z_joint",
            "l_knee_y_joint",
            "l_ankle_y_joint",
            "l_ankle_x_joint",
        ]
        right_leg_joints = [
            "r_hip_y_joint",
            "r_hip_x_joint",
            "r_hip_z_joint",
            "r_knee_y_joint",
            "r_ankle_y_joint",
            "r_ankle_x_joint",
        ]
        left_hip_joints = ["l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint"]
        right_hip_joints = ["r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint"]
        hip_pitch_joints = ["l_hip_y_joint", "r_hip_y_joint"]
        knee_joints = ["l_knee_y_joint", "r_knee_y_joint"]
        ankle_joints = [
            "l_ankle_y_joint",
            "l_ankle_x_joint",
            "r_ankle_y_joint",
            "r_ankle_x_joint",
        ]
        upper_body_link = "torso_link"
        imu_link = "imu_link"
        left_hand_link = "l_wrist_z_link"
        right_hand_link = "r_wrist_z_link"
        knee_names = [
            "l_knee_y_link",
            "l_hip_y_link",
            "r_knee_y_link",
            "r_hip_y_link",
        ]
        self_collisions = 1
        flip_visual_attachments = False
        ankle_sole_distance = 0.02
        use_virtual_sole_points = True
        sole_length = 0.24
        sole_width = 0.08
        sole_center_offset = [0.03, 0.0, -0.041]

    class domain_rand(LeggedRobotCfg.domain_rand):
        use_random = True
        randomize_joint_injection = use_random
        joint_injection_range = [-0.05, 0.05]
        randomize_actuation_offset = use_random
        actuation_offset_range = [-0.05, 0.05]
        randomize_payload_mass = use_random
        payload_mass_range = [-5, 10]
        hand_payload_mass_range = [-0.1, 0.3]
        randomize_com_displacement = False
        com_displacement_range = [-0.1, 0.1]
        randomize_body_displacement = use_random
        body_displacement_range = [-0.1, 0.1]
        randomize_link_mass = use_random
        link_mass_range = [0.8, 1.2]
        randomize_friction = use_random
        friction_range = [0.1, 3.0]
        randomize_restitution = use_random
        restitution_range = [0.0, 1.0]
        randomize_kp = use_random
        kp_range = [0.9, 1.1]
        randomize_kd = use_random
        kd_range = [0.9, 1.1]
        randomize_initial_joint_pos = use_random
        initial_joint_pos_scale = [0.8, 1.2]
        initial_joint_pos_offset = [-0.1, 0.1]
        push_robots = use_random
        push_interval_s = 4
        upper_interval_s = 1
        max_push_vel_xy = 0.5
        init_upper_ratio = 0.0
        delay = use_random

    class rewards(LeggedRobotCfg.rewards):
        class scales:
            tracking_x_vel = 1.5
            tracking_y_vel = 1.0
            tracking_ang_vel = 2.0
            lin_vel_z = -0.5
            ang_vel_xy = -0.025
            orientation = -1.5
            action_rate = -0.01
            tracking_base_height = 2.0
            deviation_hip_joint = -0.2
            deviation_ankle_joint = -0.5
            deviation_knee_joint = -0.75
            dof_acc = -2.5e-7
            dof_pos_limits = -2.0
            feet_air_time = 0.05
            feet_clearance = -0.25
            feet_distance_lateral = 0.5
            knee_distance_lateral = 1.0
            feet_ground_parallel = -0.05
            feet_parallel = -0.075
            smoothness = -0.05
            joint_power = -2e-5
            feet_stumble = -1.5
            torques = -2.5e-6
            dof_vel = -1e-4
            dof_vel_limits = -2e-3
            torque_limits = -0.1
            no_fly = 0.75
            joint_tracking_error = -0.1
            feet_slip = -0.25
            feet_contact_forces = -0.00025
            contact_momentum = 2.5e-4
            action_vanish = -1.0
            stand_still = -0.15

        only_positive_rewards = False
        tracking_sigma = 0.25
        soft_dof_pos_limit = 0.975
        soft_dof_vel_limit = 0.80
        soft_torque_limit = 0.95
        base_height_target = 1.0
        max_contact_force = 400.0
        least_feet_distance = 0.2
        least_feet_distance_lateral = 0.2
        most_feet_distance_lateral = 0.35
        most_knee_distance_lateral = 0.35
        least_knee_distance_lateral = 0.2
        clearance_height_target = 0.14

    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_actions = 12
        num_dofs = 28
        num_one_step_observations = 2 * num_dofs + 10 + num_actions
        num_one_step_privileged_obs = num_one_step_observations + 3
        num_actor_history = 6
        num_critic_history = 1
        num_observations = num_actor_history * num_one_step_observations
        num_privileged_obs = num_critic_history * num_one_step_privileged_obs
        action_curriculum = True
        env_spacing = 3.0
        send_timeouts = True
        episode_length_s = 20

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "plane"

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            dof_pos = 0.02
            dof_vel = 2.0
            lin_vel = 0.1
            ang_vel = 0.5
            gravity = 0.05
            height_measurement = 0.1


class Elf3RoughCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        use_flip = True
        learning_rate = 1e-4
        schedule = "fixed"
        entropy_coef = 0.001
        symmetry_scale = 1.0
        mirror = {
            "dof_mirror_indices": [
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
            ],
            "dof_mirror_signs": [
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
            ],
            "action_mirror_indices": [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5],
            "action_mirror_signs": [1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1],
            "obs_mirror_signs": [1, -1, -1, 1, -1, 1, -1, 1, -1, 1],
            "critic_tail_mirror_signs": [1, -1, 1],
        }

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "HIMActorCritic"
        algorithm_class_name = "HIMPPO"
        save_interval = 200
        num_steps_per_env = 50
        max_iterations = 100000
        run_name = ""
        experiment_name = "elf3_homie"
        wandb_project = ""
        logger = "tensorboard"
        wandb_user = ""
