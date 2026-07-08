from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor

from .elf3_homie_env_cfg import Elf3HomieEnvCfg
from .elf3_homie_mdp import (
    ELF3_JOINT_NAMES,
    LOWER_DOF_INDICES,
    NUM_ACTOR_OBS,
    NUM_ONE_STEP_ACTOR_OBS,
    NUM_ONE_STEP_CRITIC_OBS,
    NUM_POLICY_ACTIONS,
    NUM_ROBOT_DOFS,
    POLICY_JOINT_NAMES,
    UPPER_DOF_INDICES,
    scatter_policy_actions,
)


REWARD_NAMES = (
    "tracking_x_vel",
    "tracking_y_vel",
    "tracking_ang_vel",
    "tracking_base_height",
    "lin_vel_z",
    "ang_vel_xy",
    "orientation",
    "action_rate",
    "alive",
)


class Elf3HomieEnv(DirectRLEnv):
    cfg: Elf3HomieEnvCfg

    def __init__(self, cfg: Elf3HomieEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._full_actions = torch.zeros(self.num_envs, NUM_ROBOT_DOFS, device=self.device)
        self._upper_actions = torch.zeros(self.num_envs, len(UPPER_DOF_INDICES), device=self.device)
        self._commands = torch.zeros(self.num_envs, 5, device=self.device)
        self._obs_history = torch.zeros(self.num_envs, self.cfg.num_actor_history, NUM_ONE_STEP_ACTOR_OBS, device=self.device)
        self._joint_pos_target = self._robot.data.default_joint_pos.clone()
        self._episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device) for name in REWARD_NAMES
        }

        self._lower_dof_indices = torch.tensor(LOWER_DOF_INDICES, dtype=torch.long, device=self.device)
        self._upper_dof_indices = torch.tensor(UPPER_DOF_INDICES, dtype=torch.long, device=self.device)
        self._validate_robot_layout()
        self._homie_to_runtime_dof_indices = torch.tensor(
            [self._robot.joint_names.index(name) for name in ELF3_JOINT_NAMES], dtype=torch.long, device=self.device
        )
        runtime_to_homie = [ELF3_JOINT_NAMES.index(name) for name in self._robot.joint_names]
        self._runtime_to_homie_dof_indices = torch.tensor(runtime_to_homie, dtype=torch.long, device=self.device)
        self._torso_id, _ = self._contact_sensor.find_bodies("torso_link")

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _validate_robot_layout(self):
        if sorted(self._robot.joint_names) != sorted(ELF3_JOINT_NAMES):
            raise RuntimeError(f"Elf3 imported joint names mismatch: {self._robot.joint_names}")
        resolved_lower, resolved_names = self._robot.find_joints(POLICY_JOINT_NAMES, preserve_order=True)
        expected_runtime_lower = [self._robot.joint_names.index(name) for name in POLICY_JOINT_NAMES]
        if resolved_lower != expected_runtime_lower or resolved_names != POLICY_JOINT_NAMES:
            raise RuntimeError(f"Elf3 policy joint mapping mismatch: {resolved_names} -> {resolved_lower}")

    def _pre_physics_step(self, actions: torch.Tensor):
        clipped = torch.clamp(actions, -self.cfg.clip_actions, self.cfg.clip_actions)
        self._actions = clipped[:, :NUM_POLICY_ACTIONS].clone()
        self._full_actions = scatter_policy_actions(self._actions, self._upper_actions)
        homie_default_pos = self._robot.data.default_joint_pos[:, self._homie_to_runtime_dof_indices]
        homie_target = homie_default_pos + self.cfg.action_scale * self._full_actions
        self._joint_pos_target = homie_target[:, self._runtime_to_homie_dof_indices]

    def _apply_action(self):
        self._robot.set_joint_position_target(self._joint_pos_target)

    def _get_observations(self) -> dict:
        one_step = self._compute_actor_one_step_obs()
        self._obs_history = torch.roll(self._obs_history, shifts=-1, dims=1)
        self._obs_history[:, -1, :] = one_step
        policy_obs = self._obs_history.reshape(self.num_envs, NUM_ACTOR_OBS)
        critic_obs = torch.cat((one_step, self._robot.data.root_lin_vel_b * self.cfg.lin_vel_scale), dim=-1)
        return {
            "policy": torch.clamp(policy_obs, -self.cfg.clip_observations, self.cfg.clip_observations),
            "critic": torch.clamp(critic_obs, -self.cfg.clip_observations, self.cfg.clip_observations),
        }

    def _compute_actor_one_step_obs(self) -> torch.Tensor:
        command_obs = torch.cat(
            (
                self._commands[:, :2] * self.cfg.lin_vel_scale,
                self._commands[:, 2:3] * self.cfg.ang_vel_scale,
                self._commands[:, 4:5],
            ),
            dim=-1,
        )
        obs = torch.cat(
            (
                command_obs,
                self._robot.data.root_ang_vel_b * self.cfg.ang_vel_scale,
                self._robot.data.projected_gravity_b,
                (
                    self._robot.data.joint_pos[:, self._homie_to_runtime_dof_indices]
                    - self._robot.data.default_joint_pos[:, self._homie_to_runtime_dof_indices]
                )
                * self.cfg.dof_pos_scale,
                self._robot.data.joint_vel[:, self._homie_to_runtime_dof_indices] * self.cfg.dof_vel_scale,
                self._actions,
            ),
            dim=-1,
        )
        if obs.shape[-1] != NUM_ONE_STEP_ACTOR_OBS:
            raise RuntimeError(f"Elf3 actor obs dim mismatch: expected {NUM_ONE_STEP_ACTOR_OBS}, got {obs.shape[-1]}.")
        return obs

    def _get_rewards(self) -> torch.Tensor:
        lin_vel_x_error = torch.square(self._commands[:, 0] - self._robot.data.root_lin_vel_b[:, 0])
        lin_vel_y_error = torch.square(self._commands[:, 1] - self._robot.data.root_lin_vel_b[:, 1])
        yaw_error = torch.square(self._commands[:, 2] - self._robot.data.root_ang_vel_b[:, 2])
        height_error = torch.square(self._commands[:, 4] - self._robot.data.root_pos_w[:, 2])
        tracking_x = torch.exp(-lin_vel_x_error / self.cfg.tracking_sigma)
        tracking_y = torch.exp(-lin_vel_y_error / self.cfg.tracking_sigma)
        tracking_yaw = torch.exp(-yaw_error / self.cfg.tracking_sigma)
        tracking_height = torch.exp(-height_error / self.cfg.tracking_sigma)

        lin_vel_z = torch.square(self._robot.data.root_lin_vel_b[:, 2])
        ang_vel_xy = torch.sum(torch.square(self._robot.data.root_ang_vel_b[:, :2]), dim=1)
        orientation = torch.sum(torch.square(self._robot.data.projected_gravity_b[:, :2]), dim=1)
        action_rate = torch.sum(torch.square(self._actions - self._previous_actions), dim=1)

        rewards = {
            "tracking_x_vel": tracking_x * self.cfg.tracking_x_vel_reward_scale * self.step_dt,
            "tracking_y_vel": tracking_y * self.cfg.tracking_y_vel_reward_scale * self.step_dt,
            "tracking_ang_vel": tracking_yaw * self.cfg.tracking_ang_vel_reward_scale * self.step_dt,
            "tracking_base_height": tracking_height * self.cfg.tracking_base_height_reward_scale * self.step_dt,
            "lin_vel_z": lin_vel_z * self.cfg.lin_vel_z_reward_scale * self.step_dt,
            "ang_vel_xy": ang_vel_xy * self.cfg.ang_vel_xy_reward_scale * self.step_dt,
            "orientation": orientation * self.cfg.orientation_reward_scale * self.step_dt,
            "action_rate": action_rate * self.cfg.action_rate_reward_scale * self.step_dt,
            "alive": torch.ones(self.num_envs, device=self.device) * self.cfg.alive_reward_scale * self.step_dt,
        }
        for key, value in rewards.items():
            self._episode_sums[key] += value
        self._previous_actions = self._actions.clone()
        return torch.sum(torch.stack(list(rewards.values())), dim=0)

    def _resample_commands(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        num_resets = len(env_ids)
        selector = torch.rand(num_resets, 1, device=self.device)
        is_height = (selector < 1.0 / 3.0).squeeze(1)
        is_vel = (selector > 1.0 / 2.0).squeeze(1)

        self._commands[env_ids] = 0.0
        self._commands[env_ids, 0] = self._rand_uniform(self.cfg.lin_vel_x_range, num_resets) * is_vel
        self._commands[env_ids, 1] = self._rand_uniform(self.cfg.lin_vel_y_range, num_resets) * is_vel
        self._commands[env_ids, 2] = self._rand_uniform(self.cfg.ang_vel_yaw_range, num_resets) * is_vel
        self._commands[env_ids, 4] = self.cfg.base_height_target
        self._commands[env_ids, 4] += self._rand_uniform(self.cfg.height_range, num_resets) * is_height

    def _rand_uniform(self, value_range: tuple[float, float], count: int) -> torch.Tensor:
        low, high = value_range
        return torch.empty(count, device=self.device).uniform_(low, high)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        contact_forces = self._contact_sensor.data.net_forces_w_history
        torso_contact = torch.any(
            torch.max(torch.norm(contact_forces[:, :, self._torso_id], dim=-1), dim=1)[0] > self.cfg.torso_contact_threshold,
            dim=1,
        )
        gravity_fall = torch.norm(self._robot.data.projected_gravity_b[:, :2], dim=1) > self.cfg.gravity_xy_termination
        died = gravity_fall
        if self.cfg.terminate_on_torso_contact:
            died = died | torso_contact
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._full_actions[env_ids] = 0.0
        self._upper_actions[env_ids] = 0.0
        self._resample_commands(env_ids)
        self._obs_history[env_ids] = 0.0
        self._joint_pos_target[env_ids] = self._robot.data.default_joint_pos[env_ids]

        extras = {}
        for key, value in self._episode_sums.items():
            extras["Episode_Reward/" + key] = torch.mean(value[env_ids]) / self.max_episode_length_s
            value[env_ids] = 0.0
        extras["Episode_Termination/torso_or_gravity"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self.extras["log"] = extras

    @property
    def num_lower_dof(self) -> int:
        return NUM_POLICY_ACTIONS
