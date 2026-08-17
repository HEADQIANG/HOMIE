# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR
from contextlib import nullcontext
import os

import onnxruntime as ort

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import  get_args, export_policy_as_jit, task_registry, Logger
from legged_gym.utils.command_curriculum import (
    configure_inference_stage,
    resolve_inference_height_start,
)
from legged_gym.utils.height_trajectory import (
    height_at_time,
    set_policy_commands,
    training_height_bounds,
    validate_height_trajectory,
)
from legged_gym.utils.inference_mode import CROUCH, resolve_play_command
from legged_gym.utils.runtime_state_exporter import RuntimeStateExporter

import numpy as np
import torch


PLAY_CUSTOM_PARAMETERS = [
    {
        "name": "--play_mode",
        "type": str,
        "default": None,
        "help": "Inference mode: crouch or walk. Defaults to walk.",
    },
    {
        "name": "--x_vel",
        "type": float,
        "default": None,
        "help": "Forward velocity for walk mode. Staged policies default to 0.2 m/s.",
    },
    {
        "name": "--y_vel",
        "type": float,
        "default": None,
        "help": "Lateral velocity for walk mode. Defaults to 0.0 m/s.",
    },
    {
        "name": "--yaw_vel",
        "type": float,
        "default": None,
        "help": "Yaw velocity for walk mode. Defaults to 0.0 rad/s.",
    },
    {
        "name": "--height_trajectory",
        "action": "store_true",
        "default": False,
        "help": "Run one smooth crouch-and-stand height trajectory.",
    },
    {
        "name": "--height_start",
        "type": float,
        "default": None,
        "help": "Starting and final height in meters. Defaults to the selected stage walk_height or base_height_target.",
    },
    {
        "name": "--height_min",
        "type": float,
        "default": None,
        "help": "Minimum height in meters. Defaults to the trained lower bound.",
    },
    {"name": "--height_initial_hold_s", "type": float, "default": 1.0},
    {"name": "--height_down_s", "type": float, "default": 3.0},
    {"name": "--height_low_hold_s", "type": float, "default": 1.0},
    {"name": "--height_up_s", "type": float, "default": 3.0},
    {
        "name": "--freeze_upper_body",
        "action": "store_true",
        "default": False,
        "help": "Hold waist and arm joints at their configured default positions.",
    },
    {
        "name": "--runtime_export_dir",
        "type": str,
        "default": None,
        "help": "Export env 0 runtime physics, reset state, and contact trace.",
    },
]


def load_policy():
    body = torch.jit.load("", map_location="cuda:0")
    def policy(obs):
        action = body.forward(obs)
        return action
    return policy

def load_onnx_policy():
    model = ort.InferenceSession("")
    def run_inference(input_tensor):
        ort_inputs = {model.get_inputs()[0].name: input_tensor.cpu().numpy()}
        ort_outs = model.run(None, ort_inputs)
        return torch.tensor(ort_outs[0], device="cuda:0")
    return run_inference

def play(args):

    if args.runtime_export_dir is not None and args.task != "elf3":
        raise ValueError("runtime state export only supports --task elf3")

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    stage = configure_inference_stage(
        commands_cfg=env_cfg.commands,
        stage_name=args.command_stage,
        task_name=args.task,
    )
    play_command = resolve_play_command(
        play_mode=args.play_mode,
        height_trajectory=args.height_trajectory,
        x_vel=args.x_vel,
        y_vel=args.y_vel,
        yaw_vel=args.yaw_vel,
        stage=stage,
    )
    training_height_min, training_height_max = training_height_bounds(
        base_height_target=env_cfg.rewards.base_height_target,
        height_offsets=env_cfg.commands.ranges.height,
    )
    height_start = resolve_inference_height_start(
        stage=stage,
        requested_height=args.height_start,
        base_height_target=env_cfg.rewards.base_height_target,
    )
    height_min = training_height_min if args.height_min is None else args.height_min
    validate_height_trajectory(
        height_start=height_start,
        height_min=height_min,
        initial_hold_s=args.height_initial_hold_s,
        down_s=args.height_down_s,
        low_hold_s=args.height_low_hold_s,
        up_s=args.height_up_s,
        training_height_min=training_height_min,
        training_height_max=training_height_max,
    )
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 50)
    env_cfg.terrain.num_rows = 10
    env_cfg.terrain.num_cols = 8
    env_cfg.terrain.curriculum = True
    env_cfg.terrain.max_init_terrain_level = 9
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_payload_mass = False
    env_cfg.domain_rand.randomize_com_displacement = False
    env_cfg.domain_rand.randomize_body_displacement = False
    env_cfg.domain_rand.randomize_link_mass = False
    env_cfg.domain_rand.randomize_restitution = False
    env_cfg.domain_rand.randomize_kp = False
    env_cfg.domain_rand.randomize_kd = False
    env_cfg.domain_rand.randomize_initial_joint_pos = False
    env_cfg.domain_rand.randomize_initial_root_velocity = False
    env_cfg.domain_rand.randomize_joint_injection = False
    env_cfg.domain_rand.randomize_actuation_offset = False
    env_cfg.domain_rand.delay = False
    env_cfg.commands.heading_command = False
    env_cfg.commands.use_random = False
    env_cfg.terrain.mesh_type = 'plane'
    env_cfg.asset.self_collision = 0
    env_cfg.env.upper_teleop = False
    env_cfg.env.freeze_upper_body = args.freeze_upper_body
    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.commands[:, 0] = play_command["x_vel"]
    env.commands[:, 1] = play_command["y_vel"]
    env.commands[:, 2] = play_command["yaw_vel"]
    env.commands[:, 4] = height_start
    env.action_curriculum_ratio = 0.0
    # load policy
    train_cfg.runner.resume = True
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device) # Use this to load from trained pt file
    
    # policy = load_onnx_policy() # Use this to load from exported onnx file
    
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path, env_cfg)
        print('Exported policy as jit script to: ', path)
    print(policy)
    camera_position = np.array(env_cfg.viewer.pos, dtype=np.float64)
    camera_vel = np.array([1., 1., 0.])
    camera_direction = np.array(env_cfg.viewer.lookat) - np.array(env_cfg.viewer.pos)
    obs, _ = env.reset()
    export_context = (
        RuntimeStateExporter(env, args.runtime_export_dir, task=args.task)
        if args.runtime_export_dir is not None
        else nullcontext()
    )
    with export_context as runtime_exporter:
        if runtime_exporter is not None:
            runtime_exporter.capture_reset_snapshot()
        for step in range(10*int(env.max_episode_length)):
            command_height = height_start
            if play_command["mode"] == CROUCH:
                command_height = height_at_time(
                    elapsed_s=step * env.dt,
                    height_start=height_start,
                    height_min=height_min,
                    initial_hold_s=args.height_initial_hold_s,
                    down_s=args.height_down_s,
                    low_hold_s=args.height_low_hold_s,
                    up_s=args.height_up_s,
                )
            set_policy_commands(
                commands=env.commands,
                actor_obs=obs,
                actor_proprioceptive_obs_length=env.actor_proprioceptive_obs_length,
                one_step_obs=env.num_one_step_obs,
                command_scale=env.commands_scale,
                x_vel=play_command["x_vel"],
                y_vel=play_command["y_vel"],
                yaw_vel=play_command["yaw_vel"],
                height=command_height,
            )
            actions = policy(obs.detach())
            obs, _, _, _, _, _, _ = env.step(actions.detach())
            if runtime_exporter is not None:
                runtime_exporter.record_contact_step(step + 1)
            if MOVE_CAMERA:
                camera_position += camera_vel * env.dt
                env.set_camera(camera_position, camera_position + camera_direction)

if __name__ == '__main__':
    EXPORT_POLICY = True
    RECORD_FRAMES = False
    MOVE_CAMERA = False
    args = get_args(custom_parameters=PLAY_CUSTOM_PARAMETERS)
    play(args)
