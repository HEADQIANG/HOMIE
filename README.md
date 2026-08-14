<br>
<p align="center">
<h1 align="center"><strong>HOMIE: Humanoid Loco-Manipulation with Isomorphic Exoskeleton Cockpit (RL)</strong></h1>
  <p align="center">
    <a href='https://www.qingweiben.com' target='_blank'>Qingwei Ben*</a>, <a href='https://trap-1.github.io/' target='_blank'>Feiyu Jia*</a>, <a href='https://scholar.google.com/citations?user=kYrUfMoAAAAJ&hl=zh-CN' target='_blank'>Jia Zeng</a>, <a href='https://jtdong.com/' target='_blank'>Junting Dong</a>, <a href='https://dahua.site/' target='_blank'>Dahua Lin</a>, <a href='https://oceanpang.github.io/' target='_blank'>Jiangmiao Pang</a>
    <br>
    * Equal Controlbution
    <br>
    Shanghai Artificial Intelligence Laboratory & The Chinese University of Hong Kong
    <br>
  </p>
</p>

<div id="top" align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2502.13013-orange)](https://arxiv.org/abs/2502.13013)
[![](https://img.shields.io/badge/Project-%F0%9F%9A%80-pink)](https://homietele.github.io/)
[![](https://img.shields.io/badge/Youtube-🎬-red)](https://www.youtube.com/watch?v=FxkGmjyMc5g&feature=youtu.be)
<!-- [![](https://img.shields.io/badge/bilibili-📹-blue)]() -->


## 🤖 [Demo](https://www.youtube.com/watch?v=FxkGmjyMc5g&feature=youtu.be)

[![demo](teaser.png "demo")]()

</div>


## 🔥 News

- \[2025-02\] We release the [paper](https://arxiv.org/abs/2502.13013) and demos of HOMIE.
- \[2025-02\] We open all of the resources of HOMIE

## 📋 Contents

- [🏠 About](#-about)
- [🔥 News](#-news)
- [📚 Usage](#-usage)
- [📝 TODO List](#-todo)
- [🔗 Citation](#-citation)
- [📄 License](#-license)
- [👏 Acknowledgements](#-acknowledgements)

## 🏠 About
<img src="./overview.png" alt="framework" width="100%" style="position: relative;">
<a name="-about"></a>
This repository is an official implementation of "HOMIE: Humanoid Loco-Manipulation with Isomorphic Exoskeleton Cockpit", which is a novel humanoid teleoperation cockpit composed of a humanoid loco-manipulation policy and an exoskeleton-based hardware system. 

HOMIE enables a single operator to precisely and efficiently control a humanoid robot's full-body movements for diverse loco-manipulation tasks. Integrated into simulation environments, our cockpit also enables seamless teleoperation in virtual settings. Specifically, we introduce three core techniques to our RL-based training framework: upper-body pose curriculum, height tracking reward, and symmetry utilization. These components collectively enhance the robot's physical agility, enabling robust walking, rapid squatting to any required heights, and stable balance maintenance during dynamic upper-body movements, thereby significantly expanding the robot's operational workspace beyond existing solutions. Unlike previous whole-body control methods that depend on motion priors derived from motion capture (MoCap) data, our framework eliminates this dependency, resulting in a more efficient pipeline. 

Our hardware system features isomorphic exoskeleton arms, a pair of motion-sensing gloves, and a pedal. The pedal design for locomotion command acquisition liberates the operator's upper body, enabling simultaneous acquisition of upper-body poses. Since the exoskeleton arms are isomorphic to the controlled robot and each glove has 15 degrees of freedom (DoF), which is more than most existing dexterous hands, we can directly set upper-body joint positions from the exoskeleton readings, dispensing with IK and achieving faster and more accurate teleoperation. Moreover, our gloves can be detached from the arms, allowing them to be reused in systems isomorphic to different robots. The total cost of the hardware system is only \$0.5k, which is significantly lower than that of MoCap devices.

This repository contains three key components of HOMIE:

* **HomieRL**: A novel reinforcement learning (RL)-based training framework that enables different kinds of humanoid robots to walk and squat robustly under any continuously changing upper-body poses.
* **HomieHardware**: It contains all necessary files to reimplement our hardware system, including design files, PCB principle files, and keil code for PCBs. (You are required to fill in a form to get such resources. NOTE: Please make sure that you use your actual name and actual institution when filling the form. People without a valid name or institution will not be considered as appropriate to have access to the resources in order to protect our knowledge priviledge. Individuals without any institutions may contact the authors directly.)
* **HomieDeploy**: It contains all deployment code for both PC that connected to our hardware system and the Unitree G1 with Dex3 hands.

We separate these parts into three different sub-directories, you can view them as three independent repositories. Each sub-directory has its own README, which describes their usage ways and functions. HOMIE is fully open-sourced, however, ***it is strictly forbidden to use HOMIE for any commercial purposes***.

## 📚 Usage
<a name="-usage"></a>

### Prerequisites

We recommend to use our code under the following environment:

- Ubuntu 20.04/22.04 Operating System
- IsaacGym Preview 4.0
  - NVIDIA GPU (RTX 2070 or higher)
  - NVIDIA GPU Driver (recommended version 535.183)
- Conda
  - Python 3.8
- Hardware
  - Unitree G1 with Dex3 Hands
  - Realsense D455 * 1
  - Realsense D435 * 2
### Installation
You should first clone this repository to your Ubuntu computer by running:
```
https://github.com/OpenRobotLab/Homie.git
```
Then you can follow the README.md in each sub-repostory to install all three parts or just one of them.

If you have any questions about the usage of this repository, please feel free to drop an e-mail at **elgceben@gmail.com**, we will respond to it as soon as possible. Or, you can join our discussion wechat group (However, it has over 200 people now, if you would like to join, please add wechat: elgceben with info like "I want to join HOMIE discussion wechat group")



## 🔗 Citation

If you find our work helpful, please cite:

```bibtex
@article{ben2025homie,
  title={HOMIE: Humanoid Loco-Manipulation with Isomorphic Exoskeleton Cockpit},
  author={Ben, Qingwei and Jia, Feiyu and Zeng, Jia and Dong, Junting and Lin, Dahua and Pang, Jiangmiao},
  journal={arXiv preprint arXiv:2502.13013},
  year={2025}
}
```

</details>

## 📝 TODO List

- \[x\] Release the paper with demos.
- \[x\] Release all necessary code.
- \[ \] Release training code for more robots.
- \[ \] Upgrade the low-level control policy for more complex terrains and more robots.

## 📄 License

All code of HOMIE is under the <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License </a><a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/80x15.png" /></a>. It is strictly forbidden to use it for commercial purposes before asking our team.

## 👏 Acknowledgements


- [RSL_RL](https://github.com/leggedrobotics/rsl_rl): We use `rsl_rl` library to train the control policies for legged robots.
- [Legged_gym](https://github.com/leggedrobotics/rsl_rl): We use `legged_gym` library to train the control policies for legged robots.
- [HIMLoco](https://github.com/OpenRobotLab/HIMLoco): We use `HIMLoco` library as our codebase.
- [Walk-These-Ways](https://github.com/leggedrobotics/rsl_rl): Our robot deployment code is based on `walk-these-ways`.
- [Unitree SDK2](https://github.com/leggedrobotics/rsl_rl): We use `Unitree SDK2` library to control the robot.
- [HomunCulus](https://github.com/nepyope/Project-Homunculus): Our glove design refers to the principle of `HomunCulus` such as using `Hall sensors`.
# HOMIE

## 训练命令
conda activate homie
cd /home/air/yuelk/HOMIE/HomieRL

python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 4096 \
  --headless \
  --run_name elf3_homie \
  --rl_device cuda:0

## 下蹲推理命令
conda activate homie
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL

python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --rl_device cuda:0 \
  --play_mode crouch \
  --height_min 0.30 \
  --height_initial_hold_s 1 \
  --height_down_s 3 \
  --height_low_hold_s 1 \
  --height_up_s 3 \
  --freeze_upper_body

该命令使用 H3 阶段的默认 `walk_height=0.96 m`，站稳 `1 s` 后用 `3 s`
下蹲到 `0.30 m`，保持 `1 s`，再用 `3 s` 站回 `0.96 m`。更换 policy 时，
`--command_stage` 必须与 checkpoint 的 `training_manifest.json` 一致。
`--freeze_upper_body` 会让腰部和双臂保持配置中的默认关节位置。

## 走路推理命令

```bash
python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --rl_device cuda:0 \
  --play_mode walk \
  --x_vel 0.2 \
  --y_vel 0.0 \
  --yaw_vel 0.0 \
  --freeze_upper_body
```

该命令让 H3 policy 在默认 `walk_height=0.96 m` 下以 `0.2 m/s` 前进。速度必须位于
当前阶段的训练范围内；切换 policy 时必须同步修改阶段、run 名称和 checkpoint。

## ELF3 下蹲与高位行走双能力课程

课程顺序固定为：

```text
H0 -> H1 -> H2 -> H3 -> H4 -> V1 -> V2 -> V3
```

`H0` 到 `H4` 使用小速度逐步把行走高度从 `0.74 m` 提高到 `1.0 m`；
`V1` 到 `V3` 固定 `1.0 m` 行走高度并逐步放宽速度。所有阶段都保留
`0.30～1.0 m` 的原地高度控制样本，目标是同时保留下蹲恢复和高位行走能力，
不要求机器人在低位跟踪非零速度。

四种命令模式 `WALK/HIGH_STAND/CROUCH_LOW/CROUCH_FULL` 的训练比例为
`60/15/15/10`。ELF3 PPO 使用固定 `learning_rate=1e-4`、`schedule=fixed`
和 `entropy_coef=0.001`，防止从旧策略热启动后探索噪声快速增大。

首次 `H0` 从旧策略只加载模型权重，命令如下：

```bash
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL
python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 4096 \
  --headless \
  --command_stage H0 \
  --warm_start \
  --load_run Aug11_21-10-09_elf3_homie \
  --checkpoint 15800 \
  --run_name elf3_dual_capability_H0 \
  --max_iterations 800 \
  --rl_device cuda:0
```

`Aug13_16-20-26_elf3_crouch_walk_H0` 已发生训练退化，只保留用于日志诊断，
不得作为新阶段的源 run。每阶段最多训练 `800 iterations`，达到晋级条件后可提前结束。

跨阶段必须换用新的 `run_name`，并使用 `--warm_start` 从上一阶段选出的
checkpoint 开始；这种方式不继承 optimizer，iteration 从零重新计数。同一阶段进程
中断后才使用 `--resume`，它会完整恢复模型、两个 optimizer 和 iteration。两种加载方式
都必须显式提供 `--load_run` 和 `--checkpoint`。

每个阶段每 `200` iterations 保存并进行一次独立评估：

```bash
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL
python legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py \
  --task elf3 \
  --num_envs 256 \
  --headless \
  --command_stage H0 \
  --load_run '<H0 run 目录名>' \
  --checkpoint 200 \
  --output '/绝对路径/elf3_H0_model_200_eval.json' \
  --rl_device cuda:0
```

评估分别检查高位行走、静态高度和完整下蹲恢复轨迹，并输出稳定 JSON 与
`PASS/FAIL`。同一阶段最近连续三个 checkpoint 必须全部通过 walk、static 和 recovery
三套测试，且训练日志同时满足 `mean_episode_length >= 900`、
`Policy/mean_noise_std <= 0.55`，才允许进入下一阶段。下蹲失败不得由行走得分抵消，
行走失败也不得由下蹲得分抵消。

出现以下任一情况时停止当前 run，不等待训练自动恢复：

- iteration 200 时 `mean_episode_length` 持续低于 `800`；
- `Policy/mean_noise_std` 超过 `0.60`；
- 任一下蹲模式的 rollout 驻留比例显著低于配置，且由提前终止导致；
- 连续两个 checkpoint 的行走或下蹲恢复评估都比来源 checkpoint 更差。

从满足门槛的 checkpoint 中优先选择高位速度误差最低者；若相同，再选择下蹲高度误差
最低者。每个训练目录还会保存 `training_manifest.json`，同阶段 `--resume` 时配置必须与
源 manifest 的阶段、采样比例、下蹲范围和 PPO 参数一致。
