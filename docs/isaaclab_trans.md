# RTX 5090 下将 Elf3/HOMIE 从 Isaac Gym 迁移到 Isaac Lab 的具体计划

## 0. 当前结论

当前 `homie_train` 环境已经卡在硬件/二进制兼容层：

- RTX 5090 是 Blackwell，CUDA compute capability 为 `sm_120` / 12.0。
- 当前 Isaac Gym Preview 4 依赖 Python 3.8 生态，而 Python 3.8 下可用的 PyTorch 2.4.1 wheel 不包含 `sm_120` kernel。
- 报错 `RuntimeError: CUDA error: no kernel image is available for execution on the device` 不是项目代码问题，而是当前 PyTorch wheel 无法在 RTX 5090 上执行 CUDA kernel。

因此，如果机器只有 RTX 5090，后续不建议继续在 Isaac Gym Preview 4 上投入时间。推荐路线是：

> 新建 RTX 5090 可用的 Isaac Lab 环境，用 CUDA 12.8+ PyTorch wheel 跑通 `sm_120`，然后把当前 [HomieRL](../HomieRL/) 中的 `elf3` task 按 Isaac Lab task/extension 方式迁移。

迁移目标不是一次性重写所有功能，而是按可验证里程碑逐步推进：

1. 先让 RTX 5090 环境通过 PyTorch/Isaac Sim/Isaac Lab smoke test。
2. 再把 Elf3 资产转换到 Isaac Lab 能稳定加载的 USD/URDF 形式。
3. 先用 `DirectRLEnv` 复刻 HOMIE 的 action、observation、reward、termination 和 domain randomization。
4. 先用标准 PPO 做最小训练验证。
5. 最后再迁移 HOMIE 的 `HIMActorCritic` / `HIMPPO` / 导出与 BXI ROS2 部署链路。

---

## 1. 版本路线

### 1.1 必须满足的硬条件

RTX 5090 迁移 Isaac Lab 的核心硬条件是：

- 不再使用 Python 3.8。
- 不再使用当前 `homie_train` 环境。
- 使用 Python 3.10+，优先跟随 Isaac Lab 当前文档。
- 使用 PyTorch CUDA 12.8 或更新 wheel。
- 安装后必须能看到 `sm_120`，并能在 `cuda:0` 上跑矩阵乘法。

参考来源：

- NVIDIA CUDA GPU 表确认 RTX 5090 属于 compute capability 12.0：<https://developer.nvidia.com/cuda/gpus>
- NVIDIA RTX 5090 规格页标注 CUDA Capability 12.0：<https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/>
- PyTorch 安装页提供 CUDA 12.8 wheel 安装入口：<https://pytorch.org/get-started/locally/>
- Isaac Lab v2.3.2 pip 安装文档使用 `torch==2.7.0` + `cu128`：<https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/pip_installation.html>
- Isaac Lab develop 文档中，Isaac Sim 6.x / Python 3.12 路线使用 `cu128` PyTorch：<https://isaac-sim.github.io/IsaacLab/develop/source/setup/installation/pip_installation.html>

### 1.2 推荐环境策略

推荐新建一个独立环境，例如：

```bash
conda create -n isaaclab_5090 python=3.12 -y
source /home/pc/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab_5090
python -m pip install -U pip
```

然后按 Isaac Lab 当前官方文档安装 Isaac Sim / Isaac Lab。安装顺序以当时文档为准，但原则是：

1. 安装 Isaac Sim / Isaac Lab 所需依赖。
2. 安装或覆盖成 CUDA 12.8+ PyTorch wheel。
3. 验证 `sm_120`。

如果走 PyTorch CUDA 12.8 pip wheel，验证命令如下：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("arch list:", torch.cuda.get_arch_list())
x = torch.randn(64, 64, device="cuda")
y = x @ x
print("matmul ok:", y.shape, y.mean().item())
PY
```

验收标准：

- `torch.cuda.get_device_name(0)` 显示 RTX 5090。
- `torch.cuda.get_arch_list()` 中包含 `sm_120`，或者至少矩阵乘法 smoke test 不报 `no kernel image`。
- 如果仍然报 `sm_120 is not compatible`，停止迁移，先修复 PyTorch/驱动/Isaac Lab 安装，不要继续写环境代码。

### 1.3 Isaac Sim / Isaac Lab smoke test

PyTorch 通过后，再验证 Isaac Sim headless 能启动：

```bash
python - <<'PY'
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
print("Isaac Sim headless ok")
app.close()
PY
```

再验证 Isaac Lab 可以导入：

```bash
python - <<'PY'
import isaaclab
print("Isaac Lab import ok")
PY
```

如果 Isaac Lab 包名或导入方式随版本变化，以当前官方文档为准。这里的目标不是固定命令，而是确认 Isaac Sim/Isaac Lab 能在 RTX 5090 上启动。

---

## 2. 仓库组织方案

不建议把 Isaac Lab 直接混入当前 [HomieRL](../HomieRL/) 旧目录。旧目录继续作为 Isaac Gym/HOMIE 参考实现保留。

建议在 OpenHomie 仓库新增一个 Isaac Lab extension/project 目录：

```text
OpenHomie/
├── HomieRL/                         # 旧 Isaac Gym/HOMIE 参考实现，保留
├── isaaclab_ext/                    # 新增：OpenHomie Isaac Lab extension
│   ├── README.md
│   ├── pyproject.toml
│   └── source/
│       └── openhomie_isaaclab/
│           └── openhomie_isaaclab/
│               ├── __init__.py
│               ├── assets/
│               │   └── elf3/
│               │       ├── elf3.usd
│               │       ├── elf3.urdf
│               │       └── meshes/
│               ├── tasks/
│               │   └── locomotion/
│               │       └── elf3/
│               │           ├── __init__.py
│               │           ├── elf3_homie_env.py
│               │           ├── elf3_homie_env_cfg.py
│               │           ├── elf3_homie_mdp.py
│               │           └── agents/
│               │               ├── rsl_rl_ppo_cfg.py
│               │               └── him_ppo_cfg.py
│               └── rsl_rl_him/
│                   ├── him_actor_critic.py
│                   ├── him_estimator.py
│                   ├── him_ppo.py
│                   ├── him_rollout_storage.py
│                   └── him_on_policy_runner.py
├── docs/
│   ├── elf3_homie.md
│   └── isaaclab_trans.md            # 本计划
└── tests/
    ├── test_elf3_homie_static.py
    └── test_isaaclab_elf3_static.py # 新增
```

说明：

- `isaaclab_ext/` 只放 OpenHomie 自己的 Isaac Lab extension，不把外部 Isaac Lab 源码提交进来。
- 外部 Isaac Lab 可以 clone 到 `~/isaaclab/IsaacLab` 或其他目录。
- [HomieRL](../HomieRL/) 中的代码只作为迁移参考，不继续在 RTX 5090 上训练。
- 新增测试 [tests/test_isaaclab_elf3_static.py](../tests/test_isaaclab_elf3_static.py) 用来锁住 Elf3 joint order、obs/action 维度、policy joint mapping 等不变量。

---

## 3. 旧实现到 Isaac Lab 的文件映射

| 旧文件 | 当前作用 | Isaac Lab 目标位置 | 迁移动作 |
|---|---|---|---|
| [HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py](../HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py) | Elf3 核心训练配置 | `isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env_cfg.py` | 转成 Isaac Lab env/articulation/reward/event cfg |
| [HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf](../HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf) | Elf3 URDF 资产 | `isaaclab_ext/.../assets/elf3/elf3.urdf` 和 `elf3.usd` | 复制并转换为 USD，保持 mesh 相对路径 |
| [HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py](../HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py) | step、obs、reward、reset、DR 主逻辑 | `elf3_homie_env.py` / `elf3_homie_mdp.py` | 优先用 `DirectRLEnv` 复刻逻辑 |
| [HomieRL/legged_gym/legged_gym/envs/base/legged_robot_config.py](../HomieRL/legged_gym/legged_gym/envs/base/legged_robot_config.py) | 基础配置默认值 | `elf3_homie_env_cfg.py` | 迁移 sim dt、decimation、normalization、noise、PPO 默认值 |
| [HomieRL/rsl_rl/rsl_rl/modules/him_actor_critic.py](../HomieRL/rsl_rl/rsl_rl/modules/him_actor_critic.py) | HOMIE/HIM actor-critic | `rsl_rl_him/him_actor_critic.py` | 第二阶段迁移，先不阻塞标准 PPO smoke test |
| [HomieRL/rsl_rl/rsl_rl/modules/him_estimator.py](../HomieRL/rsl_rl/rsl_rl/modules/him_estimator.py) | 估计 base linear velocity | `rsl_rl_him/him_estimator.py` | 必须保持 critic obs 中 base linear velocity 的位置 |
| [HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py](../HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py) | 自定义 HIMPPO | `rsl_rl_him/him_ppo.py` | 保留 `use_flip=False`，不要复用 G1 mirror |
| [HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py](../HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py) | 自定义 runner | `rsl_rl_him/him_on_policy_runner.py` | 适配 Isaac Lab env wrapper |
| [HomieRL/legged_gym/legged_gym/utils/helpers.py](../HomieRL/legged_gym/legged_gym/utils/helpers.py) | JIT export | Isaac Lab export script | 去掉 `76` 单步 obs 硬编码，Elf3 是 `80` |
| [HomieRL/legged_gym/legged_gym/scripts/export_onnx.py](../HomieRL/legged_gym/legged_gym/scripts/export_onnx.py) | ONNX 导出 | `isaaclab_ext/scripts/export_elf3_him_onnx.py` | dummy input 从 cfg 推导，Elf3 是 `480` |
| [bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/) | BXI ROS2 部署参考 | 部署阶段参考 | 后期适配，不参与第一阶段训练 smoke test |

---

## 4. Elf3 不变量：迁移时必须保持

### 4.1 29 DOF 顺序

当前 Elf3 active joint order 必须保持，不要为了训练方便重排 URDF：

| index | joint name | 分组 | policy 控制 |
|---:|---|---|---|
| 0 | `waist_y_joint` | 腰 | 否 |
| 1 | `waist_x_joint` | 腰 | 否 |
| 2 | `waist_z_joint` | 腰 | 否 |
| 3 | `l_hip_y_joint` | 左腿 | 是 |
| 4 | `l_hip_x_joint` | 左腿 | 是 |
| 5 | `l_hip_z_joint` | 左腿 | 是 |
| 6 | `l_knee_y_joint` | 左腿 | 是 |
| 7 | `l_ankle_y_joint` | 左腿 | 是 |
| 8 | `l_ankle_x_joint` | 左腿 | 是 |
| 9 | `r_hip_y_joint` | 右腿 | 是 |
| 10 | `r_hip_x_joint` | 右腿 | 是 |
| 11 | `r_hip_z_joint` | 右腿 | 是 |
| 12 | `r_knee_y_joint` | 右腿 | 是 |
| 13 | `r_ankle_y_joint` | 右腿 | 是 |
| 14 | `r_ankle_x_joint` | 右腿 | 是 |
| 15 | `l_shoulder_y_joint` | 左臂 | 否 |
| 16 | `l_shoulder_x_joint` | 左臂 | 否 |
| 17 | `l_shoulder_z_joint` | 左臂 | 否 |
| 18 | `l_elbow_y_joint` | 左臂 | 否 |
| 19 | `l_wrist_x_joint` | 左臂 | 否 |
| 20 | `l_wrist_y_joint` | 左臂 | 否 |
| 21 | `l_wrist_z_joint` | 左臂 | 否 |
| 22 | `r_shoulder_y_joint` | 右臂 | 否 |
| 23 | `r_shoulder_x_joint` | 右臂 | 否 |
| 24 | `r_shoulder_z_joint` | 右臂 | 否 |
| 25 | `r_elbow_y_joint` | 右臂 | 否 |
| 26 | `r_wrist_x_joint` | 右臂 | 否 |
| 27 | `r_wrist_y_joint` | 右臂 | 否 |
| 28 | `r_wrist_z_joint` | 右臂 | 否 |

必须显式定义：

```python
POLICY_JOINT_NAMES = [
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
    "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
    "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
]
```

运行时根据 articulation 的 joint names 推导：

```python
lower_dof_indices = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
upper_dof_indices = [0, 1, 2, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
```

绝不能假设“前 12 个 DOF 是腿”。

### 4.2 训练维度

迁移后应保持当前 Elf3/HOMIE 维度：

```text
num_robot_dofs = 29
num_policy_actions = 12
num_one_step_actor_obs = 80
num_actor_history = 6
num_actor_obs = 480
num_one_step_critic_obs = 83
num_critic_history = 1
num_critic_obs = 83
```

单步 actor obs 顺序必须保持：

| 片段 | 维度 | 说明 |
|---|---:|---|
| `commands[:, :3] * commands_scale` | 3 | `lin_vel_x`, `lin_vel_y`, `yaw_vel` |
| `commands[:, 4]` | 1 | height command |
| `imu_ang_vel * ang_vel_scale` | 3 | IMU body angular velocity |
| `imu_projected_gravity` | 3 | IMU projected gravity |
| `(dof_pos - default_dof_pos) * dof_pos_scale` | 29 | 全 29 DOF |
| `dof_vel * dof_vel_scale` | 29 | 全 29 DOF |
| `policy_actions` | 12 | 上一步/当前腿部 policy action |
| 合计 | 80 |  |

critic obs 在 actor one-step obs 后追加：

```text
base_lin_vel * lin_vel_scale  # 3 维
```

因此 critic 单步为 `83`。

### 4.3 control 语义

旧实现中 Elf3 使用 `control_type = "M"`：

- policy 输出 12 维腿部 action。
- 环境内部 scatter 成 29 维 `full_actions`。
- 腿部 12 个 DOF 使用 PD 计算 torque，并以 effort 形式作用到 lower DOF。
- 腰部和双臂 17 个 DOF 使用 upper-body curriculum 生成 position target。

Isaac Lab 中第一版要复刻这个语义：

1. `actions` 输入 shape 是 `(num_envs, 12)`。
2. clip 到 `[-clip_actions, clip_actions]`。
3. 生成 `full_actions` shape `(num_envs, 29)`。
4. `full_actions[:, lower_dof_indices] = policy_actions`。
5. `full_actions[:, upper_dof_indices] = current_upper_actions`。
6. 计算腿部 target：`default_pos + action_scale * full_actions`。
7. lower DOF 计算 torque 并设置 effort target。
8. upper DOF 设置 position target。

---

## 5. 推荐实现架构

### 5.1 第一版使用 `DirectRLEnv`

Isaac Lab 有 manager-based 和 direct 两种常见写法。这里第一版推荐 `DirectRLEnv`，原因是：

- 当前 [legged_robot.py](../HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py) 的逻辑高度自定义。
- action scatter、upper-body curriculum、HIM obs history、termination privileged obs 都不是简单配置项。
- 用 `DirectRLEnv` 更容易逐行复刻旧行为，减少迁移变量。

第一版目标文件：

```text
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env_cfg.py
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env.py
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_mdp.py
```

后续如果训练稳定，再考虑把 reward、termination、events 拆成 Isaac Lab manager terms。

### 5.2 Gymnasium task 注册

新增 task id，例如：

```text
OpenHomie-Elf3-Homie-Direct-v0
```

目标注册逻辑放在：

```text
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/__init__.py
```

示意：

```python
import gymnasium as gym

from .elf3_homie_env import Elf3HomieEnv
from .elf3_homie_env_cfg import Elf3HomieEnvCfg


gym.register(
    id="OpenHomie-Elf3-Homie-Direct-v0",
    entry_point="openhomie_isaaclab.tasks.locomotion.elf3.elf3_homie_env:Elf3HomieEnv",
    kwargs={
        "env_cfg_entry_point": Elf3HomieEnvCfg,
        "rsl_rl_cfg_entry_point": "openhomie_isaaclab.tasks.locomotion.elf3.agents.rsl_rl_ppo_cfg:Elf3HomiePPORunnerCfg",
    },
)
```

具体字段名称按当前 Isaac Lab 版本调整，但 task id 要固定，方便训练和测试脚本使用。

---

## 6. 分阶段实施计划

## 阶段 M0：锁定旧实现不变量

### 目标

在迁移前确认当前 Elf3/HOMIE 配置已经满足预期，避免把错误带到 Isaac Lab。

### 操作

运行现有静态测试：

```bash
cd /home/pc/yuelk_project/OpenHomie
pytest tests/test_elf3_homie_static.py -q
```

补充新测试文件：

```text
tests/test_isaaclab_elf3_static.py
```

测试内容：

- Isaac Lab extension 中的 `POLICY_JOINT_NAMES` 等于当前 12 个腿部关节。
- `lower_dof_indices == list(range(3, 15))`。
- `upper_dof_indices == [0, 1, 2, *range(15, 29)]`。
- `num_policy_actions == 12`。
- `num_robot_dofs == 29`。
- `num_one_step_actor_obs == 80`。
- `num_actor_obs == 480`。
- `num_one_step_critic_obs == 83`。
- `use_flip == False`。

### 验收标准

- 旧测试全部通过。
- 新的 Isaac Lab 静态测试能在不启动 Isaac Sim 的情况下导入配置并通过。

---

## 阶段 M1：搭建 RTX 5090 Isaac Lab 环境

### 目标

解决硬件兼容问题，确认 RTX 5090 能跑 PyTorch + Isaac Sim + Isaac Lab。

### 操作

新建环境，不复用 `homie_train`：

```bash
source /home/pc/miniconda3/etc/profile.d/conda.sh
conda create -n isaaclab_5090 python=3.12 -y
conda activate isaaclab_5090
python -m pip install -U pip
```

按 Isaac Lab 当前文档安装 Isaac Sim / Isaac Lab。然后强制验证 PyTorch CUDA 12.8+：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0))
print("arch:", torch.cuda.get_arch_list())
x = torch.randn(128, 128, device="cuda")
print((x @ x).sum().item())
PY
```

再验证 Isaac Sim：

```bash
python - <<'PY'
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
print("isaac sim ok")
app.close()
PY
```

### 验收标准

- PyTorch smoke test 不报 `sm_120` / `no kernel image`。
- Isaac Sim headless 能启动和关闭。
- Isaac Lab 能 import。

### 风险

如果 PyTorch 通过但 Isaac Sim 启动失败，优先检查：

- NVIDIA driver 版本是否满足 Isaac Sim 当前版本要求。
- 是否混装了不同 CUDA wheel。
- 是否在 `homie_train` 或 Python 3.8 环境中误操作。

---

## 阶段 M2：Elf3 资产迁移到 Isaac Lab

### 目标

让 Isaac Lab 能加载 Elf3 articulation，并保持 29 DOF、link names、joint limits、effort limits 和 mesh 路径正确。

### 操作

复制资产到新 extension：

```text
源：HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf
源：HomieRL/legged_gym/resources/robots/elf3_description/urdf/meshes/*.STL

目标：isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/assets/elf3/elf3.urdf
目标：isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/assets/elf3/meshes/*.STL
```

然后使用 Isaac Sim URDF Importer 或一次性转换脚本生成：

```text
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/assets/elf3/elf3.usd
```

转换后必须检查：

- 29 个 active joints 是否都存在。
- joint 顺序是否与旧 URDF 一致。
- `torso_link` 是否存在。
- `imu_link` 是否存在。
- `l_ankle_x_link` / `r_ankle_x_link` 是否存在。
- `l_wrist_z_link` / `r_wrist_z_link` 是否存在。
- mesh 是否能加载。
- collision 是否正常。
- self-collision 设置是否符合旧配置。

### 目标 ArticulationCfg 内容

在 `elf3_homie_env_cfg.py` 中定义 Elf3 articulation：

- `prim_path = "/World/envs/env_.*/Robot"`
- asset 指向 `elf3.usd`
- init root pose：`pos = (0.0, 0.0, 0.75)`
- default joint angles 迁移自 [elf3_29dof_config.py](../HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py)
- stiffness/damping 迁移自 `control.stiffness` / `control.damping`
- effort/velocity limits 优先从 URDF/USD 读取，不要手写猜测

### 验收标准

写一个最小脚本，例如：

```text
isaaclab_ext/scripts/check_elf3_asset.py
```

要求：

- headless 启动 Isaac Sim。
- 创建 1 个 env。
- 加载 Elf3。
- 打印 joint names。
- 与预期 29 DOF 列表完全一致。
- 随机 reset 100 次不崩溃。

---

## 阶段 M3：实现最小 `DirectRLEnv` 骨架

### 目标

先不做完整 reward 和 domain randomization，只实现 reset/step/action/obs shape，跑通随机 action。

### 操作

实现：

```text
elf3_homie_env_cfg.py
elf3_homie_env.py
```

`Elf3HomieEnvCfg` 至少包含：

```text
num_envs = 4096
num_robot_dofs = 29
num_policy_actions = 12
num_one_step_actor_obs = 80
num_actor_history = 6
num_actor_obs = 480
num_one_step_critic_obs = 83
num_critic_history = 1
num_critic_obs = 83
decimation = 4
sim_dt = 1 / 200
policy_dt = 4 / 200 = 0.02
clip_actions = 100
clip_observations = 100
action_scale = 0.25
episode_length_s = 20
```

`Elf3HomieEnv` 至少实现：

- `_setup_scene()`：创建 ground plane、clone envs、加载 Elf3 articulation、创建 contact sensors。
- `_pre_physics_step(actions)`：保存 policy actions，scatter 到 29 DOF full actions。
- `_apply_action()`：先实现简单 position target 或 torque target，后续再复刻 mixed control。
- `_get_observations()`：返回 `policy` obs shape `(num_envs, 480)`，`critic` obs shape `(num_envs, 83)`。
- `_get_rewards()`：第一版返回 0 或只返回 alive reward。
- `_get_dones()`：只做 timeout。
- `_reset_idx(env_ids)`：重置 root state、joint pos、joint vel、history buffer。

### smoke test 命令

使用小 env 数：

```bash
cd /path/to/IsaacLab
./isaaclab.sh -p /home/pc/yuelk_project/OpenHomie/isaaclab_ext/scripts/random_step_elf3.py \
  --task OpenHomie-Elf3-Homie-Direct-v0 \
  --num_envs 16 \
  --headless \
  --steps 200
```

### 验收标准

- 能创建 16 个 env。
- random action shape 是 `(16, 12)`。
- policy obs shape 是 `(16, 480)`。
- critic obs shape 是 `(16, 83)`。
- step 200 次不崩溃。
- reset 后 history buffer 正常清零或按旧逻辑初始化。

---

## 阶段 M4：复刻 action、observation 和 mixed control

### 目标

让 Isaac Lab env 的核心 I/O 与旧 HOMIE Elf3 对齐。

### 操作

#### Action scatter

实现：

```python
self.policy_actions = torch.clip(actions, -clip_actions, clip_actions)
self.full_actions.zero_()
self.full_actions[:, self.lower_dof_indices] = self.policy_actions
self.full_actions[:, self.upper_dof_indices] = self.current_upper_actions
```

#### Upper-body curriculum

迁移旧逻辑：

- `upper_interval_s = 1`
- `init_upper_ratio = 0.0`
- `action_curriculum = True`
- `current_upper_actions`
- `random_upper_actions`
- `delta_upper_actions`
- `random_joint_ratio`

第一版可以先固定 upper body 为 default pose；random action/env smoke 稳定后再打开 upper-body curriculum。

#### Observation

必须复刻顺序：

```text
commands[:3] * [lin_vel_scale, lin_vel_scale, ang_vel_scale]
commands[4]
imu_ang_vel * ang_vel_scale
imu_projected_gravity
dof_pos - default_dof_pos
dof_vel
policy_actions
```

默认 scale：

```text
lin_vel = 2.0
ang_vel = 0.5
dof_pos = 1.0
dof_vel = 0.05
```

注意：actor obs 不包含 base linear velocity；critic obs 才追加 base linear velocity。

#### Mixed control

复刻旧 `control_type = "M"`：

- lower DOF：PD torque/effort。
- upper DOF：position target。
- `action_scale = 0.25`。
- `decimation = 4`。

如果 Isaac Lab actuator API 不允许同一 articulation 对不同 DOF 同时用 effort 和 position target，第一阶段替代方案：

1. 为 lower DOF 配 effort actuator。
2. 为 upper DOF 配 implicit/position actuator。
3. 或将全部 DOF 先用 position actuator 跑通 smoke test，再切回混合控制。

不要因为 API 方便而改成 12 维全身 action；Elf3/HOMIE 的训练假设是 policy 只控制腿。

### 验收标准

新增 parity 测试：

- 输入全 0 action，`full_actions[:, 3:15]` 全 0。
- 输入 `torch.arange(12)`，只写入 indices `3..14`。
- upper indices 不被 policy action 覆盖。
- obs shape 和 slice 边界完全正确。

---

## 阶段 M5：迁移 termination、reward 和 domain randomization

### 目标

在 Isaac Lab 中逐项恢复旧 HOMIE 训练信号。

### 5.1 Termination

迁移旧条件：

- torso contact force norm `> 10`。
- episode timeout。
- projected gravity xy norm `> 0.8`。

需要配置 contact sensor 或 body contact query：

```text
terminate_after_contacts_on = ["torso"]
termination body/link = "torso_link" 或 USD 中对应 body 名
foot bodies = "l_ankle_x_link", "r_ankle_x_link"
```

验收：

- 手动让机器人倒地，能触发 reset。
- timeout reset 不计作真实 failure 时，需要在 extras 中保留 timeout 信息。

### 5.2 Rewards 分批迁移

不要一次性迁移所有 reward。建议分三批：

#### 第一批：基础 tracking + 姿态稳定

- `tracking_x_vel`
- `tracking_y_vel`
- `tracking_ang_vel`
- `tracking_base_height`
- `lin_vel_z`
- `ang_vel_xy`
- `orientation`

目标：机器人能学到站立/简单速度跟踪。

#### 第二批：关节和动作正则

- `action_rate`
- `dof_acc`
- `dof_pos_limits`
- `dof_vel`
- `dof_vel_limits`
- `torques`
- `torque_limits`
- `joint_power`
- `smoothness`
- `joint_tracking_error`
- `action_vanish`
- `stand_still`
- `deviation_hip_joint`
- `deviation_ankle_joint`
- `deviation_knee_joint`

目标：动作不过猛，关节不越界，训练曲线稳定。

#### 第三批：足端/contact/gait

- `feet_air_time`
- `feet_clearance`
- `feet_distance_lateral`
- `knee_distance_lateral`
- `feet_stumble`
- `no_fly`
- `feet_slip`
- `feet_contact_forces`
- `contact_momentum`

注意：Elf3 当前只有 `l_ankle_x_link` 和 `r_ankle_x_link` 作为足端。旧配置中：

```text
feet_ground_parallel = 0.0
feet_parallel = 0.0
```

迁移时保持禁用，不要误打开。

### 5.3 Domain randomization

分批打开，不要一开始全开：

#### DR 批次 A：低风险

- friction `[0.1, 3.0]`
- restitution `[0.0, 1.0]`
- initial joint pos scale `[0.8, 1.2]`
- initial joint pos offset `[-0.1, 0.1]`

#### DR 批次 B：动力学随机化

- link mass `[0.8, 1.2]`
- torso payload `[-5, 10]`
- hand payload `[-0.1, 0.3]`
- body displacement `[-0.1, 0.1]`
- kp/kd `[0.9, 1.1]`

#### DR 批次 C：扰动

- push interval `4 s`
- max xy push velocity `0.5`
- upper-body curriculum
- action delay

旧代码中 `delay=True` 可能没有真正作用于 torque 计算，因为生成了 `delayed_actions` 但实际 `_compute_torques(self.actions)` 仍用当前 action。迁移时要做一个明确选择：

- 如果目标是复现实验：先复刻当前行为，即不启用真实 delay。
- 如果目标是提高 sim2real 鲁棒性：新增真实 action delay，但要单独记录为行为变化。

### 验收标准

每迁移一批 reward/DR，都跑：

```bash
# 先小规模
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task OpenHomie-Elf3-Homie-Direct-v0 \
  --num_envs 128 \
  --headless \
  --max_iterations 20
```

检查：

- 无 NaN。
- reward term 都有数值。
- reset rate 合理。
- 机器人不会刚 reset 就全部倒地。

---

## 阶段 M6：先用标准 PPO 做最小训练

### 目标

在迁移 HIM 前，确认 Isaac Lab env 本身可以训练。

### 操作

新增：

```text
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/agents/rsl_rl_ppo_cfg.py
```

第一版使用 Isaac Lab 标准 rsl_rl PPO：

```text
actor obs dim = 480
critic obs dim = 83
action dim = 12
actor hidden dims = [512, 256, 256]
critic hidden dims = [512, 256, 256]
activation = elu
num_steps_per_env = 50
num_learning_epochs = 5
num_mini_batches = 4
learning_rate = 1e-3
gamma = 0.99
lam = 0.95
desired_kl = 0.01
entropy_coef = 0.01
max_grad_norm = 1.0
```

先跑短训练：

```bash
cd /path/to/IsaacLab
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task OpenHomie-Elf3-Homie-Direct-v0 \
  --num_envs 256 \
  --headless \
  --max_iterations 50
```

再逐步放大：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task OpenHomie-Elf3-Homie-Direct-v0 \
  --num_envs 1024 \
  --headless \
  --max_iterations 500
```

最终 RTX 5090 上尝试：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task OpenHomie-Elf3-Homie-Direct-v0 \
  --num_envs 4096 \
  --headless \
  --max_iterations 50000
```

### 验收标准

- 50 iteration smoke test 无崩溃、无 NaN。
- 500 iteration 后 reward 有上升趋势。
- `num_envs=4096` 不 OOM。
- GPU 利用率正常。

---

## 阶段 M7：迁移 HOMIE/HIM 训练栈

### 目标

恢复原 HOMIE 的 `HIMActorCritic`、`HIMEstimator`、`HIMPPO` 和 history obs 逻辑。

### 操作

从旧 rsl_rl 迁移：

```text
HomieRL/rsl_rl/rsl_rl/modules/him_actor_critic.py
HomieRL/rsl_rl/rsl_rl/modules/him_estimator.py
HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py
HomieRL/rsl_rl/rsl_rl/storage/him_rollout_storage.py
HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py
```

目标位置：

```text
isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/rsl_rl_him/
```

关键要求：

- `use_flip = False`。
- `symmetry_scale = 0.0`。
- 不调用 G1 mirror/flip 路径。
- actor 输入仍是 480 维 actor history obs。
- critic 输入仍是 83 维 privileged obs。
- `HIMEstimator` 监督目标必须仍然是 critic obs 中的 base linear velocity。
- export 时不要再用 `76 * 6`，Elf3 是 `80 * 6 = 480`。

### Runner 适配重点

Isaac Lab 标准 wrapper 与旧 `HIMOnPolicyRunner` 返回值不同。要检查以下点：

- env observations 是否按 group 返回：`policy` 和 `critic`。
- timeout bootstrap 是否等价。
- terminal privileged obs 是否还能传给 storage。
- `env.num_lower_dof` 旧字段要替换成 `action_dim = 12`。
- `env.num_actions` 在 Isaac Lab 中不要混淆为 29。

建议做两步：

1. 先让 HIM 网络能在 dummy obs 上 forward。
2. 再接入 Isaac Lab train loop。

### 验收标准

- dummy forward：输入 `(N, 480)`，输出 `(N, 12)`。
- estimator loss 有数值且无 NaN。
- `use_flip=False` 时不会创建或写入 symmetry transition。
- 训练 50 iteration 无崩溃。
- 与标准 PPO 相比，HIM 训练曲线至少不退化到无法站立。

---

## 阶段 M8：导出 ONNX / TorchScript 并对接部署

### 目标

生成 Elf3 可部署策略，并为 BXI ROS2 链路准备正确的 obs/action mapping。

### 操作

新增导出脚本：

```text
isaaclab_ext/scripts/export_elf3_him_onnx.py
```

导出要求：

```text
input: obs_history, shape = [1, 480]
output: action, shape = [1, 12]
obs_single_dim = 80
history_len = 6
action_scale = 0.25
policy_joint_indices = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
full_dof_count = 29
```

不要复用 G1 的硬编码：

- `76`
- `456`
- “前 12 个 DOF 是腿”

### BXI ROS2 对接

参考：

- [bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/inference/amp.py](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/inference/amp.py)
- [bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/inference/beyondmimic.py](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/inference/beyondmimic.py)
- [bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/config/elf3_state_machine.yaml](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/config/elf3_state_machine.yaml)

注意：BXI 示例里已有的 no-arm IsaacLab ONNX 可能是：

```text
540D input
10 帧历史
15 维 controlled action
腰 + 腿控制
```

这和 HOMIE Elf3 计划不同：

```text
480D input
6 帧历史
12 维腿部 action
腰和双臂不由 policy 直接控制
```

所以只能参考 mapping 和 ROS2 发布方式，不能直接复用维度。

### 验收标准

- ONNX Runtime 能加载模型。
- dummy input `(1, 480)` 输出 `(1, 12)`。
- 部署侧构造 obs 的顺序与训练完全一致。
- action 只写入 Elf3 joint indices `3..14`。
- 腰和手臂保持 default/curriculum/状态机指定目标，不被 policy action 覆盖。

---

## 阶段 M9：训练放大与质量门槛

### 目标

从 smoke test 进入真实训练。

### 训练顺序

1. `num_envs=16`，random action，200 steps。
2. `num_envs=128`，PPO 20 iterations。
3. `num_envs=256`，PPO 50 iterations。
4. `num_envs=1024`，PPO 500 iterations。
5. `num_envs=4096`，正式训练。
6. 标准 PPO 稳定后，切 HIM。
7. HIM 稳定后，再全量 DR。

### 每次训练必须记录

- Isaac Lab version。
- Isaac Sim version。
- Python version。
- PyTorch version。
- `torch.version.cuda`。
- `torch.cuda.get_arch_list()`。
- NVIDIA driver version。
- task id。
- obs/action dims。
- reward enabled list。
- DR enabled list。
- git commit。

### 质量门槛

短训练阶段：

- 无 CUDA error。
- 无 NaN。
- reset rate 不异常。
- policy action 不长期饱和。
- torso contact termination 不在 reset 后立即大面积触发。

中训练阶段：

- tracking reward 上升。
- base height reward 上升或稳定。
- action_rate / torque penalty 不爆炸。
- 左右脚 contact pattern 有合理交替。

正式训练前：

- 4096 env 不 OOM。
- 单 iteration 时间合理。
- 日志和 checkpoint 正常保存。

---

## 7. 关键风险与处理策略

| 风险 | 表现 | 处理 |
|---|---|---|
| PyTorch 仍不支持 `sm_120` | 启动训练时报 `no kernel image` | 停止代码迁移，换 CUDA 12.8+ wheel 或更新 Isaac Lab 环境 |
| Isaac Sim 版本不支持当前驱动 | headless 启动失败 | 升级 NVIDIA driver 或换 Isaac Lab/Isaac Sim 组合 |
| USD 转换后 joint 顺序变化 | policy 控制错关节 | 用静态测试比对 joint names，禁止按 index 手写猜测 |
| 误把 `num_actions` 设为 29 | policy 输出维度错误 | 统一命名：`num_robot_dofs=29`，`num_policy_actions=12` |
| 误把前 12 个 joint 当腿 | 腰被 policy 控制 | 所有 action 写入必须通过 `POLICY_JOINT_NAMES` 推导 indices |
| reward 一次性全迁移导致 NaN | 短训练崩溃 | 按 M5 三批迁移，每批都有 smoke train |
| G1 symmetry 被误启用 | obs/action 被错误 mirror | `use_flip=False`，`symmetry_scale=0.0`，测试禁止调用 G1 flip |
| HIM estimator 目标错位 | 速度估计学错 | critic obs 顺序固定，base linear velocity 必须在最后 3 维 |
| BXI 部署维度混用 | ONNX 输入输出 shape 不匹配 | HOMIE Elf3 固定 480 input / 12 output，部署侧单独适配 |
| action delay 行为变化 | sim2real 或训练曲线变化 | 先复刻旧行为，后续单独实验真实 delay |

---

## 8. 最小可执行任务清单

### 第 1 批：环境与资产

- [ ] 新建 `isaaclab_5090` conda 环境。
- [ ] 安装 Isaac Lab + CUDA 12.8+ PyTorch。
- [ ] 通过 RTX 5090 PyTorch smoke test。
- [ ] 通过 Isaac Sim headless smoke test。
- [ ] 新建 `isaaclab_ext/` extension 目录。
- [ ] 复制 Elf3 URDF/meshes。
- [ ] 转换或导入 Elf3 USD。
- [ ] 新增 asset joint order 检查脚本。

### 第 2 批：DirectRLEnv smoke test

- [ ] 新增 `Elf3HomieEnvCfg`。
- [ ] 新增 `Elf3HomieEnv`。
- [ ] 注册 task `OpenHomie-Elf3-Homie-Direct-v0`。
- [ ] 实现 reset。
- [ ] 实现 action scatter。
- [ ] 实现 obs history buffer。
- [ ] 实现 timeout done。
- [ ] random action 跑 200 steps。

### 第 3 批：HOMIE 行为复刻

- [ ] 复刻 mixed control。
- [ ] 复刻 command sampler。
- [ ] 复刻 base/IMU observation。
- [ ] 分批迁移 rewards。
- [ ] 分批迁移 domain randomization。
- [ ] 标准 PPO 50 iteration smoke train。
- [ ] 标准 PPO 500 iteration 验证趋势。

### 第 4 批：HIM 与导出

- [ ] 迁移 `HIMActorCritic`。
- [ ] 迁移 `HIMEstimator`。
- [ ] 迁移 `HIMPPO`。
- [ ] 迁移/适配 runner/storage。
- [ ] HIM 50 iteration smoke train。
- [ ] 导出 ONNX，输入 480，输出 12。
- [ ] BXI ROS2 部署侧构造 480D obs。
- [ ] action 写入 joint indices `3..14`。

---

## 9. 推荐当前下一步

当前最应该先做的是 M1，不要直接开始写 Isaac Lab env。原因是如果 RTX 5090 环境没有通过 `sm_120` smoke test，后面所有迁移代码都无法验证。

建议立即执行：

```bash
source /home/pc/miniconda3/etc/profile.d/conda.sh
conda create -n isaaclab_5090 python=3.12 -y
conda activate isaaclab_5090
python -m pip install -U pip
```

然后按照 Isaac Lab 官方文档安装 Isaac Sim / Isaac Lab，并确保 PyTorch 是 CUDA 12.8+ wheel。通过以下命令后，再进入 M2/M3：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_arch_list())
x = torch.randn(64, 64, device="cuda")
print((x @ x).shape)
PY
```

只有这个 smoke test 通过，才开始创建 [isaaclab_ext/](../isaaclab_ext/) 和迁移 Elf3 task。
