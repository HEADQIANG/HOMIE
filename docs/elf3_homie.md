# Elf3 替换 HOMIE G1 的训练迁移计划

## 0. 背景与目标

当前 HOMIE 训练链路以 Unitree G1 为默认机器人：`g1` task 通过 G1 URDF、G1 关节命名、G1 足端/IMU/body 名称、G1 观测维度、G1 symmetry/mirror 映射和 G1 部署脚本组成完整闭环。

本计划以 [bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/elf3.urdf](../bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/elf3.urdf) 作为 BXI 源模型，将其复制到 HomieRL 资产目录后替换 G1 训练对象，但**保持 HOMIE 风格**：

- policy 只输出并控制 **12 个腿部关节**；
- 腰部和双臂作为上半身 DOF，由默认姿态、position target 或 HOMIE 原有 upper-body curriculum 管理；
- 独立 `elf3` task 与现有 `g1` task 并存；
- BXI 源模型保持原始 29 DOF 顺序；HomieRL 训练副本将 `waist_x_joint` 固定为 0 rad，按剩余相对顺序导入 28 个 active DOF；
- 通过显式 `lower_dof_indices` / `upper_dof_indices` 映射解决 HOMIE 现有 “前 12 个 DOF 是腿” 的 G1 假设。

> 核心判断：这不是简单把 `asset.file` 从 G1 URDF 改为 Elf3 URDF。BXI 源模型顺序是 `腰 3 + 左腿 6 + 右腿 6 + 左臂 7 + 右臂 7`；HomieRL 将腰 roll 固定后的 active 顺序是 `腰 2 + 左腿 6 + 右腿 6 + 左臂 7 + 右臂 7`。迁移前 HOMIE 大量代码默认 `前 12 个 DOF = 双腿`，如果只改配置，policy 会错误控制腰部和半条腿；现有实现已用显式 joint-name 映射解除该假设。

---

## 1. 推荐单一路线

采用以下路线：

> **独立 `elf3` task + 保留 BXI 源模型的 29-joint 顺序 + HomieRL Isaac Gym 副本固定腰 roll 并按 28-active-DOF 顺序训练 + 在 HOMIE 环境层使用显式腿部/上身 DOF 映射 + Elf3 使用 config-driven symmetry + 部署单独适配 BXI ROS2。**

不推荐的路线：

- 不推荐直接覆盖 `g1` task：会失去 G1 baseline，日志、checkpoint、部署脚本也会混淆。
- 不推荐重排 URDF 让腿关节变成前 12 个：训练端可能简单一些，但会引入训练顺序与 BXI ROS2/hardware 顺序不一致的问题，后续部署更容易错。
- 不推荐第一阶段就直接修改 G1 硬件部署代码上机：训练、导出、部署三部分风险应分阶段验证。

---

## 2. Elf3 机器人不变量

### 2.1 目标 URDF

源资产：

```text
bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/elf3.urdf
```

该路径下的 `elf3_dof29_hand` 是 BXI 源模型：

- 活动 DOF：29 个 revolute joints；
- `hand` 版本只是左右末端 mesh 改为 `l_hand.STL` / `r_hand.STL`，不是灵巧手模型，不增加手指 DOF；
- 头部关节在 `dof29` 版本中是 fixed，不参与训练动作维度。

HomieRL 训练使用复制后的 [HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf](../HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf)。该副本将 `waist_x_joint` 固定为 `0` rad，因此 Isaac Gym 导入 **28 个 active revolute joints**。`waist_x_joint` 仍作为 fixed joint 保留在 URDF 树中，但不再占用 HomieRL DOF index。

`isaaclab_ext` 中的 Isaac Lab 资产副本保持原始 29 DOF，不在本次 HomieRL 变更范围内。

### 2.2 HomieRL Elf3 28 active DOF 顺序

HomieRL 依照 BXI 原始相对顺序导入下列 28 个 active DOF；原始 index 1 的 `waist_x_joint` 是 0 rad fixed joint，不出现在 active 表中：

| index | joint name | 分组 | policy 控制 |
|---:|---|---|---|
| 0 | `waist_y_joint` | 腰 | 否 |
| 1 | `waist_z_joint` | 腰 | 否 |
| 2 | `l_hip_y_joint` | 左腿 | 是 |
| 3 | `l_hip_x_joint` | 左腿 | 是 |
| 4 | `l_hip_z_joint` | 左腿 | 是 |
| 5 | `l_knee_y_joint` | 左腿 | 是 |
| 6 | `l_ankle_y_joint` | 左腿 | 是 |
| 7 | `l_ankle_x_joint` | 左腿 | 是 |
| 8 | `r_hip_y_joint` | 右腿 | 是 |
| 9 | `r_hip_x_joint` | 右腿 | 是 |
| 10 | `r_hip_z_joint` | 右腿 | 是 |
| 11 | `r_knee_y_joint` | 右腿 | 是 |
| 12 | `r_ankle_y_joint` | 右腿 | 是 |
| 13 | `r_ankle_x_joint` | 右腿 | 是 |
| 14 | `l_shoulder_y_joint` | 左臂 | 否 |
| 15 | `l_shoulder_x_joint` | 左臂 | 否 |
| 16 | `l_shoulder_z_joint` | 左臂 | 否 |
| 17 | `l_elbow_y_joint` | 左臂 | 否 |
| 18 | `l_wrist_x_joint` | 左臂 | 否 |
| 19 | `l_wrist_y_joint` | 左臂 | 否 |
| 20 | `l_wrist_z_joint` | 左臂 | 否 |
| 21 | `r_shoulder_y_joint` | 右臂 | 否 |
| 22 | `r_shoulder_x_joint` | 右臂 | 否 |
| 23 | `r_shoulder_z_joint` | 右臂 | 否 |
| 24 | `r_elbow_y_joint` | 右臂 | 否 |
| 25 | `r_wrist_x_joint` | 右臂 | 否 |
| 26 | `r_wrist_y_joint` | 右臂 | 否 |
| 27 | `r_wrist_z_joint` | 右臂 | 否 |

因此配置中应显式定义：

```python
policy_controlled_joints = [
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
    "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
    "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
]
```

运行时根据 `self.dof_names` 生成：

```python
lower_dof_indices = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
upper_dof_indices = [0, 1, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
```

### 2.3 训练维度

保持 HOMIE 风格，只控制腿部 12 维：

```python
num_dofs = 28              # HomieRL Elf3 全部 active DOF
num_actions = 12           # policy 输出维度，也就是腿部 action 维度
num_one_step_observations = 2 * 28 + 10 + 12  # 78
num_actor_history = 6
num_observations = 78 * 6  # 468
num_one_step_privileged_obs = 78 + 3  # 81
num_critic_history = 1
num_privileged_obs = 81
```

这里需要特别注意 HOMIE 当前命名比较混乱：

- `cfg.env.num_dofs` 在 `BaseTask` 中会变成完整 DOF/action buffer 维度；
- `cfg.env.num_actions` 在 `LeggedRobot` 中被保存为 `self.num_lower_dof`，表示 policy 输出的腿部 action 维度。

Elf3 下应始终保持：

```python
cfg.env.num_dofs == 28
cfg.env.num_actions == 12
```

不要把二者都设成 12，也不要把二者都设成 28。

### 2.4 Checkpoint 兼容性

旧的 HomieRL Elf3 29-DOF checkpoint **不能直接加载**。固定 `waist_x_joint` 后，actor history 输入从 `480` 变为 `468`，estimator 的单步输入从 `80` 变为 `78`，对应网络层的参数 shape 已变化。需要重新训练 28-DOF 模型，不应将旧 checkpoint 视为可恢复训练的兼容输入。

---

## 3. 关键文件清单

### 3.1 训练配置与任务注册

- [HomieRL/legged_gym/legged_gym/envs/__init__.py](../HomieRL/legged_gym/legged_gym/envs/__init__.py)
  - 当前同时注册 `g1` 和 `elf3`，两个 task 使用各自的 config。

- [HomieRL/legged_gym/legged_gym/envs/g1/g1_29dof_config.py](../HomieRL/legged_gym/legged_gym/envs/g1/g1_29dof_config.py)
  - 作为 Elf3 config 的参考，但不要直接覆盖。
  - G1 的 default angles、PD key、asset names、obs dims、PPO symmetry 都不能直接复用。

- Elf3 task/config 文件已存在：

```text
HomieRL/legged_gym/legged_gym/envs/elf3/__init__.py
HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py
```

`elf3_29dof_config.py` 是已有历史文件名；其 HomieRL 训练合约中 `env.num_dofs` 现为 28，不应从文件名推断 active DOF 数量。

### 3.2 环境核心逻辑

- [HomieRL/legged_gym/legged_gym/envs/base/base_task.py](../HomieRL/legged_gym/legged_gym/envs/base/base_task.py)
  - 保留 `num_dofs` 作为 full active DOF buffer 宽度，`num_actions` 作为 policy 腿部 action 宽度。

- [HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py](../HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py)
  - 已按 `cfg.asset.policy_controlled_joints` 的 joint name 解析 `lower_dof_indices`，其补集作为 `upper_dof_indices`。
  - 启动时验证 policy joint 数量、索引唯一性，并要求资产 active DOF 数等于 `cfg.env.num_dofs`。
  - step、drive mode、upper-body target 和 lower-body reward 均使用显式 indices；body/link 名称由 asset config 提供。

### 3.3 PPO symmetry 与导出

- [HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py](../HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py)
  - Elf3 已通过 PPO config 提供 mirror indices/signs，`MirrorTransform` 按实际 actor/critic 单步宽度处理对称变换。
  - 未提供 mirror config 时保留 G1 硬编码 flip 作为回退；所有 symmetry transition、loss 和 flip 调用都受 `use_flip` gate 控制。

- [HomieRL/legged_gym/legged_gym/utils/helpers.py](../HomieRL/legged_gym/legged_gym/utils/helpers.py)
  - `PolicyExporterHIM` 已从 env config 接收 `num_one_step_observations`，不再硬编码 G1 的 `76`。

- [HomieRL/legged_gym/legged_gym/scripts/export_onnx.py](../HomieRL/legged_gym/legged_gym/scripts/export_onnx.py)
  - ONNX dummy input 已从 `env_cfg.env.num_observations` 推导；Elf3 宽度为 `78 * 6 = 468`。

### 3.4 BXI/Elf3 参考

- [bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/elf3.urdf](../bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/elf3.urdf)
  - BXI 源 URDF，保持原始 29 DOF。

- [bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/bxi_example_demo.py](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/bxi_example_demo.py)
  - 提供 Elf3 29 DOF joint order、nominal pose、PD gain、ROS2 `ActuatorCmds` 发布顺序。

- [bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/inference/amp.py](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/inference/amp.py)
  - 可参考 Elf3 policy 推理、action scale、default pose、joint order mapping。
  - 注意其中 no-arm/540D 路径更接近 “腰 + 腿 15 维”，不是本计划的 “腿 12 维”。

### 3.5 部署相关

- [MujocoDeploy/g1.yaml](../MujocoDeploy/g1.yaml)
- [MujocoDeploy/mujoco_deploy_g1.py](../MujocoDeploy/mujoco_deploy_g1.py)
- [HomieDeploy/g1_gym_deploy/envs/lcm_agent.py](../HomieDeploy/g1_gym_deploy/envs/lcm_agent.py)
- [HomieDeploy/unitree_sdk2/g1_control.cpp](../HomieDeploy/unitree_sdk2/g1_control.cpp)

这些都是 G1 专用，Elf3 部署应新增适配，不建议在第一阶段直接复用。

---

## 4. 实施阶段

本节保留迁移时的实施路径和前后对照。task/config、DOF 映射、config-driven mirror 和动态导出维度已落地；下文标记为“迁移前”的片段只是回归对照，不描述当前实现。

### 阶段 1：整理 Elf3 资产

#### 目标

让 HOMIE/Isaac Gym 能稳定加载 Elf3 URDF 和 mesh，同时不依赖外层 BXI 示例路径。

#### 操作

新增资源目录，例如：

```text
HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf
HomieRL/legged_gym/resources/robots/elf3_description/urdf/meshes/*.STL
```

来源：

```text
bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/elf3.urdf
bxi_rl_controller_ros2_example/resources/elf3_dof29_hand/urdf/meshes/*.STL
```

Elf3 URDF 中 mesh 使用相对路径：

```xml
./meshes/xxx.STL
```

因此复制时必须保持 `elf3.urdf` 与 `meshes/` 的相对关系。只在 HomieRL Isaac Gym 副本中将 `waist_x_joint` 从 revolute 改为 fixed，并保持 `origin rpy="0 0 0"`；不修改 BXI 源 URDF 或 `isaaclab_ext` 的 29-DOF 副本。

#### 足端 marker 问题

Elf3 URDF 没有 G1 那种 `left_foot` / `right_foot` / 多足底 marker。最接近足端的是：

```text
l_ankle_x_link
r_ankle_x_link
```

第一阶段建议：

```python
foot_name = "ankle_x_link"
left_foot_name = "l_ankle_x_link"
right_foot_name = "r_ankle_x_link"
```

同时暂时关闭或降低依赖多 foot marker 的奖励项，例如：

```python
feet_ground_parallel = 0.0
feet_parallel = 0.0
```

后续如果需要更精确的足底姿态奖励，再在复制后的 Elf3 URDF 中给每只脚增加 fixed marker link，例如前/中/后三个足底 marker，不要改原始 BXI 示例资产。

---

### 阶段 2：新增 Elf3 task 与 config

#### 目标

独立 `elf3` task 已注册，训练命令可使用：

```bash
python legged_gym/legged_gym/scripts/train.py --task elf3 --num_envs 4096 --headless --run_name elf3_homie
```

#### 已新增文件

```text
HomieRL/legged_gym/legged_gym/envs/elf3/__init__.py
HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py
```

#### 已完成 task 注册

[HomieRL/legged_gym/legged_gym/envs/__init__.py](../HomieRL/legged_gym/legged_gym/envs/__init__.py) 现已导入：

```python
from legged_gym.envs.elf3.elf3_29dof_config import Elf3RoughCfg, Elf3RoughCfgPPO
```

并注册：

```python
task_registry.register("elf3", LeggedRobot, Elf3RoughCfg(), Elf3RoughCfgPPO())
```

#### Elf3 config 核心内容

##### `init_state`

参考 BXI 示例 nominal pose：

```python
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
```

`init_state.pos` 和 `rewards.base_height_target` 需要通过 viewer 或 reset smoke test 调整，初始可先参考 G1 的 `0.75`，但最终应以 Elf3 站立时 `torso_link` 高度为准。

##### `control`

G1 的 `hip_yaw` / `hip_roll` / `hip_pitch` 不匹配 Elf3 命名。Elf3 应使用能匹配 `hip_y` / `hip_x` / `hip_z` 的 key，或更推荐改成 exact joint name map。

初始 PD 可参考 BXI 示例：

```python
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
```

注意当前 HOMIE 用 substring 匹配 gain：

```python
if dof_name in name:
```

因此 key 不要过短，避免误匹配。更稳妥的实现是新增 exact joint gain 字典。

##### `asset`

建议：

```python
class asset(LeggedRobotCfg.asset):
    file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/elf3_description/urdf/elf3.urdf"
    name = "elf3"

    foot_name = "ankle_x_link"
    left_foot_name = "l_ankle_x_link"
    right_foot_name = "r_ankle_x_link"

    penalize_contacts_on = ["hip", "knee"]
    terminate_after_contacts_on = ["torso"]

    upper_body_link = "torso_link"
    imu_link = "imu_link"

    left_hand_link = "l_wrist_z_link"
    right_hand_link = "r_wrist_z_link"

    policy_controlled_joints = [
        "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
        "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
        "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
        "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
    ]

    left_leg_joints = [
        "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
        "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
    ]
    right_leg_joints = [
        "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
        "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
    ]

    left_hip_joints = ["l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint"]
    right_hip_joints = ["r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint"]
    hip_pitch_joints = ["l_hip_y_joint", "r_hip_y_joint"]
    knee_joints = ["l_knee_y_joint", "r_knee_y_joint"]
    ankle_joints = ["l_ankle_y_joint", "l_ankle_x_joint", "r_ankle_y_joint", "r_ankle_x_joint"]

    knee_names = ["l_knee_y_link", "l_hip_y_link", "r_knee_y_link", "r_hip_y_link"]
```

`hip_pitch_joints` 是否对应 `hip_y` 需要通过 Elf3 坐标轴定义确认。这里先按命名和腿部屈伸直觉设置，后续以 viewer 和 reward 行为验证。

##### `env`

```python
class env(LeggedRobotCfg.env):
    num_envs = 4096
    num_actions = 12
    num_dofs = 28
    num_one_step_observations = 2 * num_dofs + 10 + num_actions  # 78
    num_one_step_privileged_obs = num_one_step_observations + 3  # 81
    num_actor_history = 6
    num_critic_history = 1
    num_observations = num_actor_history * num_one_step_observations  # 468
    num_privileged_obs = num_critic_history * num_one_step_privileged_obs  # 81
```

复制 G1 config 时顺手修正一个小问题：G1 文件里 `class env( LeggedRobotCfg.rewards )` 看起来是笔误，Elf3 应继承 `LeggedRobotCfg.env`。

##### `rewards`

当前 Elf3 URDF 没有 G1 那类足底多 marker link，因此先从 `l_ankle_x_link` / `r_ankle_x_link`
的 pose 生成虚拟 sole points，再用小权重打开足端姿态 shaping：

```python
use_virtual_sole_points = True
sole_length = 0.24
sole_width = 0.08
sole_center_offset = [0.03, 0.0, -0.041]

feet_ground_parallel = -0.05
feet_parallel = -0.075
```

注意：虚拟 sole points 只给 `feet_ground_parallel` / `feet_parallel` 使用，`feet_clearance`
和 `feet_max_height` 继续使用原始 ankle/foot link 高度，避免改变已有摆腿高度奖励。

其余奖励先保留 G1 大方向，但需要后续针对 Elf3 尺寸重新调：

- `base_height_target`
- `clearance_height_target`
- `least_feet_distance`
- `least_feet_distance_lateral`
- `most_feet_distance_lateral`
- `least_knee_distance_lateral`
- `most_knee_distance_lateral`

---

### 阶段 3：重构 `LeggedRobot` 的 DOF 映射

#### 目标

已把迁移前的 “lower DOF 是前缀切片” 改成 “lower DOF 是显式索引集合”。

#### 3.1 初始化 lower / upper indices

现有 `_init_dof_control_indices()` 在 `self.dof_names` 可用后按 config 生成 indices，逻辑等价于：

```python
self.lower_dof_indices = torch.tensor(
    [self.dof_names.index(name) for name in self.cfg.asset.policy_controlled_joints],
    dtype=torch.long,
    device=self.device,
)

all_indices = torch.arange(self.num_dof, dtype=torch.long, device=self.device)
mask = torch.ones(self.num_dof, dtype=torch.bool, device=self.device)
mask[self.lower_dof_indices] = False
self.upper_dof_indices = all_indices[mask]
```

实现同时保留 Python list 版本，用于 `dof_props` 这种 numpy 结构：

```python
self.lower_dof_indices_list = [self.dof_names.index(name) for name in self.cfg.asset.policy_controlled_joints]
self.upper_dof_indices_list = [i for i in range(self.num_dof) if i not in self.lower_dof_indices_list]
```

启动时使用 `ValueError` 做等价校验：

```python
assert len(self.lower_dof_indices_list) == self.num_lower_dof == 12
assert self.num_dof == self.cfg.env.num_dofs == 28
```

#### 3.2 修改 `step()`

迁移前逻辑类似：

```python
actions = torch.cat((actions, self.current_upper_actions), dim=-1)
self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
```

这假设 lower 是前 12 个。现有 Elf3 路径按显式 indices scatter：

```python
policy_actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
full_actions = torch.zeros(self.num_envs, self.num_actions, device=self.device)
full_actions[:, self.lower_dof_indices] = policy_actions
full_actions[:, self.upper_dof_indices] = self.current_upper_actions

self.policy_actions = policy_actions
self.actions = full_actions
```

注意这里 `self.num_actions` 在当前 HOMIE 中表示 full DOF 维度，即 `28`；`self.num_lower_dof` 表示 policy action 维度，即 `12`。

#### 3.3 修改 upper-body curriculum

迁移前逻辑使用：

```python
self.num_actions - self.num_lower_dof
self.action_min[:, self.num_lower_dof:]
self.action_max[:, self.num_lower_dof:]
```

现有 Elf3 路径使用 upper indices：

```python
num_upper_dof = len(self.upper_dof_indices_list)
rand_pos = torch.rand(self.num_envs, num_upper_dof, device=self.device) - 0.5
upper_action_min = self.action_min[:, self.upper_dof_indices]
upper_action_max = self.action_max[:, self.upper_dof_indices]
```

训练调参时仍可选择更保守的 upper-body 策略：

- 先固定 upper joints 到 default pose；
- smoke test 通过后再启用 upper randomization；
- 可单独控制腰部是否参与随机化，避免腰部过大扰动导致训练早期不稳定。

#### 3.4 修改 `_compute_torques()`

迁移前 M 控制返回：

```python
return torch.cat((torques[..., :self.num_lower_dof], self.joint_pos_target[..., self.num_lower_dof:]), dim=-1)
```

现有 HomieRL Elf3 按完整 28 active DOF 顺序返回控制量：

```python
control = self.joint_pos_target.clone()
control[:, self.lower_dof_indices] = torques[:, self.lower_dof_indices]
control[:, self.upper_dof_indices] = self.joint_pos_target[:, self.upper_dof_indices]
return control
```

同时已保留真实 lower torque：

```python
self.applied_torques = torch.zeros_like(torques)
self.applied_torques[:, self.lower_dof_indices] = torques[:, self.lower_dof_indices]
```

用于 reward 中区分真实 lower torque 和 upper position target，避免把上身 position target 当 torque。

#### 3.5 修改 DOF drive mode

迁移前代码：

```python
dof_props["driveMode"][12:].fill(gymapi.DOF_MODE_POS)
dof_props["stiffness"][12:] = [...]
dof_props["damping"][12:] = [...]
```

现有 Elf3 路径为：

```python
dof_props["driveMode"][self.upper_dof_indices_list].fill(gymapi.DOF_MODE_POS)
dof_props["stiffness"][self.upper_dof_indices_list] = upper_stiffness_values
dof_props["damping"][self.upper_dof_indices_list] = upper_damping_values
```

`upper_stiffness_values` / `upper_damping_values` 现按 joint name 从 config 生成，长度必须等于 16。

#### 3.6 修改观测中的 last action

迁移前单步 obs 拼接使用：

```python
self.actions[:, :12]
```

现已显式使用：

```python
self.policy_actions
```

或：

```python
self.actions[:, self.lower_dof_indices]
```

实现显式保存 `self.policy_actions`，避免依赖 full action buffer 中的语义。

单步 actor obs 保持：

```text
commands 4
base_ang_vel 3
projected_gravity 3
full dof pos error 28
full dof vel 28
last policy action 12
= 78
```

#### 3.7 修改 reward 中的 lower 切片

迁移前需要审查的前缀切片包括：

```python
self.torques[:, :self.num_lower_dof]
self.dof_vel[:, :self.num_lower_dof]
self.dof_pos[:, :self.num_lower_dof]
self.actions[:, :self.num_lower_dof]
```

现有 lower-body reward 路径使用：

```python
self.applied_torques[:, self.lower_dof_indices]
self.dof_vel[:, self.lower_dof_indices]
self.dof_pos[:, self.lower_dof_indices]
self.policy_actions
```

重点检查 reward：

- `torques`
- `dof_vel`
- `dof_vel_limits`
- `torque_limits`
- `joint_power`
- `joint_tracking_error`
- `action_vanish`
- `smoothness`

如果某个 reward 是有意惩罚全身，需要在代码中明确使用 full DOF，不要沿用旧的前缀切片。

---

### 阶段 4：配置化 body/link 名称

#### 目标

移除 G1 body 名称硬编码，避免 Elf3 直接创建环境失败。

迁移前 [HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py](../HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py) 中有：

```python
self.torso_body_index = self.body_names.index("torso_link")
self.left_hand_index = self.body_names.index("left_hand_palm_link")
self.right_hand_index = self.body_names.index("right_hand_palm_link")
```

Elf3 没有：

```text
left_hand_palm_link
right_hand_palm_link
```

现已改成 config-driven 查找：

```python
self.torso_body_index = self.body_names.index(self.cfg.asset.upper_body_link)
self.left_hand_index = self.body_names.index(self.cfg.asset.left_hand_link)
self.right_hand_index = self.body_names.index(self.cfg.asset.right_hand_link)
```

Elf3 config：

```python
left_hand_link = "l_wrist_z_link"
right_hand_link = "r_wrist_z_link"
```

进一步优化：如果 `randomize_payload_mass=False` 或 `hand_payload_mass_range` 不使用，可允许 hand link 为空并跳过 hand payload 逻辑：

```python
left_hand_link = None
right_hand_link = None
```

当前 Elf3 config 使用 `l_wrist_z_link` / `r_wrist_z_link`。

---

### 阶段 5：处理足端、膝盖、IMU 和接触索引

#### 目标

确保所有基于 body name 的 index 都能在 Elf3 资产中找到，且 reward 不产生 NaN。

#### Elf3 推荐配置

```python
foot_name = "ankle_x_link"
left_foot_name = "l_ankle_x_link"
right_foot_name = "r_ankle_x_link"

knee_names = [
    "l_knee_y_link",
    "l_hip_y_link",
    "r_knee_y_link",
    "r_hip_y_link",
]

upper_body_link = "torso_link"
imu_link = "imu_link"
```

#### 风险

G1 中足端可能有多个 foot marker，Elf3 每侧只有一个 ankle link。如果当前 reward 中对每只脚多个点做 `torch.var()`，单点情况下可能：

- 产生 NaN；
- reward 恒为 0；
- 失去足底姿态约束意义。

#### 第一阶段处理建议

在 Elf3 config 中关闭：

```python
feet_ground_parallel = 0.0
feet_parallel = 0.0
```

等训练能跑通后，再决定是否：

1. 给 Elf3 URDF 添加足底 marker；
2. 重写足底姿态 reward；
3. 只用 ankle link 接触和 feet clearance reward。

---

### 阶段 6：实现 config-driven symmetry/mirror

#### 目标

让 Elf3 使用自身的 joint/observation 布局做 symmetry，同时保留 G1 兼容路径并确保 `use_flip` 能完整关闭 symmetry。

#### 当前实现

Elf3 PPO config 开启 flip 并提供完整 mirror spec：

```python
use_flip = True
mirror = {
    "dof_mirror_indices": [...],
    "dof_mirror_signs": [...],
    "action_mirror_indices": [...],
    "action_mirror_signs": [...],
    "obs_mirror_signs": [...],
    "critic_tail_mirror_signs": [...],
}
```

[HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py](../HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py) 在存在 mirror spec 时构造 `MirrorTransform`，并从 actor-critic 读取单步 actor/critic 宽度和 history 长度。未提供 mirror spec 时，`flip_actor_obs()`、`flip_critic_obs()` 和 `flip_actions()` 回退到 G1 硬编码变换。

`transition_sym` 构造、flip 调用、symmetry storage 写入和 symmetry loss 都受 `use_flip` gate 控制；`use_flip=False` 时不进入任何 symmetry 路径。

#### 回归约束

- Elf3 mirror spec 必须与 28 DOF、12 action、78 actor obs 和 81 critic obs 布局一致；
- 对 actor obs、critic obs 和 action 做 double flip 应恢复原始值；
- `use_flip=False` 必须保持无 symmetry transition、storage 写入或 loss；
- 未提供 mirror spec 的 G1 任务必须保持原硬编码 flip 行为。

---

### 阶段 7：修正 policy export / ONNX 导出

#### 7.1 JIT exporter

[HomieRL/legged_gym/legged_gym/utils/helpers.py](../HomieRL/legged_gym/legged_gym/utils/helpers.py) 的 `export_policy_as_jit()` 要求传入 env config，并将 `env_cfg.env.num_one_step_observations` 传给 `PolicyExporterHIM`。`forward()` 现按该宽度取最后一步 observation：

```python
obs_history[:, -self.num_one_step_observations:]
```

回归验收不得重新引入 G1 单步宽度 `76` 硬编码。

#### 7.2 ONNX exporter

[HomieRL/legged_gym/legged_gym/scripts/export_onnx.py](../HomieRL/legged_gym/legged_gym/scripts/export_onnx.py) 现由 `make_dummy_input()` 从 task config 推导输入：

```python
dummy_input = torch.randn(1, env_cfg.env.num_observations, device="cpu")
```

Elf3 的推导结果是 468；回归验收不得重新引入 `76 * 6` 或其他 task-specific 宽度。

#### 7.3 导出验收

导出的 Elf3 policy 应满足：

```text
input shape  = [batch, 468]
output shape = [batch, 12]
```

---

### 阶段 8：MuJoCo 和 BXI ROS2 部署适配

#### 8.1 原则

训练跑通之前，不把部署作为第一验收目标。部署必须在训练导出稳定后单独做 Elf3 adapter。未来 MuJoCo 或硬件仿真模型首选在模型层将 `waist_x_joint` 物理固定为 0 rad，与 HomieRL Isaac Gym 训练资产保持相同的运动学约束。

如果必须保留 29-joint 模型或接口，仅删除 policy observation 中的腰 roll 状态并下发 0 rad target **不等价于物理 fixed joint**。adapter 必须显式选定 hold `kp`/`kd`、torque/position limits，持续观测实际 `waist_x_joint` 偏差，定义可接受容差，并在部署前验证该容差内的运动学和 IMU 行为与训练假设一致。

#### 8.2 MuJoCoDeploy

当前 [MujocoDeploy/g1.yaml](../MujocoDeploy/g1.yaml) 和 [MujocoDeploy/mujoco_deploy_g1.py](../MujocoDeploy/mujoco_deploy_g1.py) 是 G1 专用：

- G1 XML；
- `num_obs=456`；
- 12 个 G1 default angles；
- 控制 MuJoCo 前 12 个 joint；
- upper joints 固定到 0。

Elf3 应新增：

```text
MujocoDeploy/elf3.yaml
MujocoDeploy/mujoco_deploy_elf3.py
```

未来 adapter 的要求：

- `num_obs = 468`；
- 首选读取已将 `waist_x_joint` 物理固定在 0 rad 的 Elf3 XML；
- 根据 joint name 找 12 个腿部 joint id，不用连续前缀切片；
- policy 输入必须使用 HomieRL Isaac Gym 的 28-active-DOF 顺序；
- policy 输出 12 维后按 simulator joint name scatter，upper 16 active DOF 使用与训练一致的默认姿态或 upper target；
- 如果 MuJoCo XML 保留可动的 `waist_x_joint`，adapter 除了显式转换 28/29-joint observation/target 顺序，还必须配置 hold gains/limits，记录实际腰 roll 偏差，并通过事先定义的偏差容差和 IMU 回归验收。

#### 8.3 BXI ROS2 部署

BXI 示例 [bxi_example_demo.py](../bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/bxi_example_demo.py) 已经提供：

- 29 DOF `joint_name` 顺序；
- `joint_nominal_pos`；
- `joint_kp` / `joint_kd`；
- `ActuatorCmds` 发布逻辑；
- IMU 和 actuator state callback。

Elf3 HOMIE policy 部署应新增或扩展一个 adapter：

1. 从 29-joint BXI 状态中去掉 `waist_x_joint` 的位置和速度，按 HomieRL 28-active-DOF 顺序构造 policy 观测；同时将实际腰 roll 状态保留在独立的安全/验证通道中：

```text
commands 4
base_ang_vel 3
projected_gravity 3
active q - default_q 28
active dq 28
last policy action 12
history 6
=> 468
```

2. ONNX 输出 12 维腿部 action。

3. 将 12 维 action scatter 到 29 维 BXI command：

```python
leg_indices = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
q_des = default_joint_pos.copy()
q_des[leg_indices] = default_joint_pos[leg_indices] + action_scale * action
```

4. 在 BXI index 1 下发 0 rad `waist_x_joint` target，但不将该 target 视为 fixed-joint 等价保证。必须显式选定 hold `kp`/`kd` 和 limits，监测实际腰 roll 偏差，超过预先定义的容差时阻止验收或触发安全处理。其他腰部和手臂保持默认姿态，或使用与训练一致的 upper-body target。

5. `actuators_name`、`pos`、`vel`、`torque`、`kp`、`kd` 必须全部按 BXI `joint_name` 顺序发布。

#### 8.4 不要直接复用 G1 硬件部署

[HomieDeploy/g1_gym_deploy/](../HomieDeploy/g1_gym_deploy/) 和 [HomieDeploy/unitree_sdk2/g1_control.cpp](../HomieDeploy/unitree_sdk2/g1_control.cpp) 是 Unitree G1 专用：

- G1 joint enum；
- G1 29 motor 分段；
- G1 LCM；
- G1 SDK2；
- G1 观测维度 456/27 DOF；
- G1 前 12 腿部切片。

Elf3 应优先接 BXI ROS2 示例，而不是改 Unitree G1 控制器。

---

## 5. 详细验证计划

## 5.1 静态 URDF 验证

目标：确保 Elf3 asset 符合预期。

检查项：

- HomieRL Isaac Gym 训练资产的 active revolute joints 数量为 28；
- `waist_x_joint` 作为 fixed joint 存在，且 `origin rpy="0 0 0"` 将腰 roll 固定为 0 rad；
- active joint names 与 BXI 示例 `joint_name` 删除 `waist_x_joint` 后的顺序完全一致；
- `policy_controlled_joints` 都能在 URDF active joints 中找到；
- `policy_controlled_joints` 对应 HomieRL active indices 为 `[2..13]`；
- `torso_link`、`imu_link`、`l_ankle_x_link`、`r_ankle_x_link`、`l_wrist_z_link`、`r_wrist_z_link` 都存在；
- mesh 路径全部可解析。

可用脚本思路：

```bash
python - <<'PY'
import xml.etree.ElementTree as ET
from pathlib import Path
urdf = Path('HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf')
root = ET.parse(urdf).getroot()
joints = [j.get('name') for j in root.findall('joint') if j.get('type') != 'fixed']
print(len(joints))
print(joints)
PY
```

## 5.2 task/config 导入验证

目标：确认 `elf3` task 能通过 registry 找到。

检查项：

- `python -c` 能 import `Elf3RoughCfg`；
- `task_registry` 中存在 `elf3`；
- `env_cfg.env.num_dofs == 28`；
- `env_cfg.env.num_actions == 12`；
- `env_cfg.env.num_one_step_observations == 78`；
- `env_cfg.env.num_observations == 468`；
- `env_cfg.env.num_one_step_privileged_obs == 81`；
- `env_cfg.env.num_privileged_obs == 81`。

## 5.3 Isaac Gym 最小环境 smoke test

先用小规模环境：

```bash
cd HomieRL
python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 1 \
  --headless \
  --max_iterations 1
```

如果脚本没有 `--max_iterations`，可临时使用 debug 配置或短训练参数。

检查项：

- asset 加载成功；
- 所有 28 个 active joint 打印顺序正确；
- `lower_dof_indices == [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]`，正好对应 12 个腿关节；
- `upper_dof_indices == [0, 1, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]`，即腰 2 + 双臂 14；
- `obs.shape == (num_envs, 468)`；
- `privileged_obs.shape == (num_envs, 81)`；
- 无 `KeyError`；
- 无 `left_hand_palm_link` / `right_hand_palm_link` 查找失败；
- reward、obs、dof_pos、dof_vel 无 NaN/Inf。

## 5.4 action 映射验证

目标：确保 12 维 policy action 只控制腿。

方法：

- 构造 12 个 one-hot action；
- 每次只令一个 action 维度为非零；
- 检查 full target/torque 中只有对应腿部 joint 变化；
- waist 和 arms 不应被 policy action 直接改变。

验收：

```text
action[0]  -> l_hip_y_joint
action[1]  -> l_hip_x_joint
action[2]  -> l_hip_z_joint
action[3]  -> l_knee_y_joint
action[4]  -> l_ankle_y_joint
action[5]  -> l_ankle_x_joint
action[6]  -> r_hip_y_joint
action[7]  -> r_hip_x_joint
action[8]  -> r_hip_z_joint
action[9]  -> r_knee_y_joint
action[10] -> r_ankle_y_joint
action[11] -> r_ankle_x_joint
```

## 5.5 DOF drive mode 验证

检查项：

- lower 12 个腿关节使用 torque/effort 控制；
- upper 16 个腰/手臂关节使用 position target；
- upper stiffness/damping 数组长度为 16；
- full gain 数组长度为 28；
- 没有继续使用 G1 的 `[12:]` 硬编码和 15 长度上身 gain。

## 5.6 reward finite 验证

对每个 reward term 单独检查是否 finite。

重点检查：

- `feet_parallel`
- `feet_ground_parallel`
- `feet_clearance`
- `feet_distance_lateral`
- `knee_distance_lateral`
- `joint_power`
- `torques`
- `dof_vel_limits`
- `joint_tracking_error`
- `action_vanish`

如果 `feet_parallel` / `feet_ground_parallel` 因单足端 link 产生 NaN 或无意义，第一阶段保持 scale 为 0。

## 5.7 PPO 短训验证

使用小规模环境短训：

```bash
cd HomieRL
python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 64 \
  --headless \
  --run_name elf3_debug
```

检查项：

- `use_flip=False` 时没有调用 G1 flip；
- rollout storage 不写入 symmetry transition；
- loss 不出现 NaN；
- reward 有有限数值；
- episode reset 正常；
- 不会一启动就因为 torso contact 全部终止。

## 5.8 Viewer 行为验证

用少量环境打开 viewer：

```bash
cd HomieRL
python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --play_mode walk
```

`--command_stage` 必须与 checkpoint 的 `training_manifest.json` 一致；测试其他阶段
policy 时，需要同时替换阶段、run 名称和 checkpoint。

检查项：

- zero action 姿态合理；
- base height 合理；
- 腰和手臂没有剧烈抖动；
- 双脚接触位置合理；
- 小速度 command 下腿部动作方向合理。

## 5.9 导出验证

JIT：

```python
policy(torch.zeros(1, 468)) -> shape (1, 12)
```

ONNX：

```text
input shape:  [batch, 468]
output shape: [batch, 12]
```

并使用 `onnxruntime` 做一次空输入推理，确认无 shape mismatch。

## 5.10 G1 回归验证

因为会改 `LeggedRobot` 和 `him_ppo.py`，必须确认 G1 没被破坏：

- `--task g1` 仍能 import；
- G1 obs 仍是 456；
- G1 lower indices 可以默认为前 12 个，或 config 中显式声明；
- G1 的 symmetry 如果仍开启，应保持原行为；
- `g1` 的 play/train smoke test 不因 Elf3 改造崩溃。

## 5.11 BXI ROS2 部署 dry-run

硬件前必须先 dry-run：

- mock 29 维 q/dq/IMU；
- 删除 BXI `waist_x_joint` 状态后构造 HOMIE 468 维 actor obs；
- ONNX 输出 12 维 action；
- 按 BXI leg indices `[3..14]` scatter 到 29 维 `q_des`，并保持 `waist_x_joint` target 为 0 rad；
- `q_des`、`kp`、`kd` 全部按 BXI `joint_name` 顺序；
- 发布频率稳定，控制间隔远小于 BXI 保护阈值 100 ms；
- 先跑 BXI 仿真 launch，再考虑硬件 launch。

---

## 6. 主要风险与规避

### 风险 1：policy 控制错关节

原因：BXI 29-joint 源顺序的前 3 个 DOF 是腰，HomieRL 28-active-DOF 顺序的前 2 个 DOF 是腰，两者都不能用 `[:12]` 表示腿。

规避：

- 必须保持已实现的 `lower_dof_indices` joint-name 映射；
- 禁止在 Elf3 路径使用 `[:12]` 表示腿；
- 做 one-hot action 映射测试。

### 风险 2：G1 mirror 污染训练

原因：Elf3 依赖 config-driven `MirrorTransform`；如果 mirror spec 缺失却仍开启 `use_flip`，会回退到不适用 Elf3 的 G1 硬编码变换。

规避：

- 验证 Elf3 PPO config 始终提供完整 mirror spec；
- 训练日志和 double-flip 测试确认 Elf3 使用 `MirrorTransform`，不调用 `flip_g1_*`；
- 保留 `use_flip=False` 对所有 symmetry 路径的完整 gate。

### 风险 3：body/link 名称找不到

原因：Elf3 没有 `left_hand_palm_link` / `right_hand_palm_link`。

规避：

- 改为 config-driven；
- Elf3 使用 `l_wrist_z_link` / `r_wrist_z_link`；
- 或关闭 hand payload 逻辑。

### 风险 4：足端 reward NaN 或无意义

原因：Elf3 每侧没有多个 foot marker。

规避：

- 第一阶段关闭 `feet_parallel` / `feet_ground_parallel`；
- 后续添加 fixed foot marker 或重写 reward。

### 风险 5：upper position target 被当 torque 统计

原因：HOMIE `M` 控制模式返回 lower torque + upper position target 的混合张量。

规避：

- 新增 `applied_torques`；
- reward 中涉及 torque/power 的项只使用真实 lower torque，或明确处理 full-body。

### 风险 6：导出维度退化为 task-specific 常量

原因：当前 JIT exporter 从 task config 接收单步 observation 宽度，ONNX exporter 从 `env_cfg.env.num_observations` 推导 history 输入宽度。如果后续重新引入 `76` 或 `76 * 6` 这类 task-specific 常量，Elf3 导出会回归到 shape mismatch。

规避：

- 保持 exporter 从 task config 读取单步 obs 和 history obs；
- ONNX 输入验收必须是 468。

### 风险 7：训练和部署默认姿态不一致

原因：训练 default angles、MuJoCo default、BXI ROS2 nominal pose 分别维护。

规避：

- HomieRL 训练统一使用一份 28-active-DOF `default_joint_angles`；
- BXI 部署 adapter 从该顺序生成 29-joint `default_joint_pos`，并在 index 1 插入 `waist_x_joint = 0.0`；
- ONNX metadata 或配置文件记录 joint names/default pose/action scale。

### 风险 8：G1 回归被破坏

原因：`LeggedRobot` 是 G1/Elf3 共用 base class。

规避：

- 映射逻辑向后兼容：如果 config 没有 `policy_controlled_joints`，默认 lower indices 为 `range(num_lower_dof)`；
- G1 config 可显式声明 G1 lower joints；
- 做 G1 smoke test。

---

## 7. 已完成实施记录与剩余工作

### 7.1 已完成的历史实施顺序

以下资产、task/config、DOF 映射、symmetry 和动态导出工作已完成：

1. 写入迁移方案文档。
2. 新增 Elf3 资产目录，复制 `elf3.urdf` 与 `meshes/`。
3. 新增 `elf3_29dof_config.py` 和 task 注册。
4. 在 `LeggedRobot` 中实现 `lower_dof_indices` / `upper_dof_indices`。
5. 改 `step()`、upper curriculum、`_compute_torques()`、DOF drive mode。
6. 改 G1 body/link 硬编码为 config-driven。
7. 改 observation last action 和相关 noise vector。
8. 改 reward 中所有 lower 前缀切片。
9. 实现 `use_flip` gate 和 config-driven Elf3 `MirrorTransform`，保留 G1 fallback。
10. 使 JIT/ONNX exporter 从 task config 推导输入维度。

### 7.2 剩余验证与部署工作

以下项目按实际训练和部署进度执行或复核，不是尚未实现的基础代码清单：

1. 做 URDF 静态验证和 Isaac Gym 最小 smoke test。
2. 做 one-hot action 映射验证。
3. 小规模短训 `num_envs=64`。
4. Viewer 检查站立和步态。
5. 扩大训练规模。
6. 训练稳定后，再做 MuJoCo 和 BXI ROS2 部署 adapter。
7. 持续做 G1 回归测试，确认原任务未破坏。

---

## 8. 最小验收标准

第一版实现完成后，至少满足：

- `--task elf3` 可以创建环境；
- HomieRL Isaac Gym Elf3 active DOF 为 28；
- policy action 维度为 12；
- 单步 actor obs 为 78，actor history obs 为 468；
- 单步 critic obs 和 critic obs 均为 81；
- 12 维 action 只映射到 Elf3 双腿 12 个关节；
- waist 和 arms 不被 policy 直接控制；
- 无 `left_hand_palm_link` / `right_hand_palm_link` 崩溃；
- `use_flip=False` 时不执行任何 G1 mirror；
- JIT/ONNX 导出输入为 468，输出为 12；
- 小规模短训无 NaN；
- `g1` task 仍能正常导入和 smoke test。

---

## 9. 后续增强项

第一版跑通后，可继续做：

1. Elf3 `MirrorTransform` 在完整训练和部署流程中的 runtime 验证、`symmetry_scale` 调优和持续回归测试。
2. Elf3 足底 fixed marker 和更准确的 foot reward。
3. 腰部是否纳入 policy，从 12 维腿 policy 扩展到 15 维腰+腿 policy。
4. 上身 curriculum 分级：固定手臂、随机手臂、随机腰+手臂。
5. ONNX metadata：写入 joint names、default pose、action scale、kp/kd、leg indices。
6. BXI ROS2 专用 `HomieElf3Policy` adapter。
7. MuJoCo Elf3 sim2sim 验证脚本。
8. 自动化 shape/index 单元测试。

---

## 10. 一句话总结

Elf3 替换 HOMIE G1 的关键不是 URDF 路径，而是**解耦 G1 的 “前 12 个 DOF 是腿” 假设**。BXI 源模型和 ROS2 接口保持原始 29-joint 顺序，HomieRL Isaac Gym 训练资产固定 `waist_x_joint` 后使用 28-active-DOF 顺序；显式 `lower_dof_indices = [2..13]` 让 policy 只控制双腿 12 个关节。部署 adapter 必须在两种顺序之间显式删除/插入 0 rad 腰 roll 槽位，避免隐式错控关节。
