# ELF3 高位行走与原地下蹲课程设计

## 背景

ELF3 原训练范围为 `0.24～0.74 m`。将目标高度范围调整为
`0.25～1.0 m` 后，新策略在播放时只能轻微下蹲。现有日志和 checkpoint
响应分析表明，问题不是推理轨迹没有写入 observation，而是训练采样与 reward
允许策略通过长期保持高位、减少关节动作获得较高总收益。

当前高度和速度命令由同一个随机变量间接控制。约三分之二的训练环境将高度固定为
`base_height_target`，只有约三分之一随机高度。把 `base_height_target` 从
`0.74 m` 提高到 `1.0 m` 后，低位样本占比进一步下降。低位环境的速度命令为零，
又可以获得三项正向速度跟踪 reward，导致高度跟踪失败被总 reward 掩盖。

## 目标

- ELF3 在 `1.0 m` 目标高度下能够稳定站立、前后移动、横向移动和转向。
- ELF3 能够在零速度命令下覆盖 `0.30～1.0 m` 高度范围，并完成
  `1.0 → 0.30 → 1.0 m` 连续下蹲和恢复。
- 第一版不要求机器人在低位行走。
- 从旧策略 `Aug11_21-10-09_elf3_homie/model_15800.pt` 热启动，保留已学到的
  深蹲能力。
- 使用明确、可追溯的高度与速度双层 curriculum，并通过专项评估选择 checkpoint。
- 保持 actor observation 和 action 维度不变，兼容旧 checkpoint。

## 非目标

- 第一版不训练 `0.30 m` 以下高度；稳定后再单独评估是否扩展到 `0.25 m`。
- 不要求在下蹲过程或低位姿态中跟踪非零速度。
- 不在第一版中实现自动 curriculum 晋级或回退。
- 不修改机器人 URDF、关节限制、控制频率或网络结构。
- 不改变 G1 和其他任务的 command 语义。

## 方案选择

### 采用方案：互斥命令模式与人工双层 curriculum

训练样本显式划分为高位行走、高位静止、低位重点下蹲和全范围高度控制四种互斥模式。
先以小速度逐步提高可行走高度，再固定 `1.0 m` 逐步放宽速度。每一阶段使用独立 run，
通过专项评估人工选择最佳 checkpoint 并进入下一阶段。

该方案直接修复已确认的采样偏置，同时能分别观测高位行走和低位下蹲是否退化。

### 未采用方案：自动二维 curriculum

根据在线指标自动调整高度与速度的方式适合长期训练，但需要新增环境状态、晋级回退规则、
checkpoint 恢复语义和更复杂的测试。当前首要任务是验证新的训练分布是否能恢复深蹲并达到
`1.0 m` 行走，因此第一版不引入自动切换。

### 未采用方案：训练固定下蹲轨迹

直接在训练中生成下降、保持和上升轨迹与最终演示接近，但容易使策略依赖固定时序，且无法
首先验证静态高度映射。第一版训练静态目标高度，连续轨迹仅用于独立验收。

## 命令模式

环境新增内部 `command_mode` 张量，每个环境持有一个模式编号：

```python
WALK = 0
HIGH_STAND = 1
CROUCH_LOW = 2
CROUCH_FULL = 3
```

`command_mode` 只参与命令采样、reward 门控和日志聚合，不加入 actor 或 critic
observation。`num_observations=468`、`num_privileged_obs=81` 和 `num_actions=12`
保持不变。

每次 episode reset 和每次 command 重采样时，根据以下概率互斥选择模式：

| 模式 | 比例 | 高度命令 | 速度命令 |
|---|---:|---|---|
| `WALK` | 50% | 当前阶段行走高度 | 当前阶段速度范围 |
| `HIGH_STAND` | 10% | 当前阶段行走高度 | 全部为零 |
| `CROUCH_LOW` | 25% | 均匀采样 `[0.30, 0.45] m` | 全部为零 |
| `CROUCH_FULL` | 15% | 均匀采样 `[0.30, 当前阶段行走高度] m` | 全部为零 |

四种模式使用单个类别采样结果划分，禁止范围重叠。采样后记录实际模式比例，以便发现概率
配置或索引错误。command 保持时间继续使用 `4 s`。

## 双层 Curriculum

### 高度层

从旧 `0.74 m` 能力开始，以小速度逐步提高可行走高度：

| 阶段 | 行走高度 | x 速度 | y 速度 | yaw 速度 |
|---|---:|---:|---:|---:|
| `H0` | `0.74 m` | `[-0.20, 0.30]` | `[-0.10, 0.10]` | `[-0.20, 0.20]` |
| `H1` | `0.82 m` | `[-0.20, 0.30]` | `[-0.10, 0.10]` | `[-0.20, 0.20]` |
| `H2` | `0.90 m` | `[-0.20, 0.30]` | `[-0.10, 0.10]` | `[-0.20, 0.20]` |
| `H3` | `0.96 m` | `[-0.20, 0.30]` | `[-0.10, 0.10]` | `[-0.20, 0.20]` |
| `H4` | `1.00 m` | `[-0.20, 0.30]` | `[-0.10, 0.10]` | `[-0.20, 0.20]` |

所有高度阶段始终保留完整的原地下蹲样本。提高行走高度不得同步抬高下蹲下限。

### 速度层

`H4` 达标后固定行走高度为 `1.0 m`，逐步恢复完整速度范围：

| 阶段 | 行走高度 | x 速度 | y 速度 | yaw 速度 |
|---|---:|---:|---:|---:|
| `V1` | `1.00 m` | `[-0.40, 0.60]` | `[-0.20, 0.20]` | `[-0.40, 0.40]` |
| `V2` | `1.00 m` | `[-0.60, 0.90]` | `[-0.35, 0.35]` | `[-0.60, 0.60]` |
| `V3` | `1.00 m` | `[-0.80, 1.20]` | `[-0.50, 0.50]` | `[-0.80, 0.80]` |

阶段顺序固定为 `H0 → H1 → H2 → H3 → H4 → V1 → V2 → V3`。第一轮使用人工
晋级，每个阶段最多训练 `4000` iterations，但达到晋级条件后可以提前结束。

## Reward 设计

### 速度跟踪

`WALK` 和 `HIGH_STAND` 保留当前速度跟踪公式：

```text
exp(-velocity_error / tracking_sigma)
```

`CROUCH_LOW` 和 `CROUCH_FULL` 使用以零为上界的公式：

```text
exp(-velocity_error / tracking_sigma) - 1.0
```

下蹲环境保持静止时三项速度 reward 均为零，发生漂移时为负，避免零速度命令白拿
`tracking_x_vel + tracking_y_vel + tracking_ang_vel` 的全部正向奖励。三项 scale
第一版保持 `1.5`、`1.0`、`2.0`。

### 高度跟踪

误差形式保持不变：

```text
exp(-4 * abs(actual_height - command_height))
```

模式权重为：

```text
WALK / HIGH_STAND: 1.0
CROUCH_LOW / CROUCH_FULL: 2.0
```

全局 `tracking_base_height` scale 保持 `2.0`，因此高位模式最大高度 reward 为
`2.0`，下蹲模式最大高度 reward 为 `4.0`。第一轮不调整指数系数。

### 原固定高度门控

现有 reward 中的 `0.735` 和 `0.71` 来源于旧 `0.74 m` 站高，全部替换为模式门控：

| Reward | 生效模式 |
|---|---|
| `lin_vel_z` | `WALK`、`HIGH_STAND` |
| `deviation_hip_joint` | `WALK`、`HIGH_STAND` |
| `deviation_ankle_joint` | `WALK`、`HIGH_STAND` |
| `feet_clearance` | `WALK` |
| `feet_parallel` | `WALK`、`HIGH_STAND` |
| `stand_still` | `HIGH_STAND` |

脚间距和膝间距 reward 中由 `0.735` 控制的“最大间距”部分同样改为仅在
`WALK`、`HIGH_STAND` 生效；最小间距约束始终生效，防止下蹲时双脚或双膝过近。

关节限位、速度限位、扭矩限位、姿态、打滑、接触力和接触冲量 reward 在全部模式生效。
`deviation_knee_joint` 第一版保持现有公式，待分模式日志验证后再决定是否修改。

## 配置与命令行

ELF3 配置新增课程阶段表和固定采样参数：

```python
crouch_min_height = 0.30
crouch_focus_max_height = 0.45
mode_probabilities = [0.50, 0.10, 0.25, 0.15]
command_stage = "H0"
stage_presets = {...}
```

训练入口新增：

```text
--command_stage {H0,H1,H2,H3,H4,V1,V2,V3}
--warm_start
```

`--command_stage` 必须覆盖 ELF3 配置中的行走高度和速度范围。非法阶段应在创建仿真前
报错。其他任务使用该参数时应明确报错，避免静默忽略。

## Checkpoint 语义

### 跨阶段热启动

`--warm_start` 加载 actor、critic、estimator 和 policy noise 的模型参数，但不加载
PPO optimizer 与 estimator optimizer 状态。新 optimizer 使用当前配置初始化，
iteration 从零开始，并创建新的日志目录。

首次 `H0` 从以下 checkpoint 热启动：

```text
Aug11_21-10-09_elf3_homie/model_15800.pt
```

后续每个阶段从上一阶段通过专项评估选出的最佳 checkpoint 热启动。跨阶段清除 optimizer
动量，以免旧 reward 和命令分布的梯度历史影响新阶段。

### 同阶段断点恢复

同一阶段因进程退出而恢复时继续使用现有 `--resume`，完整加载模型、两个 optimizer 和
iteration。`--warm_start` 与 `--resume` 互斥，同时传入时必须报错。

`--warm_start` 或 `--resume` 都必须要求明确的 `--load_run` 和 `--checkpoint`，课程训练不
允许隐式加载“最新 run”，避免加载到错误阶段。

## 训练命令

首次 `H0` 示例：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 4096 \
  --headless \
  --command_stage H0 \
  --warm_start \
  --load_run Aug11_21-10-09_elf3_homie \
  --checkpoint 15800 \
  --run_name elf3_crouch_walk_H0 \
  --max_iterations 4000 \
  --rl_device cuda:0
```

后续阶段只替换 `--command_stage`、源 run、源 checkpoint 和新 `--run_name`。

## 训练日志

TensorBoard 增加以下按模式聚合指标：

```text
Metric/walk_height_mae
Metric/walk_x_velocity_mae
Metric/walk_y_velocity_mae
Metric/walk_yaw_velocity_mae
Metric/high_stand_height_mae
Metric/crouch_low_height_mae
Metric/crouch_full_height_mae
Metric/walk_fraction
Metric/high_stand_fraction
Metric/crouch_low_fraction
Metric/crouch_full_fraction
```

指标按当前 rollout 聚合，而不是等待 episode 结束，避免长 episode 导致反馈延迟。不存在
对应模式样本时跳过该标量，不写入 `NaN`。

每个新 run 保存 `training_manifest.json`，内容包括：

- 课程阶段及展开后的实际高度和速度范围。
- 四种模式的采样概率和 command 保持时间。
- 源 checkpoint 的绝对或相对标识。
- 随机种子、Git commit 和工作区是否存在未提交修改。
- reward scale、模式权重和评估阈值。

manifest 在训练开始前写入；同名文件存在且关键配置不一致时拒绝覆盖。

## 独立评估

新增 `evaluate_elf3_curriculum.py`。评估关闭 observation noise、push 和全部 domain
randomization，使用 `256` 个环境并输出 JSON。评估脚本显式设置 command mode 和 command，
不调用随机命令采样。

### 高位行走测试

- 在当前阶段行走高度运行 `10 s`。
- 每 `4 s` 重采样一次当前阶段速度。
- 存活率不低于 `95%`。
- 平均高度绝对误差不高于 `0.05 m`。
- x 速度平均绝对误差不高于 `max(0.10 m/s, x 命令跨度的 20%)`。
- y 速度平均绝对误差不高于 `max(0.08 m/s, y 命令跨度的 20%)`。
- yaw 平均绝对误差不高于 `max(0.12 rad/s, yaw 命令跨度的 20%)`。
- roll、pitch 的 RMS 均不高于 `0.12 rad`。

这里的“命令跨度”指当前阶段对应轴的 `max - min`，评估 JSON 同时写出换算后的实际阈值。

### 静态高度测试

- 分别测试 `0.30`、`0.35`、`0.45`、`0.60 m` 和当前阶段行走高度。
- 每个高度保持 `4 s`，统计最后 `1 s`。
- 平均高度绝对误差不高于 `0.05 m`。
- 高度绝对误差的 90% 分位不高于 `0.08 m`。
- `0.30～0.45 m` 测试环境存活率不低于 `90%`。

如果当前阶段行走高度等于列表中已有值，则只测试一次。

### 下蹲恢复测试

执行以下确定性轨迹：

```text
当前最高高度保持 1 s
4 s 下降到 0.30 m
低位保持 2 s
4 s 恢复当前最高高度
高位保持 2 s
```

验收条件：

- 完整轨迹存活率不低于 `90%`。
- 低位保持阶段平均高度绝对误差不高于 `0.06 m`。
- 恢复后最后 `2 s` 的平均高度绝对误差不高于 `0.05 m`。

### 晋级与模型选择

同一阶段必须连续三个保存间隔的 checkpoint 通过全部测试才允许晋级。默认每 `200`
iterations 保存并评估一次。

最佳 checkpoint 选择优先级：

1. 满足全部存活率门槛。
2. 高位速度跟踪误差最低。
3. 下蹲高度误差最低。
4. 总 reward 仅作辅助信息，不作为首要选择依据。

## 错误处理

- 模式概率必须非负且总和在数值容差内等于 `1.0`。
- `crouch_min_height` 不得高于 `crouch_focus_max_height` 或当前阶段行走高度。
- 阶段的速度范围必须为有限数，且下界不高于上界。
- 评估 checkpoint 的 observation/action 维度必须与当前环境一致。
- `--warm_start` 不得恢复 optimizer 或旧 iteration。
- `--resume` 的 manifest 阶段必须与 `--command_stage` 一致。
- 训练和评估检测到非有限 command、reward 或指标时立即报错，不继续写入 checkpoint。

## 测试范围

### 单元测试

- 四种模式采样互斥，比例在足够大样本下符合配置容差。
- 每种模式生成正确的高度和速度范围。
- 下蹲模式的速度 reward 最大为零，高位模式公式保持不变。
- 高度 reward 在下蹲模式使用两倍模式权重。
- 原 `0.735`、`0.71` 门控全部由正确模式替代。
- 非法阶段、概率、范围和互斥启动参数按预期报错。

### Checkpoint 测试

- `warm_start` 加载全部模型权重，但 optimizer 为新初始化状态且 iteration 为零。
- `resume` 保留现有完整恢复行为。
- 旧 `model_15800.pt` 与新环境维度兼容。

### 集成测试

- 小规模环境能够完成一次 command 重采样、rollout、reward 和日志聚合。
- 评估脚本能够为三类测试生成结构稳定的 JSON 和明确的 `PASS/FAIL`。
- manifest 能准确记录展开后的课程参数，且不覆盖不一致配置。

## 实施边界与训练安全

- 实现期间不停止或修改当前正在运行的 Aug12 训练进程。
- 新逻辑完成验证前不覆盖旧 run 和 checkpoint。
- 每个课程阶段使用唯一 `run_name`，并在进入下一阶段前保存评估 JSON。
- 第一轮保持现有 domain randomization、上半身动作课程、PPO 超参数和网络结构不变，
  避免同时引入无法归因的训练变量。

## 验收标准

- 四类命令按配置互斥采样，实际比例可在 TensorBoard 中核验。
- 旧 `model_15800.pt` 能以 `warm_start` 方式启动 `H0`，且不继承 optimizer 动量。
- `H0～V3` 的参数由显式阶段选择，不依赖手工修改源代码。
- 全部固定高度 reward 门控均转换为模式门控。
- 独立评估能够阻止“总 reward 较高但忽略低高度”的 checkpoint 晋级。
- 最终 `V3` checkpoint 同时通过 `1.0 m` 完整速度范围行走和
  `1.0 → 0.30 → 1.0 m` 原地下蹲恢复测试。
