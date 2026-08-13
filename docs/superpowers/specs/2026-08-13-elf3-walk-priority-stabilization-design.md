# ELF3 下蹲与高位行走双能力稳定化设计

## 背景

当前 `H0` 从旧策略 `Aug11_21-10-09_elf3_homie/model_15800.pt` 执行
`warm_start` 后，约第 20 个 iteration 的平均 episode 长度达到 `989 steps`，证明
`0.74 m` 行走高度和当前环境本身可用。但后续 PPO 更新使 policy noise std 从约
`0.52` 增长到约 `0.71`，低位模式大量提前终止，平均 episode 长度降至约
`300～400 steps`。

最终目标是同时保留 `1.0 → 0.30 → 1.0 m` 下蹲恢复能力，并让机器人能够在
`1.0 m` 高度稳定站立和行走。因此需要适度降低低位样本比例以减轻训练失稳，但不能将
下蹲降为非关键任务；同时降低 `warm_start` 后的更新强度和熵驱动，保护旧策略已有能力。

## 目标

- 以旧 `model_15800.pt` 为唯一首阶段起点，避免继承当前退化 run。
- 保持 `H0 → H1 → H2 → H3 → H4 → V1 → V2 → V3` 的高度、速度阶段定义。
- 将训练分布调整为高位任务占 75%、下蹲任务占 25%，同时学习两类能力。
- 限制 PPO 更新强度，避免 policy noise std 再次快速增长。
- 每 `200 iterations` 检查一次训练和独立评估结果，不再默认每阶段训练满
  `4000 iterations`。
- 高位行走、静态下蹲和完整下蹲恢复均为晋级硬门槛。

## 非目标

- 不要求机器人在低位姿态跟踪非零速度。
- 不新增 policy noise std 的硬裁剪逻辑。
- 不修改 observation、action、网络结构、URDF、控制频率和关节限制。
- 不实现自动停止训练或自动切换阶段。
- 不修改现有高度和速度阶段数值。

## 训练分布

四种互斥命令模式调整为：

| 模式 | 采样概率 | 用途 |
|---|---:|---|
| `WALK` | 60% | 当前阶段高度下跟踪速度命令 |
| `HIGH_STAND` | 15% | 当前阶段高度下稳定静止 |
| `CROUCH_LOW` | 15% | 重点保持 `[0.30, 0.45] m` 低位能力 |
| `CROUCH_FULL` | 10% | 保持 `[0.30, walk_height] m` 全范围能力 |

配置写为：

```python
mode_probabilities = [0.60, 0.15, 0.15, 0.10]
```

命令构造、四种模式语义和 `4 s` 重采样周期保持不变。下蹲总比例由旧方案的 40% 降至
25%，用于减轻低位失败对 PPO batch 的主导，同时保留足够的低位和全范围样本。由于不同
模式的 episode 存活时间不同，TensorBoard 中的 rollout 驻留比例不要求严格等于采样概率；
若 `CROUCH_LOW` 驻留比例显著低于 15%，仍应视为低位提前终止信号。

## PPO 稳定化参数

仅在 ELF3 PPO 配置中覆盖以下参数：

```python
learning_rate = 1e-4
schedule = "fixed"
entropy_coef = 0.001
```

选择固定 `1e-4` 是为了避免 adaptive schedule 在新 reward 分布下把学习率反复提高到
`1e-3` 量级。`entropy_coef=0.001` 保留弱探索，但仅为当前 `0.01` 的十分之一，以减少
policy std 被持续推高的速度。

`warm_start` 继续加载 actor、critic、estimator 和 policy std，不加载 optimizer 状态。
首阶段初始 policy std 应接近来源 checkpoint 的 `0.50`。本设计不修改 `std` 参数初值，
也不在 PPO 中增加上下限裁剪。

## 训练与 Checkpoint 选择

首次 `H0` 必须重新从以下 checkpoint 开始：

```text
Aug11_21-10-09_elf3_homie/model_15800.pt
```

当前退化 run `Aug13_16-20-26_elf3_crouch_walk_H0` 只保留用于诊断，不作为任何阶段的
训练来源。

每个阶段先训练最多 `800 iterations`，runner 每 `200 iterations` 保存 checkpoint。
在 `model_200.pt`、`model_400.pt`、`model_600.pt` 和 `model_800.pt` 上执行独立评估，
选择满足全部门槛且综合表现最好的 checkpoint。达到晋级门槛后可以不再继续该阶段。

若 `model_200.pt` 已明显退化，则停止该 run，回到该阶段的来源 checkpoint 调整参数，
不等待训练自动恢复，也不使用退化 checkpoint 进入下一阶段。

## 晋级与停止标准

高位行走硬门槛：

- 独立评估 `walk_survival >= 0.95`。
- `walk_height_mae <= 0.05 m`。
- roll 和 pitch 的 RMS 均不超过 `0.12 rad`。
- x、y 和 yaw 跟踪误差满足现有阶段相关阈值。
- 训练日志的 `Train/mean_episode_length` 在最近检查窗口内不低于 `900 steps`。
- `Policy/mean_noise_std <= 0.55`。

下蹲与恢复硬门槛：

- 静态高度平均绝对误差不超过 `0.05 m`，90% 分位不超过 `0.08 m`。
- `0.30～0.45 m` 静态低位存活率不低于 90%。
- `1.0 → 0.30 → 1.0 m` 恢复轨迹存活率不低于 90%。
- 轨迹低位阶段高度 MAE 不超过 `0.06 m`。
- 恢复后最终高度 MAE 不超过 `0.05 m`。

同一阶段最近连续三个 checkpoint 必须通过高位行走、静态下蹲和完整恢复的全部测试才允许
晋级。下蹲失败不能被高位行走表现抵消。

出现以下任一情况时停止当前 run，并保留日志诊断：

- 到 `200 iterations` 时平均 episode 长度持续低于 `800 steps`。
- policy noise std 超过 `0.60`。
- `WALK` 或任一下蹲模式的驻留比例明显偏离配置，且偏移由提前终止导致。
- 连续两个 checkpoint 的行走或下蹲恢复评估均比阶段来源 checkpoint 更差。

## 配置、Manifest 与评估改动

实现仅涉及以下边界：

1. ELF3 课程配置中的 `mode_probabilities`。
2. ELF3 PPO 配置中的 `learning_rate`、`schedule` 和 `entropy_coef`。
3. `training_manifest.json` 增加实际 PPO 稳定化参数，确保 run 可追溯。
4. 保持独立评估的完整三套硬门槛，不增加行走单独晋级字段。
5. 训练说明改为每阶段最多 `800 iterations`、每 `200 iterations` 评估。

同阶段 `--resume` 必须通过 manifest 合约校验。跨阶段仍使用 `--warm_start`，从上一阶段
选出的最佳 checkpoint 开始，并创建新 run。

## 测试与验证

静态测试应验证：

- 模式概率精确为 `[0.60, 0.15, 0.15, 0.10]` 且总和为 1。
- 随机采样的统计分布与新概率一致。
- ELF3 PPO 参数为固定 `1e-4` 和 `entropy_coef=0.001`。
- manifest 记录这三个 PPO 参数并参与同阶段恢复校验。
- 评估逻辑在行走达标但下蹲未达标时拒绝晋级，并报告稳定的失败项。

完成实现后运行相关课程、manifest、评估和 ELF3 静态测试。训练验证使用新的 `H0` run，
重点比较 iteration `0/200/400` 的 episode 长度、policy std，以及 walk、static、recovery
三套独立评估结果。
