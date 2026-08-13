# ELF3 行走优先课程稳定化设计

## 背景

当前 `H0` 从旧策略 `Aug11_21-10-09_elf3_homie/model_15800.pt` 执行
`warm_start` 后，约第 20 个 iteration 的平均 episode 长度达到 `989 steps`，证明
`0.74 m` 行走高度和当前环境本身可用。但后续 PPO 更新使 policy noise std 从约
`0.52` 增长到约 `0.71`，低位模式大量提前终止，平均 episode 长度降至约
`300～400 steps`。

用户的首要目标是机器人最终能够在 `1.0 m` 高度稳定行走移动，下蹲能力不作为硬性要求。
因此需要减少低位样本对策略更新的主导程度，并降低 `warm_start` 后的更新强度和熵驱动，
优先保护旧策略已有的行走稳定性。

## 目标

- 以旧 `model_15800.pt` 为唯一首阶段起点，避免继承当前退化 run。
- 保持 `H0 → H1 → H2 → H3 → H4 → V1 → V2 → V3` 的高度、速度阶段定义。
- 将训练分布调整为以高位行走和高位静止为主，少量保留下蹲样本防止能力完全遗忘。
- 限制 PPO 更新强度，避免 policy noise std 再次快速增长。
- 每 `200 iterations` 检查一次训练和独立评估结果，不再默认每阶段训练满
  `4000 iterations`。
- 高位行走指标决定是否晋级；下蹲指标只记录和比较，不阻塞晋级。

## 非目标

- 不要求本轮课程恢复 `0.30 m` 深蹲能力。
- 不新增 policy noise std 的硬裁剪逻辑。
- 不修改 observation、action、网络结构、URDF、控制频率和关节限制。
- 不实现自动停止训练或自动切换阶段。
- 不修改现有高度和速度阶段数值。

## 训练分布

四种互斥命令模式调整为：

| 模式 | 采样概率 | 用途 |
|---|---:|---|
| `WALK` | 80% | 当前阶段高度下跟踪速度命令 |
| `HIGH_STAND` | 15% | 当前阶段高度下稳定静止 |
| `CROUCH_LOW` | 3% | 少量保留 `[0.30, 0.45] m` 低位样本 |
| `CROUCH_FULL` | 2% | 少量保留 `[0.30, walk_height] m` 全范围样本 |

配置写为：

```python
mode_probabilities = [0.80, 0.15, 0.03, 0.02]
```

命令构造、四种模式语义和 `4 s` 重采样周期保持不变。由于不同模式的 episode
存活时间不同，TensorBoard 中的 rollout 驻留比例不要求严格等于采样概率；若低位模式
继续快速死亡，其驻留比例仍可能低于 `5%`，但不再显著主导 PPO batch。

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
选择满足门槛且高位行走指标最好的 checkpoint。达到晋级门槛后可以不再继续该阶段。

若 `model_200.pt` 已明显退化，则停止该 run，回到该阶段的来源 checkpoint 调整参数，
不等待训练自动恢复，也不使用退化 checkpoint 进入下一阶段。

## 晋级与停止标准

高位行走是硬门槛：

- 独立评估 `walk_survival >= 0.95`。
- `walk_height_mae <= 0.05 m`。
- roll 和 pitch 的 RMS 均不超过 `0.12 rad`。
- x、y 和 yaw 跟踪误差满足现有阶段相关阈值。
- 训练日志的 `Train/mean_episode_length` 在最近检查窗口内不低于 `900 steps`。
- `Policy/mean_noise_std <= 0.55`。

下蹲评估继续输出静态高度、低位生存和恢复指标，但这些指标不参与 `H0～V3` 晋级判定。
这使课程选择与“`1.0 m` 行走优先、下蹲不强求”的产品目标一致。

出现以下任一情况时停止当前 run，并保留日志诊断：

- 到 `200 iterations` 时平均 episode 长度持续低于 `800 steps`。
- policy noise std 超过 `0.60`。
- `WALK` 驻留比例明显偏离 80%，且偏移由提前终止导致。
- 连续两个 checkpoint 的独立行走评估均比阶段来源 checkpoint 更差。

## 配置、Manifest 与评估改动

实现仅涉及以下边界：

1. ELF3 课程配置中的 `mode_probabilities`。
2. ELF3 PPO 配置中的 `learning_rate`、`schedule` 和 `entropy_coef`。
3. `training_manifest.json` 增加实际 PPO 稳定化参数，确保 run 可追溯。
4. 独立评估结果区分“行走晋级结果”和“下蹲诊断结果”，行走晋级不再被下蹲门槛否决。
5. 训练说明改为每阶段最多 `800 iterations`、每 `200 iterations` 评估。

同阶段 `--resume` 必须通过 manifest 合约校验。跨阶段仍使用 `--warm_start`，从上一阶段
选出的最佳 checkpoint 开始，并创建新 run。

## 测试与验证

静态测试应验证：

- 模式概率精确为 `[0.80, 0.15, 0.03, 0.02]` 且总和为 1。
- 随机采样的统计分布与新概率一致。
- ELF3 PPO 参数为固定 `1e-4` 和 `entropy_coef=0.001`。
- manifest 记录这三个 PPO 参数并参与同阶段恢复校验。
- 评估逻辑在行走达标、下蹲未达标时允许晋级，同时仍完整报告下蹲结果。

完成实现后运行相关课程、manifest、评估和 ELF3 静态测试。训练验证使用新的 `H0` run，
重点比较 iteration `0/200/400` 的 episode 长度、policy std 和独立行走评估结果。

