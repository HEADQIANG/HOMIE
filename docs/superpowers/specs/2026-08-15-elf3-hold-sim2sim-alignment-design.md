# ELF3 Hold 模式 Sim2Sim 对齐设计

## 背景

HomieRL 当前使用的 ELF3 训练 URDF 与 BXI Homie MuJoCo 模型在关节拓扑之外还存在质量、质心、惯量、碰撞体、armature 和部分力矩限制差异。现有训练模型固定 `waist_x_joint`，而目标部署模式选择 BXI 的 `elf3_homie_29dof.xml`，该模式保留腰 roll 自由度并通过独立 PD 控制保持在 0 rad。

本次改造以新策略从头训练为前提。旧 checkpoint、旧 ONNX 和旧部署 contract 继续保留，不作为新模型的热启动来源。

## 目标

1. 以 BXI `elf3_homie_29dof.xml` 为唯一权威物理模型，生成并校验 Isaac Gym 使用的训练 URDF。
2. 在训练和部署中统一 `waist_x_joint` 的物理自由度和 hold 控制器。
3. policy 观察 29 个关节的位置与速度，但仅输出 12 个腿部关节 action。
4. 保持现有 H0-H3 高度 curriculum、奖励定义、12 维腿部 action 和蹲起模式采样目标不变。
5. 通过独立的物理 curriculum 和能力门禁，避免以牺牲站立、行走或蹲起能力换取模型一致性。

## 非目标

- 不保证 Isaac Gym 与 MuJoCo 的接触求解结果逐帧一致。
- 不复用旧 checkpoint 继续训练。
- 不修改现有 H0-H3 的速度范围、高度目标、奖励权重或模式概率。
- 不用可视 mesh 的文件一致性作为物理一致性的判据。

## 权威模型与同步方向

BXI `elf3_homie_29dof.xml` 是质量、质心、惯量、关节拓扑、关节限位、armature、力矩限制和碰撞形状的权威源。训练 URDF 是该 XML 在 Isaac Gym 中的等价表达，不再独立维护同一组数值。

同步关系如下：

```text
BXI elf3_homie_29dof.xml
        -> 同步/校验工具
        -> HomieRL ELF3 训练 URDF 与训练配置
        -> Isaac Gym 训练与能力评估
        -> BXI hold MuJoCo 最终验收
```

同步工具必须以结构化 XML 解析实现，不依赖文本替换。CI 测试负责阻止 XML 与 URDF 再次漂移。

## 模型设计

### 关节与刚体

- `waist_x_joint` 改为 revolute，轴、范围和 effort 与 hold XML 一致。
- 训练资产包含 29 个活动关节，顺序与 hold XML 一致。
- XML 中不存在的固定传感器 body 不进入训练动力学树。
- 训练 IMU 参考使用 `torso_link`，与 XML 中 `imu_in_torso` 位于 torso 原点的语义一致。
- XML 中每个动态 body 的质量、质心和完整惯量张量转换到 URDF link frame。
- 训练时禁止 PhysX 根据碰撞体无条件重新估算已导入的惯量。

### 碰撞模型

- 使用 URDF 支持的 sphere、box 和 cylinder 表达 XML 的简化碰撞体。
- 对 XML capsule，使用 URDF cylinder 并依赖 Isaac Gym 的 `replace_cylinder_with_capsule` 转换；转换测试校验半径、轴向、中心和有效长度。
- 脚底、躯干、头部及各肢体碰撞体尽可能与 XML 一一对应。
- 可视 mesh 保留，仅用于渲染，设置为非碰撞几何。
- 对两个引擎无法严格等价的接触参数，在设计文档和测试输出中显式记录容差，不伪装成精确一致。

### 质量随机化与惯量

当前训练代码使用 `recomputeInertia=True`，会使 PhysX 按碰撞体重新估算惯量，从而覆盖权威 XML 惯量。改造后：

- nominal 环境直接使用由 XML 转换得到的惯量。
- link 质量按比例随机化时，惯量按相同比例缩放。
- payload 变化时按新旧质量比缩放对应 body 惯量。
- 质心随机化只改变质心，不触发碰撞几何惯量重算。
- 最终调用保留显式设置的惯量，不启用自动重算。

## 控制设计

policy 仍只控制 12 个腿部关节。其余关节使用位置保持控制，其中 `waist_x_joint` 使用部署同值：

| 参数 | 数值 |
|---|---:|
| target | 0 rad |
| kp | 500 Nm/rad |
| kd | 3 Nms/rad |
| effort limit | 100 Nm |

训练侧通过独立的 upper-body position drive 执行 hold；部署侧由 BXI adapter 插入同样的命令。policy 不输出腰 roll action，防止策略依赖部署 adapter 无法保证的主动腰 roll 控制。

## Observation 与部署 Contract

### 训练接口

- policy action 保持 12 维。
- observation joint 从 28 个增加为 29 个，包含 `waist_x_joint` 的 position 和 velocity。
- 单步 observation 从 78 维增加为 80 维。
- 历史 observation 总维度由 `num_actor_history * num_one_step_observations` 自动计算，导出工具不得硬编码。

### Contract 字段

新版本 contract 至少包含：

- `observation_joint_names`：29 个关节，包含 `waist_x_joint`。
- `command_joint_names`：28 个策略目标关节，不包含 `waist_x_joint`。
- `policy_joint_names`：12 个腿部 action 关节。
- `waist_hold`：target、kp、kd 和 effort limit。
- observation 维度、历史长度、action scale、默认关节角和 normalization 参数。

旧 contract 继续按旧版本加载。新 policy 使用新文件名，不覆盖旧 ONNX/JSON。

### BXI Adapter

- 按关节名称重排状态，禁止依赖输入数组下标。
- hold 模式读取真实 `waist_x_joint` position 和 velocity 并加入 policy observation。
- policy 推理后独立插入腰 roll hold 命令。
- fixed 兼容模式合成腰 roll position=0、velocity=0，但新策略的主要验收模式为 hold。
- contract 版本、名称集合、顺序或输入维度不一致时拒绝启动，不进行静默 reshape 或缺省填充，fixed 模式定义的腰 roll 零状态除外。

## 双层 Curriculum

命令能力继续使用现有 H0-H3 curriculum。新增与其正交的物理 curriculum：

### P0：Nominal 能力恢复

- 使用以 hold XML 为中心的 nominal dynamics。
- 关闭或显著收窄质量、惯量、摩擦、PD 和延迟随机化。
- 目标是先学习站立、1.0 m 行走和完整蹲起。

### P1：中等鲁棒性

- 逐步加入质量、惯量、摩擦、PD、延迟和外部扰动。
- 每次扩大范围前执行固定能力评估，失败则保持当前范围继续训练。

### P2：完整随机化

- 恢复目标 domain randomization 范围。
- nominal 中心始终是 hold XML，不在阶段间切换权威模型。
- 同时在 nominal 和随机环境中评估，防止鲁棒性训练破坏基础能力。

## 阶段门禁与最终验收

奖励绝对值仅用于监控，不直接决定阶段切换。门禁使用任务级指标：

### P0 到 P1

- 连续 5 次 nominal Isaac Gym 评估均完成 20 秒。
- 1.0 m 高度下跟踪 0.15 m/s 行走命令。
- 完成一次 1.0 m -> 0.30 m -> 1.0 m 蹲起。
- 腰 roll 峰值不超过 0.10 rad，RMS 不超过 0.05 rad。

### P1 到 P2

- 至少 100 个中等随机环境中成功率达到 90%。
- 同时满足行走、蹲起和腰 roll 限值，不能只以存活率通过。

### 训练完成

- Isaac Gym 完整随机环境成功率达到 95%。
- BXI `elf3_homie_29dof.xml` 中完成 20 秒 1.0 m 高度、0.15 m/s 行走。
- BXI MuJoCo 中完成 1.0 m -> 0.30 m -> 1.0 m 蹲起。
- BXI MuJoCo 中腰 roll 峰值和 RMS 满足相同限值。

## 测试策略

### 静态模型测试

- XML 与 URDF 的 active joint 名称、顺序、parent/child、origin、axis 和 range 一致。
- body 质量、质心和惯量在数值容差内一致。
- joint effort、armature 和腰 roll hold 参数一致。
- collision 类型、位置、旋转和尺寸按转换规则一致。
- 同步工具 `--check` 在模型漂移时返回非零状态。

### 训练代码测试

- 环境声明 29 DOF、12 action 和 80 维单步 observation。
- observation 中腰 roll position/velocity 的位置固定且有名称契约。
- 腰 roll 不进入 policy action，但使用 500/3/0 hold。
- 质量随机化按比例缩放惯量，且不调用自动惯量重算。
- H0-H3 命令 curriculum 和奖励配置保持不变。

### 导出与部署测试

- ONNX 输入维度、history 和 contract 一致。
- adapter 能重排任意合法顺序的 29 关节消息。
- hold 使用真实腰 roll 状态，fixed 合成零状态。
- 29 关节观测与 28 关节命令名称不会混用。
- 非法 contract、缺失关节、重复关节或非有限状态会明确失败。

### 集成测试

- MuJoCo 能加载 fixed 与 hold XML；新 policy 重点验证 hold。
- 自动评估实现 P0、P1、P2 门禁和最终能力报告。
- 报告同时记录生存、速度误差、高度误差、蹲起完成情况和腰 roll 指标。

## 风险与控制

- PhysX 和 MuJoCo 的 capsule、摩擦组合及接触求解无法完全相同：通过形状转换测试、参数随机化和 MuJoCo 最终验收控制。
- 29 关节 observation 会改变网络输入，旧 checkpoint 不能直接加载：新 run 从头训练，旧产物保留。
- 物理随机化过早会导致奖励和生存时间下降：通过 P0/P1/P2 能力门禁逐步启用。
- hold PD 在两个引擎中的离散实现不同：统一 50 Hz policy/command 周期，记录腰 roll 峰值和 RMS，并在允许范围内随机化 PD 与延迟。
- 模型再次漂移：同步工具和静态一致性测试作为提交门禁。

## 交付结果

1. 与 BXI hold XML 对齐的 HomieRL 训练 URDF 和配置。
2. XML/URDF 同步及一致性检查工具。
3. 29 关节 observation、12 action 的训练实现。
4. 新版本 ONNX contract 与兼容的新旧 BXI adapter。
5. P0/P1/P2 物理 curriculum 和能力门禁。
6. 静态、训练、导出、部署和 MuJoCo 集成测试。
7. 新训练与评估命令文档。
