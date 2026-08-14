# ELF3 分阶段 Policy 推理适配设计

## 背景

ELF3 训练和独立评估会在创建环境前根据 `--command_stage` 调用
`apply_stage()`，因此环境配置、训练 manifest 和 checkpoint 所属阶段保持一致。
当前 `play.py` 虽然能够解析 `--command_stage`，但没有应用阶段配置，加载 H1～V3
checkpoint 时仍以默认 H0 配置创建环境，随后被 resume manifest 合约校验拒绝。

此外，`--height_start` 未指定时，`play.py` 固定使用全局
`base_height_target`。这个默认值不能表达各阶段的站立和行走高度，例如 H1 的
`walk_height` 为 `0.82 m`，H3 的 `walk_height` 为 `0.96 m`。

## 目标

- `play.py` 直接支持 H0～H4、V1～V3 各阶段 policy。
- 对启用 crouch/walk curriculum 的任务，推理时要求显式传入
  `--command_stage`。
- 在创建环境和加载 checkpoint 前应用选定阶段。
- 未显式传入 `--height_start` 时，自动使用该阶段的 `walk_height`。
- 保持 checkpoint manifest 的阶段一致性校验，阻止使用错误阶段配置推理。
- 不改变非课程任务原有的默认高度和推理行为。

## 非目标

- 不从 checkpoint 路径或 manifest 自动推断阶段。
- 不放宽旧 checkpoint 或阶段不匹配 checkpoint 的加载限制。
- 不新增速度命令行参数，也不改变当前 `play()` 的速度控制接口。
- 不修改训练课程、奖励、PPO 参数、observation、action 或网络结构。
- 不启动 GPU 推理或中断当前训练任务。

## 阶段解析与应用

`play()` 获取 `env_cfg` 后，先读取
`env_cfg.commands.crouch_walk_curriculum`：

1. 配置存在且 `enabled=True` 时，`--command_stage` 为必填参数。
2. 参数缺失时，在创建 Isaac Gym 环境前抛出包含
   `--command_stage is required` 的 `ValueError`。
3. 参数存在时调用 `apply_stage(curriculum_cfg, args.command_stage)`。
4. 未知阶段由现有 `resolve_stage()` 拒绝，不在 `play.py` 重复维护阶段名单。
5. 任务未启用该 curriculum 但传入 `--command_stage` 时，抛出明确错误，避免参数被静默忽略。

这套判断基于任务能力而不是硬编码任务名。当前覆盖 ELF3，未来启用同一 curriculum
结构的任务也会得到相同行为。

## 高度默认值

阶段应用必须发生在训练高度范围计算和轨迹校验之前。高度选择规则为：

- 课程任务且未传 `--height_start`：使用所选阶段的 `walk_height`。
- 显式传入 `--height_start`：继续使用用户值，允许测试非阶段默认高度的下蹲站起轨迹。
- 非课程任务且未传 `--height_start`：保持使用
  `env_cfg.rewards.base_height_target`。
- `--height_min` 的现有训练范围默认值和合法性校验保持不变。

例如 H3 policy 未指定 `--height_start` 时，轨迹会从 H3 的 `0.96 m` 开始并最终回到
`0.96 m`；显式指定 `--height_start 0.92` 时则仍从 `0.92 m` 开始。

## Manifest 一致性

`play.py` 继续通过 `task_registry.make_alg_runner()` 的 resume 路径加载 checkpoint。
阶段已经在环境创建前写入 curriculum 配置，因此现有
`validate_resume_contract()` 会用正确的当前阶段与来源 `training_manifest.json`
比较。

阶段匹配时正常加载；例如 H3 checkpoint 配合 `--command_stage H3`。阶段不匹配时
继续抛出 `Resume manifest stage does not match`，不自动改写参数或绕过校验。

## 推理流程

完整顺序为：

1. 读取任务环境和训练配置。
2. 校验并应用 `--command_stage`。
3. 计算训练高度范围，解析轨迹默认高度并校验轨迹。
4. 关闭推理期间的随机化，创建环境。
5. 按现有 resume 流程校验 manifest 并加载 policy。
6. 使用阶段默认高度或用户覆盖高度执行静止或下蹲站起轨迹。

关键约束是步骤 2 必须早于环境创建、manifest 构建和高度默认值解析。

## 测试与验证

测试应覆盖：

- 启用 curriculum 的任务未传 `--command_stage` 时被拒绝。
- H0～H4、V1～V3 均通过现有阶段解析器接受，无需在 `play.py` 重复枚举。
- `apply_stage()` 在 `task_registry.make_env()` 前执行。
- 未传 `--height_start` 时使用阶段 `walk_height`。
- 显式 `--height_start` 能覆盖阶段默认值。
- 非课程任务未传阶段时仍使用 `base_height_target`。
- 非课程任务误传 `--command_stage` 时不会被静默忽略。
- 阶段不匹配的 checkpoint 仍由 manifest 合约校验拒绝。

实现后运行 command curriculum、推理脚本和 ELF3 静态测试。由于当前可能有训练进程占用
GPU，本次验证只运行不创建 Isaac Gym 环境的 CPU/静态测试，不启动实际 policy 推理。

## 标准命令

以 H3 下蹲站起为例，修改后可直接运行：

```bash
python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --rl_device cuda:0 \
  --height_trajectory \
  --height_min 0.30 \
  --freeze_upper_body
```

省略 `--height_start` 后，H3 默认使用该阶段的 `walk_height`；更换 checkpoint 时，必须
同时把 `--command_stage` 改为该 checkpoint manifest 中记录的阶段。
