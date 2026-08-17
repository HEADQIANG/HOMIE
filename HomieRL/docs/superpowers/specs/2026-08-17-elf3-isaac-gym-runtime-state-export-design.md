# ELF3 Isaac Gym 运行时状态导出设计

## 背景

ELF3 当前能够从 URDF 加载刚体属性，并在环境创建时执行质量与质心随机化。刚体属性最终通过 Isaac Gym actor API 写入 PhysX，其中现有代码还会请求重新计算惯量。因此，URDF 或配置中的数值不一定等于求解器实际使用的值。

`play.py` 已经持有 actor、状态 tensor 和接触力 tensor，但没有把运行时生效的质量、质心、惯量、接触状态及 reset 后姿态导出。缺少这些数据会增加 Isaac Gym 与 MuJoCo 进行 sim2sim 对齐时的排查成本。

## 目标

- 仅针对 `HomieRL` 的 `elf3` Isaac Gym 任务导出 env 0 数据。
- 从 env 0 actor 回读最终生效的逐刚体 mass、COM 和完整 inertia。
- 导出初始 `env.reset()` 完成后的 base 状态、全部 DOF 状态和全部刚体世界状态。
- 同时导出 reset 后首个有效仿真步的接触快照与运行期间每个 control step 的接触时间序列。
- 通过显式命令行参数启用；未启用时不改变现有推理行为，也不引入额外的 GPU 到 CPU 拷贝。
- 生成机器可读、可流式处理且包含明确坐标系与单位语义的文件。

## 非目标

- 不支持 G1 或 Isaac Lab 任务。
- 不支持导出 env 0 之外的并行环境。
- 不修改 ELF3 的 reset、policy、domain randomization、接触判定、奖励或终止逻辑。
- 不导出逐接触点、法向、切向冲量或碰撞对；Isaac Gym 现有 net contact force tensor 只能提供逐刚体世界系净接触力。
- 不保证 Isaac Gym 与 MuJoCo 的接触求解结果逐帧一致。
- 不在首次导出中增加压缩、采样降频或断点续写功能。

## 方案选择

采用 `play.py` 接入独立运行时状态导出器的方案。

不把文件 I/O 加入 `LeggedRobot`，避免仅用于诊断的职责进入所有机器人任务和训练基类。也不新建完整的独立推理脚本，避免复制 ELF3 配置、checkpoint 加载与 reset 流程后产生行为漂移。

## 组件与接口

新增 `legged_gym/utils/runtime_state_exporter.py`，提供一个只读环境状态的导出器。导出器负责：

- 通过 `gym.get_actor_rigid_body_properties()` 回读 env 0 actor 属性。
- 从环境已有 tensor 读取 env 0 的 root、DOF、rigid body 和 net contact force 状态。
- 校验名称数量、tensor 维度和数值有限性。
- 生成 snapshot 数据结构并原子写入 JSON。
- 以 JSON Lines 格式逐步追加接触时间序列。
- 通过上下文管理器在正常退出和异常退出时关闭文件。

`play.py` 的 `PLAY_CUSTOM_PARAMETERS` 新增：

```text
--runtime_export_dir <目录>
```

参数未传入时不创建导出器、不创建目录、不读取 actor 属性，也不执行额外 tensor 拷贝。参数传入时，导出固定使用 env 0，不提供 env id 选择参数。

## 输出文件

目标目录包含两个固定文件：

```text
runtime_snapshot.json
contact_trace.jsonl
```

导出器自动创建目标目录。任一目标文件已存在时立即失败，防止覆盖旧运行或把不同运行的数据混写到同一个 trace。

### `runtime_snapshot.json`

顶层至少包含以下字段：

- `schema_version`：导出格式版本。
- `task`：固定为 `elf3`。
- `env_id`：固定为 `0`。
- `control_dt_s`：相邻 policy control step 的时间间隔。
- `contact_threshold_n`：布尔接触状态使用的阈值，固定为 `1.0 N`。
- `rigid_body_properties`：逐刚体运行时物理属性。
- `total_mass_kg`：所有 actor 刚体质量之和。
- `reset_state`：reset 后的实际状态。
- `first_contact`：reset 内部零 action 仿真步完成后的接触快照。

`rigid_body_properties` 按 `env.body_names` 顺序输出。每项包含：

- `name`。
- `mass_kg`。
- `com_link_m`：link frame 下的 `[x, y, z]`。
- `inertia_link_kg_m2`：link frame 下的完整 `3x3` 矩阵，外层为行。

数据来自环境创建、随机化和 `set_actor_rigid_body_properties()` 完成后的 actor 回读值，不使用 URDF 文本或随机化配置中的预期值。

`reset_state` 包含：

- `base`：世界系 position、`xyzw` quaternion、linear velocity 和 angular velocity。
- `dofs`：按 `env.dof_names` 顺序记录名称、position 和 velocity。
- `rigid_bodies`：按 `env.body_names` 顺序记录名称、世界系 position、`xyzw` quaternion、linear velocity 和 angular velocity。

所有位置使用 m，线速度使用 m/s，角速度使用 rad/s，关节位置使用 rad，关节速度使用 rad/s。四元数显式使用 Isaac Gym tensor 的 `xyzw` 顺序。

### `contact_trace.jsonl`

每行是一个独立 JSON 对象。第 0 行与 snapshot 的 `first_contact` 内容一致，并使用：

- `step=0`。
- `time_s=0.0`。
- `phase="post_reset"`。
- `reset_occurred`：读取零 action step 返回后 env 0 的实际 reset buffer，标记该求解 step 是否再次触发自动 reset。

之后每次 policy `env.step()` 完成并刷新 tensor 后追加一行：

- `step`：从 1 开始单调递增的导出 control step。
- `time_s`：`step * control_dt_s`。
- `phase="policy_step"`。
- `reset_occurred`：该 step 是否触发 env 0 reset。
- `bodies`：全部刚体的接触数据。
- `feet_contact_filt`：按左右脚 body 名称记录环境现有的时间滤波接触状态。

`bodies` 按 `env.body_names` 顺序输出，每项包含：

- `name`。
- `net_force_world_n`：世界系净接触力 `[x, y, z]`。
- `magnitude_n`：净接触力模长。
- `in_contact`：仅当 `magnitude_n > 1.0` 时为 `true`。

阈值严格使用大于关系，与 ELF3 环境当前脚接触原始判定一致。`feet_contact_filt` 额外保留环境的当前帧与上一帧逻辑或结果，便于把原始净接触力和训练侧接触语义进行对照。

如果 policy step 触发自动 reset，当前 `contact_forces` 表示刚完成且导致 reset 的物理 step；`reset_occurred=true` 明确标记这一语义。时间序列不把 reset 后尚未再次求解的状态伪装为新接触结果。

## 调用时序

导出接入顺序为：

1. `play.py` 按现有流程解析阶段和推理命令。
2. 创建 ELF3 环境并加载 policy。
3. 调用 `env.reset()`。现有 `BaseTask.reset()` 会执行一次零 action control step，完成物理求解和 root、rigid body、contact tensor 刷新。
4. 创建导出器，回读 env 0 actor 属性并抓取已经刷新的 reset 后状态。
5. 原子发布 snapshot，并把 `first_contact` 作为 JSONL 第 0 行写入。
6. 每次 policy `env.step()` 返回后立即追加一个接触记录。
7. 推理循环正常结束或抛出异常时关闭 JSONL 文件。

“reset 后实际姿态”专指步骤 3 完成后的求解结果，不是 `cfg.init_state`、`default_dof_pos` 或写入 PhysX 前的目标状态。

## 一致性与错误处理

导出器在写文件前执行以下校验：

- 环境至少包含一个并行实例。
- actor rigid body 属性数量、`body_names` 数量、rigid body state tensor body 维度和 contact force tensor body 维度一致。
- `dof_names` 数量与 DOF state tensor 维度一致。
- 左右脚索引有效，并能映射到唯一 body 名称。
- 所有导出浮点值均为有限数。
- `control_dt_s` 为有限正数。

校验失败、actor 属性回读失败或文件写入失败时抛出包含字段上下文的明确异常，并终止本次推理，不能静默跳过导出。

snapshot 先写入同目录临时文件，完成 JSON 序列化、flush 和关闭后再用拒绝覆盖的原子创建方式发布。发布失败时不留下半个正式 snapshot，也不覆盖并发出现的同名文件。JSONL 每写一行立即 flush；如果运行中断，已经完整写入的行仍可逐行解析，但不承诺包含计划循环的全部 step。

导出器只读取环境和 actor，不调用任何状态设置 API，不改变仿真执行顺序，也不捕获或吞掉上层异常。

## 测试策略

实现使用测试驱动开发，生产代码前先加入会因导出能力缺失而失败的测试。

### 单元测试

- 使用可控的 fake gym 与属性对象验证 actor 回读数据按 body 名称输出。
- 验证 COM 坐标和 inertia `3x3` 元素方向不会在序列化时转置或丢失。
- 验证逐刚体质量与 `total_mass_kg`。
- 验证仅选择 env 0 的 root、DOF、rigid body 和 contact tensor 数据。
- 验证 base、DOF、rigid body 的字段顺序、单位字段和 `xyzw` 约定。
- 验证接触力小于、等于和大于 `1.0 N` 三个边界。
- 验证左右脚 `contact_filt` 使用 body 名称而不是隐含数组顺序。
- 验证首步接触同时进入 snapshot 和 JSONL 第 0 行，后续调用只追加一行。
- 验证目标文件已存在、名称或维度不一致、非有限值和无效时间步均明确失败。
- 验证 snapshot 原子发布，以及上下文正常退出和异常退出时关闭 JSONL。

### `play.py` 接入测试

- `PLAY_CUSTOM_PARAMETERS` 暴露 `--runtime_export_dir`。
- 未传参数时不构造导出器。
- snapshot 抓取发生在 `env.reset()` 返回后。
- 每条 policy 接触 trace 发生在对应 `env.step()` 返回后。
- 导出器通过上下文管理，异常不会绕过文件关闭。
- 现有 policy 命令、height trajectory 和 checkpoint 加载顺序保持不变。

### 验证

先运行无需 GPU 的导出器单元测试、`play.py` 接入测试和现有 ELF3 回归测试。

如果当前机器上的 Isaac Gym 环境和 GPU 可用，再执行单环境烟雾测试：

```bash
python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --command_stage <checkpoint 阶段> \
  --load_run <运行目录> \
  --checkpoint <编号> \
  --runtime_export_dir <全新输出目录> \
  --headless
```

烟雾测试后使用独立读取检查确认：两个目标文件存在且可解析；snapshot body/DOF 数量与 ELF3 运行时一致；所有数值有限；JSONL 第 0 行为 `post_reset`；后续 step 单调递增；每行包含全部 body 且接触模长与力向量一致。

## 验收标准

- 显式指定导出目录运行 ELF3 `play.py` 后，生成可解析的 `runtime_snapshot.json` 和 `contact_trace.jsonl`。
- snapshot 的质量、COM 和 inertia 来自 env 0 actor 运行时回读，不来自静态 URDF 解析。
- reset state 覆盖 base、全部 DOF 和全部 rigid body 世界状态。
- 首步接触同时存在于 snapshot 和 JSONL，第一个 policy step 起每个 control step 恰好追加一行。
- 全部 body 都包含净接触力、模长和 `> 1 N` 布尔状态，左右脚另含 `contact_filt`。
- 不传 `--runtime_export_dir` 时，现有 ELF3 推理行为和输出文件保持不变。
- 自动化测试通过；具备 Isaac Gym 与可用 GPU 时，单环境烟雾测试也通过。
