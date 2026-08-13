# ELF3 高位行走与原地下蹲课程实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从旧 `model_15800.pt` 热启动，在保持 `0.30～1.0 m` 原地下蹲能力的同时，分阶段训练 ELF3 在 `1.0 m` 高度覆盖完整速度范围。

**Architecture:** 将 ELF3 课程计算放入无 Isaac Gym 依赖的纯 PyTorch 模块，公共 `LeggedRobot` 仅在配置显式启用课程时调用，保持 G1 行为不变。训练入口负责选择阶段与 checkpoint 加载模式，runner 记录 rollout 指标，独立评估脚本按量化门槛决定是否晋级。

**Tech Stack:** Python 3.8、PyTorch、Isaac Gym、rsl_rl、pytest、TensorBoard、JSON

---

## 文件结构

- 新增 `HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`：阶段校验、互斥模式采样、命令生成、reward 变换和训练指标。
- 修改 `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`：阶段表、采样比例和下蹲范围。
- 修改 `HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py`：课程采样、模式化 reward 和指标接线。
- 修改 `HomieRL/legged_gym/legged_gym/utils/helpers.py`、`scripts/train.py`、`utils/task_registry.py`：CLI、阶段应用和 checkpoint 加载。
- 修改 `HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py`：热启动和 `Metric/*` 日志。
- 新增 `HomieRL/legged_gym/legged_gym/utils/training_manifest.py`：manifest 构建、校验和原子写入。
- 新增 `HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py`：评估统计与晋级判定。
- 新增 `HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py`：三套独立评估。
- 新增四个定向测试文件，并扩展现有静态/参数测试。

### 任务 1：建立阶段配置和校验边界

**文件：**
- 新增：`HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:78-92`
- 新增测试：`tests/test_elf3_command_curriculum.py`
- 修改测试：`tests/test_elf3_homie_static.py:184-225`

- [ ] **步骤 1：编写失败测试**

使用 `importlib.util` 直接加载新模块，测试 `resolve_stage()` 返回 H4 的完整副本；测试未知阶段、概率和不为 `1.0`、下蹲下限高于重点上限、preset 缺 key、非有限数和反向速度范围均抛出 `ValueError`。在静态配置测试中断言：

```python
curriculum = cfg["commands"]["crouch_walk_curriculum"]
assert curriculum["enabled"] is True
assert curriculum["command_stage"] == "H0"
assert curriculum["crouch_min_height"] == 0.30
assert curriculum["crouch_focus_max_height"] == 0.45
assert curriculum["mode_probabilities"] == [0.50, 0.10, 0.25, 0.15]
assert list(curriculum["stage_presets"]) == ["H0", "H1", "H2", "H3", "H4", "V1", "V2", "V3"]
assert cfg["commands"]["ranges"]["height"] == [-0.70, 0.0]
```

- [ ] **步骤 2：确认测试失败**

```bash
pytest -q tests/test_elf3_command_curriculum.py \
  tests/test_elf3_homie_static.py::test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping
```

预期：模块和配置项不存在导致失败，不得有测试语法错误。

- [ ] **步骤 3：实现最小课程模块**

模块定义：

```python
import math

WALK = 0
HIGH_STAND = 1
CROUCH_LOW = 2
CROUCH_FULL = 3
MODE_NAMES = ("walk", "high_stand", "crouch_low", "crouch_full")

def validate_curriculum_config(cfg):
    probabilities = list(cfg.mode_probabilities)
    if len(probabilities) != 4 or any(
        not math.isfinite(value) or value < 0 for value in probabilities
    ):
        raise ValueError("mode_probabilities must contain four finite non-negative values")
    if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("mode_probabilities must sum to 1.0")
    if cfg.crouch_min_height > cfg.crouch_focus_max_height:
        raise ValueError("crouch_min_height must not exceed crouch_focus_max_height")
    required = {"walk_height", "lin_vel_x", "lin_vel_y", "ang_vel_yaw"}
    for name, preset in cfg.stage_presets.items():
        missing = required - set(preset)
        if missing:
            raise ValueError(f"stage {name} missing keys: {sorted(missing)}")
        if cfg.crouch_focus_max_height > preset["walk_height"]:
            raise ValueError("crouch_focus_max_height must not exceed walk_height")
        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
            bounds = preset[key]
            if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds):
                raise ValueError(f"stage {name} {key} must contain two finite values")
            if bounds[0] > bounds[1]:
                raise ValueError(f"stage {name} {key} lower bound must not exceed upper bound")

def resolve_stage(cfg, stage_name):
    validate_curriculum_config(cfg)
    if stage_name not in cfg.stage_presets:
        raise ValueError(f"Unknown command stage: {stage_name}")
    preset = cfg.stage_presets[stage_name]
    return {
        "name": stage_name,
        "walk_height": float(preset["walk_height"]),
        "lin_vel_x": list(preset["lin_vel_x"]),
        "lin_vel_y": list(preset["lin_vel_y"]),
        "ang_vel_yaw": list(preset["ang_vel_yaw"]),
    }

def apply_stage(cfg, stage_name):
    preset = resolve_stage(cfg, stage_name)
    cfg.command_stage = stage_name
    return preset
```

`resolve_stage` 必须返回含 `name`、`walk_height`、`lin_vel_x`、`lin_vel_y`、`ang_vel_yaw` 的新 dict，不能返回配置中的可变原对象。

- [ ] **步骤 4：加入完整阶段表**

在 ELF3 `commands.crouch_walk_curriculum` 中加入已确认参数：H0-H4 高度为 `0.74/0.82/0.90/0.96/1.00`，小速度为 x `[-0.20,0.30]`、y `[-0.10,0.10]`、yaw `[-0.20,0.20]`；V1-V3 固定 `1.0 m`，速度依次为设计文档中的三档。将高度 offset 改为 `[-0.70,0.0]`，对应第一版 `[0.30,1.0] m`。

- [ ] **步骤 5：验证并提交**

```bash
pytest -q tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git add HomieRL/legged_gym/legged_gym/utils/command_curriculum.py \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py \
  tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git commit -m "Add ELF3 command curriculum stages"
```

### 任务 2：实现互斥模式采样与环境接线

**文件：**
- 修改：`HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py:537-557,760-780,1065-1075`
- 修改测试：`tests/test_elf3_command_curriculum.py`

- [ ] **步骤 1：编写失败测试**

测试固定 draws `[0,.49,.50,.59,.60,.84,.85,.999]` 映射为模式 `[0,0,1,1,2,2,3,3]`；用 100000 样本验证比例在 `0.005` 误差内等于 `[.50,.10,.25,.15]`。测试 `build_commands()`：WALK 只采样阶段速度并固定高位，HIGH_STAND 全零速度并固定高位，CROUCH_LOW 高度只在 `[.30,.45]`，CROUCH_FULL 在 `[.30,walk_height]`。

- [ ] **步骤 2：确认测试因函数不存在而失败**

运行：`pytest -q tests/test_elf3_command_curriculum.py`

- [ ] **步骤 3：实现纯 PyTorch 函数**

```python
def sample_modes(draws, probabilities):
    boundaries = torch.as_tensor(
        probabilities, device=draws.device, dtype=draws.dtype
    ).cumsum(0)[:-1]
    return torch.bucketize(draws.contiguous(), boundaries, right=True).long()

def build_commands(*, modes, stage, crouch_min_height,
                   crouch_focus_max_height, velocity_draws, height_draws):
    if velocity_draws.shape != (modes.numel(), 3):
        raise ValueError("velocity_draws shape must be [num_modes, 3]")
    if height_draws.shape != modes.shape:
        raise ValueError("height_draws shape must match modes")
    if not torch.isfinite(velocity_draws).all() or not torch.isfinite(height_draws).all():
        raise ValueError("command random draws must be finite")
    commands = torch.zeros(
        modes.numel(), 4, device=modes.device, dtype=velocity_draws.dtype
    )
    walk = modes == WALK
    velocity_keys = ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
    for column, key in enumerate(velocity_keys):
        lower, upper = stage[key]
        commands[walk, column] = lower + velocity_draws[walk, column] * (upper - lower)
    commands[modes <= HIGH_STAND, 3] = stage["walk_height"]
    low = modes == CROUCH_LOW
    commands[low, 3] = crouch_min_height + height_draws[low] * (
        crouch_focus_max_height - crouch_min_height
    )
    full = modes == CROUCH_FULL
    commands[full, 3] = crouch_min_height + height_draws[full] * (
        stage["walk_height"] - crouch_min_height
    )
    return commands
```

- [ ] **步骤 4：在公共环境中显式门控**

`_parse_cfg` 读取可选 `commands.crouch_walk_curriculum` 并设置 `command_curriculum_enabled`；启用时校验并解析 stage。`_init_buffers` 新增 `command_modes`，不加入 observation。`_resample_commands` 保留 `if not use_random: return`，然后课程分支调用纯函数并写入 `commands[:,0:3]`、`commands[:,4]`，最后 `return`；非课程任务继续走原采样逻辑。

- [ ] **步骤 5：验证 G1 兼容并提交**

```bash
pytest -q tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git add HomieRL/legged_gym/legged_gym/utils/command_curriculum.py \
  HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py \
  tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git commit -m "Sample ELF3 curriculum commands by mode"
```

### 任务 3：实现模式化 reward

**文件：**
- 修改：`HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py:1171-1355`
- 修改测试：`tests/test_elf3_command_curriculum.py`
- 修改测试：`tests/test_elf3_homie_static.py`

- [ ] **步骤 1：编写失败测试**

测试 `shape_tracking_reward([1,.8,1,.25], modes)` 返回 `[1,.8,0,-.75]`；`weight_height_reward([.5]*4,modes)` 返回 `[.5,.5,1,1]`；测试 `walk_mask/high_mask/stand_mask` 分别选择 WALK、WALK+HIGH_STAND、HIGH_STAND。

- [ ] **步骤 2：实现纯函数**

```python
def walk_mask(modes): return modes == WALK
def high_mask(modes): return modes <= HIGH_STAND
def stand_mask(modes): return modes == HIGH_STAND
def shape_tracking_reward(raw, modes):
    return raw - (modes >= CROUCH_LOW).to(raw.dtype)
def weight_height_reward(raw, modes):
    return raw * (1.0 + (modes >= CROUCH_LOW).to(raw.dtype))
```

- [ ] **步骤 3：封装兼容 mask 并接入 reward**

在环境加入 `_walk_command_mask()`、`_high_command_mask()`、`_stand_command_mask()`；课程启用时用模式，未启用时保持原 `0.71/0.735` 行为。三项速度 reward 先算 raw，再在课程模式调用 `shape_tracking_reward`；高度 reward 调用 `weight_height_reward`。

按设计门控：`lin_vel_z`、髋/踝偏离、feet_parallel 用 high mask；feet_clearance 用 walk mask；stand_still 用 stand mask。脚/膝间距的最小间距项始终生效，只有最大间距项乘 high mask。`deviation_knee_joint` 不改。

- [ ] **步骤 4：清理硬编码并验证**

静态测试要求目标 reward 函数不直接含 `0.71/0.735`，仅三个兼容 mask 方法允许保留。

```bash
pytest -q tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git add HomieRL/legged_gym/legged_gym/utils/command_curriculum.py \
  HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py \
  tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git commit -m "Gate ELF3 rewards by command mode"
```

### 任务 4：增加 rollout 指标和 TensorBoard 日志

**文件：**
- 修改：`HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py:140-225`
- 修改：`HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py:85-190`
- 修改测试：`tests/test_elf3_command_curriculum.py`

- [ ] **步骤 1：编写分模式指标失败测试**

用五个固定样本覆盖四种模式，验证 `compute_command_metrics()` 返回 walk 的高度/x/y/yaw MAE、三种其他模式高度 MAE，以及四种实际 fraction；空模式不返回对应 MAE，不得返回 `NaN`。

- [ ] **步骤 2：实现指标纯函数**

```python
def compute_command_metrics(modes, commands, actual_height,
                            linear_velocity, yaw_velocity):
    result = {}
    masks = {
        "walk": modes == WALK,
        "high_stand": modes == HIGH_STAND,
        "crouch_low": modes == CROUCH_LOW,
        "crouch_full": modes == CROUCH_FULL,
    }
    height_error = torch.abs(actual_height - commands[:, 3])
    for name, mask in masks.items():
        result[f"{name}_fraction"] = mask.float().mean()
        if torch.any(mask):
            result[f"{name}_height_mae"] = height_error[mask].mean()
    walk = masks["walk"]
    if torch.any(walk):
        result["walk_x_velocity_mae"] = torch.abs(
            linear_velocity[walk, 0] - commands[walk, 0]
        ).mean()
        result["walk_y_velocity_mae"] = torch.abs(
            linear_velocity[walk, 1] - commands[walk, 1]
        ).mean()
        result["walk_yaw_velocity_mae"] = torch.abs(
            yaw_velocity[walk] - commands[walk, 2]
        ).mean()
    return result
```

- [ ] **步骤 3：环境每步提供指标**

使用与高度 reward 相同的相对脚高度定义，在 `post_physics_step` 返回前设置 `extras["metrics"]`。非课程任务删除或不创建该 key。指标为零维 tensor。

- [ ] **步骤 4：runner 聚合并写日志**

每 iteration 初始化 `metric_values={}`，每 step 遍历 `infos.get("metrics", {})` 并转为 float；`log()` 对存在值写 `Metric/{key}` 的算术平均。加入静态接线断言。

- [ ] **步骤 5：验证并提交**

```bash
pytest -q tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git add HomieRL/legged_gym/legged_gym/utils/command_curriculum.py \
  HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py \
  HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py \
  tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git commit -m "Log ELF3 curriculum rollout metrics"
```

### 任务 5：增加课程 CLI 与仿真前阶段应用

**文件：**
- 修改：`HomieRL/legged_gym/legged_gym/utils/helpers.py:128-175`
- 修改：`HomieRL/legged_gym/legged_gym/scripts/train.py`
- 修改测试：`HomieRL/legged_gym/tests/test_export_dimensions.py`

- [ ] **步骤 1：编写失败测试**

捕获 `gymutil.parse_arguments` 的参数定义，断言存在 `--command_stage` 和 `--warm_start`。测试参数校验：resume 与 warm_start 互斥；任一加载模式都必须显式给 load_run 和 checkpoint。

- [ ] **步骤 2：扩展参数解析**

```python
{"name": "--command_stage", "type": str,
 "help": "ELF3 crouch/walk curriculum stage"},
{"name": "--warm_start", "action": "store_true", "default": False,
 "help": "Load model weights without optimizer state or iteration"},
```

实现 `validate_checkpoint_args(args)` 并在 `get_args()` 返回前调用。

- [ ] **步骤 3：在创建仿真前应用阶段**

`train.py` 先调用 `task_registry.get_cfgs()`；若提供 stage，任务必须含已启用的课程配置，然后 `apply_stage()`；再把显式 env_cfg 传给 `make_env`、把 train_cfg 传给 `make_alg_runner`。不提供参数时 ELF3 使用默认 H0；其他任务不变。

- [ ] **步骤 4：验证并提交**

```bash
pytest -q HomieRL/legged_gym/tests/test_export_dimensions.py \
  tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
git add HomieRL/legged_gym/legged_gym/utils/helpers.py \
  HomieRL/legged_gym/legged_gym/scripts/train.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py
git commit -m "Select ELF3 curriculum stage from CLI"
```

### 任务 6：实现不继承 optimizer 的热启动

**文件：**
- 修改：`HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py:263-278`
- 修改：`HomieRL/legged_gym/legged_gym/utils/task_registry.py:130-165`
- 新增测试：`tests/test_curriculum_checkpoint_loading.py`

- [ ] **步骤 1：编写 runner 加载失败测试**

用 `HIMOnPolicyRunner.__new__` 和 recorder fake 测试：

```python
runner.load(path, load_optimizer=False, restore_iteration=False)
assert runner.current_learning_iteration == 0
assert runner.alg.optimizer.loaded is None

runner.load(path, load_optimizer=True, restore_iteration=True)
assert runner.current_learning_iteration == 15800
assert runner.alg.optimizer.loaded == checkpoint["optimizer_state_dict"]
```

- [ ] **步骤 2：扩展 runner.load**

签名改为 `load(path, load_optimizer=True, restore_iteration=True)`；始终加载模型，仅按开关加载两个 optimizer 和旧 iteration，默认行为与现有 resume 完全相同。

- [ ] **步骤 3：TaskRegistry 区分两种加载**

resume 和 warm_start 都通过显式 `get_load_path()` 解析源文件。resume 调用 `(True,True)`；warm_start 调用 `(False,False)`。分别保存 `resume_path` 或 `warm_start_path` 供 manifest 使用。

- [ ] **步骤 4：验证真实旧 checkpoint**

```bash
conda run -n homie python -c "import torch; p='HomieRL/legged_gym/logs/elf3_homie/Aug11_21-10-09_elf3_homie/model_15800.pt'; x=torch.load(p,map_location='cpu'); assert x['model_state_dict']['actor.6.weight'].shape == (12,256); assert x['iter'] == 15800; print('checkpoint compatible')"
pytest -q tests/test_curriculum_checkpoint_loading.py tests/test_elf3_homie_static.py
```

- [ ] **步骤 5：提交**

```bash
git add HomieRL/rsl_rl/rsl_rl/runners/him_on_policy_runner.py \
  HomieRL/legged_gym/legged_gym/utils/task_registry.py \
  tests/test_curriculum_checkpoint_loading.py
git commit -m "Add optimizer-free curriculum warm start"
```

### 任务 7：保存训练 manifest

**文件：**
- 新增：`HomieRL/legged_gym/legged_gym/utils/training_manifest.py`
- 修改：`HomieRL/legged_gym/legged_gym/utils/task_registry.py`
- 新增测试：`tests/test_training_manifest.py`

- [ ] **步骤 1：编写失败测试**

测试 `write_manifest(log_dir, manifest)` 首次写入格式稳定、相同内容幂等、不同内容拒绝覆盖。测试 `build_manifest()` 含 schema、展开的 stage、四种概率、下蹲参数、源 checkpoint、seed、reward 配置、评估阈值和 Git commit/dirty。

- [ ] **步骤 2：实现原子写入**

使用同目录 `tempfile.mkstemp()`、`json.dump(sort_keys=True,indent=2)`、`os.replace()`。Git 状态用 `git rev-parse HEAD` 与 `git status --porcelain`。不得序列化整个配置类。

- [ ] **步骤 3：接入 TaskRegistry**

runner 创建后、训练开始前写 manifest；`log_root=None` 或非课程任务不写。resume 读取源 manifest，比较 stage preset、概率和下蹲范围后才加载 optimizer；旧 Aug11 checkpoint 只用于 warm_start，允许没有 manifest。

- [ ] **步骤 4：验证并提交**

```bash
pytest -q tests/test_training_manifest.py tests/test_curriculum_checkpoint_loading.py
git add HomieRL/legged_gym/legged_gym/utils/training_manifest.py \
  HomieRL/legged_gym/legged_gym/utils/task_registry.py tests/test_training_manifest.py
git commit -m "Record ELF3 curriculum training manifests"
```

### 任务 8：实现评估统计与晋级判定

**文件：**
- 新增：`HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py`
- 新增测试：`tests/test_elf3_curriculum_evaluation.py`

- [ ] **步骤 1：编写失败测试**

测试 H0 速度阈值为 x `0.10`、y `0.08`、yaw `0.12`；V3 根据跨度得到 x `0.40`、y `0.20`、yaw `0.32`。构造一组全通过指标和分别违反每个门槛的参数化用例，断言 failure key 稳定，如 `walk.x_mae`。测试晋级必须最后三个结果全通过。

- [ ] **步骤 2：实现统计和阈值**

模块定义设计中的全部固定门槛，实现 `mae`、`rms`、`percentile90`、`velocity_thresholds(stage)`、`evaluate_suite(metrics,velocity_limits)` 和：

```python
def eligible_for_promotion(results):
    return len(results) >= 3 and all(item["passed"] for item in results[-3:])
```

`evaluate_suite` 返回 `passed`、`failures`、完整展开的 `thresholds`。

- [ ] **步骤 3：验证并提交**

```bash
pytest -q tests/test_elf3_curriculum_evaluation.py
git add HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py \
  tests/test_elf3_curriculum_evaluation.py
git commit -m "Define ELF3 curriculum evaluation gates"
```

### 任务 9：实现 Isaac Gym 独立评估脚本

**文件：**
- 新增：`HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py`
- 修改：`HomieRL/legged_gym/legged_gym/utils/height_trajectory.py`
- 修改测试：`tests/test_elf3_homie_static.py`
- 修改测试：`tests/test_elf3_height_trajectory.py`

- [ ] **步骤 1：编写脚本契约失败测试**

静态断言脚本存在 `evaluate_walk`、`evaluate_static_heights`、`evaluate_recovery`，参数含 stage、load_run、checkpoint、output，使用 `json.dump` 并打印 PASS/FAIL。扩展 `set_policy_commands` 测试，传可选 modes 时同步写 `env.command_modes`。

- [ ] **步骤 2：扩展命令同步接口**

将签名扩展为 `set_policy_commands(*, commands, actor_obs, actor_proprioceptive_obs_length, one_step_obs, command_scale, x_vel, y_vel, yaw_vel, height, command_modes=None, mode=None)`；当后两个参数都提供时，以 `command_modes.fill_(mode)` 写入整个模式 buffer；只提供其中一个时抛出 `ValueError`。原 play 调用不传这两个参数，行为不变。评估每步必须同时更新 env commands、最新 actor observation 和 mode。

- [ ] **步骤 3：创建确定性评估环境**

关闭 observation noise、push、disturbance 和全部 domain randomization，关闭随机 command，使用 plane 和默认 `256` 环境；在仿真前应用 stage，显式加载 checkpoint，禁止隐式 latest。

- [ ] **步骤 4：实现三套评估**

- 高位行走：`10 s`，每 `4 s` 固定 seed 重采样 stage 速度，累计存活率、高度/速度误差、roll/pitch RMS。
- 静态高度：测试去重后的 `[.30,.35,.45,.60,walk_height]`，每高度 `4 s`，统计最后 `1 s` 和低位存活率。
- 恢复：高位 `1 s`、下降 `4 s`、低位 `2 s`、上升 `4 s`、高位 `2 s`，统计完整存活、低位和恢复误差。

- [ ] **步骤 5：输出稳定 JSON**

顶层必须含 schema、stage、checkpoint、walk/static/recovery、thresholds、passed、failures。`--output` 已存在时拒绝覆盖；写完打印 PASS 或 FAIL 及失败指标。smoke checkpoint 不要求 PASS。

- [ ] **步骤 6：验证并提交**

```bash
pytest -q tests/test_elf3_height_trajectory.py \
  tests/test_elf3_curriculum_evaluation.py tests/test_elf3_homie_static.py
conda run -n homie python HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py --help
git add HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py \
  HomieRL/legged_gym/legged_gym/utils/height_trajectory.py \
  tests/test_elf3_homie_static.py tests/test_elf3_height_trajectory.py
git commit -m "Evaluate ELF3 curriculum checkpoints"
```

### 任务 10：更新文档并做端到端验证

**文件：**
- 修改：`README.md`
- 不修改：用户现有 `run_command.md`

- [ ] **步骤 1：更新中文训练说明**

记录阶段顺序 `H0→H1→H2→H3→H4→V1→V2→V3`、跨阶段用 warm_start、同阶段中断用 resume、连续三个 checkpoint PASS 才晋级。加入首次 H0 命令：

```bash
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL
python legged_gym/legged_gym/scripts/train.py \
  --task elf3 --num_envs 4096 --headless \
  --command_stage H0 --warm_start \
  --load_run Aug11_21-10-09_elf3_homie --checkpoint 15800 \
  --run_name elf3_crouch_walk_H0 --max_iterations 4000 --rl_device cuda:0
```

加入评估命令模板，强调每阶段使用唯一 run_name。

- [ ] **步骤 2：运行全量测试**

```bash
pytest -q tests HomieRL/legged_gym/tests
```

预期：全部通过，无 error。

- [ ] **步骤 3：运行真实 checkpoint inference 冒烟测试**

在 `HomieRL` 下构造 `HIMActorCritic(468,81,78,81,6,1,num_actions=12, actor_hidden_dims=[512,256,256], critic_hidden_dims=[512,256,256])`，加载旧 `model_15800.pt`，对 `[2,468]` 零 observation 推理并断言输出 `[2,12]`。

- [ ] **步骤 4：仅在 GPU 空闲时运行小规模仿真**

先运行：

```bash
ps -eo pid,cmd | rg 'legged_gym/legged_gym/scripts/train.py' | rg -v rg
```

无用户训练进程时才用 `64` 环境、H0、warm_start、`max_iterations=2` 创建 `elf3_curriculum_smoke`。检查 iteration 从 0 开始、manifest 正确、TensorBoard 含 mode fraction 和高度 MAE。若 GPU 被占用，记录未运行，不停止现有进程。

- [ ] **步骤 5：仅在小规模训练成功后测试评估路径**

对 smoke checkpoint 使用 `32` 环境输出 `/tmp/elf3_curriculum_smoke_eval.json`，确认 schema 完整并打印 PASS/FAIL；不要求模型通过门槛。

- [ ] **步骤 6：检查范围并提交文档**

```bash
git diff --check
git status --short
git diff --stat
git add README.md
git commit -m "Document ELF3 crouch walk training workflow"
```

确认未暂存 `run_command.md`、旧 checkpoint 或 smoke 日志。

- [ ] **步骤 7：提交后最终验证**

```bash
pytest -q tests HomieRL/legged_gym/tests
git status --short --branch
```

预期：全部测试通过；工作区只剩任务开始前已有的用户文件或运行产物。

## 正式训练边界

实现结束后不自动启动 4096 环境长期训练。由用户确认 GPU 时间后启动 H0。每 `200`
iterations 运行独立评估并保存 JSON；连续三个 checkpoint 全部 PASS 后，从满足门槛的模型中
选择高位速度误差最低、其次下蹲误差最低者，使用新 run_name 和 warm_start 进入下一阶段。
