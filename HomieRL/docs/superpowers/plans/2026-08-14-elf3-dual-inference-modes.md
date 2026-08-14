# ELF3 下蹲与走路双模式推理 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 `play.py` 通过 `--play_mode crouch|walk` 在单次下蹲站起和可配置速度走路之间切换，并按所选训练阶段约束速度。

**Architecture:** 新增无 Isaac Gym 依赖的 `inference_mode.py`，集中解析模式、兼容旧轨迹参数、填充速度默认值并校验阶段速度范围。`play.py` 只负责注册 CLI 参数、调用解析器并把最终命令写入环境和 observation，现有阶段、轨迹和 manifest 逻辑保持独立。

**Tech Stack:** Python 3.8、PyTorch、Isaac Gym、pytest、unittest

---

## 文件结构

- Create: `HomieRL/legged_gym/legged_gym/utils/inference_mode.py`：解析模式和速度命令。
- Create: `tests/test_elf3_inference_mode.py`：覆盖模式、兼容性、有限值和阶段范围。
- Modify: `HomieRL/legged_gym/legged_gym/scripts/play.py`：注册 CLI 并执行解析后的模式。
- Modify: `HomieRL/legged_gym/tests/test_export_dimensions.py`：验证 CLI 接入和环境创建前解析。
- Modify: `tests/test_elf3_homie_static.py`：验证单次下蹲分支、walk 固定高度和入口调用。
- Modify: `README.md`：提供可直接运行的 crouch/walk 命令。
- Modify: `docs/elf3_homie.md`：同步 viewer 推理模式参数。

### Task 1: 实现纯 Python 模式与速度解析器

**Files:**
- Create: `tests/test_elf3_inference_mode.py`
- Create: `HomieRL/legged_gym/legged_gym/utils/inference_mode.py`

- [ ] **Step 1: 编写模式默认值和兼容规则测试**

创建 `tests/test_elf3_inference_mode.py`：

```python
import importlib.util
import math
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT
    / "HomieRL"
    / "legged_gym"
    / "legged_gym"
    / "utils"
    / "inference_mode.py"
)


def load_module():
    assert MODULE_PATH.exists(), "inference mode module is missing"
    spec = importlib.util.spec_from_file_location(
        "inference_mode_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_stage(name="H3", x=(-0.2, 0.3), y=(-0.1, 0.1), yaw=(-0.2, 0.2)):
    return {
        "name": name,
        "walk_height": 0.96,
        "lin_vel_x": list(x),
        "lin_vel_y": list(y),
        "ang_vel_yaw": list(yaw),
    }


def resolve(module, **overrides):
    params = {
        "play_mode": None,
        "height_trajectory": False,
        "x_vel": None,
        "y_vel": None,
        "yaw_vel": None,
        "stage": make_stage(),
    }
    params.update(overrides)
    return module.resolve_play_command(**params)


def test_default_mode_walks_forward_at_point_two():
    module = load_module()

    command = resolve(module)

    assert command == {
        "mode": "walk",
        "x_vel": 0.2,
        "y_vel": 0.0,
        "yaw_vel": 0.0,
    }


def test_explicit_walk_uses_requested_velocities():
    module = load_module()

    command = resolve(
        module,
        play_mode="walk",
        x_vel=-0.1,
        y_vel=0.05,
        yaw_vel=0.1,
    )

    assert command == {
        "mode": "walk",
        "x_vel": -0.1,
        "y_vel": 0.05,
        "yaw_vel": 0.1,
    }


@pytest.mark.parametrize("play_mode", ["crouch", None])
def test_crouch_defaults_to_zero_velocity(play_mode):
    module = load_module()

    command = resolve(
        module,
        play_mode=play_mode,
        height_trajectory=play_mode is None,
    )

    assert command == {
        "mode": "crouch",
        "x_vel": 0.0,
        "y_vel": 0.0,
        "yaw_vel": 0.0,
    }


def test_walk_rejects_legacy_height_trajectory_flag():
    module = load_module()

    with pytest.raises(ValueError, match="height_trajectory"):
        resolve(module, play_mode="walk", height_trajectory=True)


def test_unknown_mode_is_rejected():
    module = load_module()

    with pytest.raises(ValueError, match="Unknown play mode"):
        resolve(module, play_mode="dance")
```

- [ ] **Step 2: 编写速度错误和全部阶段边界测试**

继续在同一测试文件中增加：

```python
@pytest.mark.parametrize("velocity_name", ["x_vel", "y_vel", "yaw_vel"])
def test_crouch_rejects_explicit_nonzero_velocity(velocity_name):
    module = load_module()

    with pytest.raises(ValueError, match="crouch mode requires zero velocity"):
        resolve(module, play_mode="crouch", **{velocity_name: 0.01})


@pytest.mark.parametrize("velocity_name", ["x_vel", "y_vel", "yaw_vel"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_velocity_must_be_finite(velocity_name, value):
    module = load_module()

    with pytest.raises(ValueError, match=f"{velocity_name} must be finite"):
        resolve(module, play_mode="walk", **{velocity_name: value})


STAGES = [
    ("H0", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H1", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H2", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H3", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("H4", (-0.2, 0.3), (-0.1, 0.1), (-0.2, 0.2)),
    ("V1", (-0.4, 0.6), (-0.2, 0.2), (-0.4, 0.4)),
    ("V2", (-0.6, 0.9), (-0.35, 0.35), (-0.6, 0.6)),
    ("V3", (-0.8, 1.2), (-0.5, 0.5), (-0.8, 0.8)),
]


@pytest.mark.parametrize(("name", "x", "y", "yaw"), STAGES)
def test_walk_accepts_all_stage_velocity_boundaries(name, x, y, yaw):
    module = load_module()
    stage = make_stage(name=name, x=x, y=y, yaw=yaw)

    lower = resolve(
        module,
        play_mode="walk",
        x_vel=x[0],
        y_vel=y[0],
        yaw_vel=yaw[0],
        stage=stage,
    )
    upper = resolve(
        module,
        play_mode="walk",
        x_vel=x[1],
        y_vel=y[1],
        yaw_vel=yaw[1],
        stage=stage,
    )

    assert (lower["x_vel"], lower["y_vel"], lower["yaw_vel"]) == (
        x[0], y[0], yaw[0]
    )
    assert (upper["x_vel"], upper["y_vel"], upper["yaw_vel"]) == (
        x[1], y[1], yaw[1]
    )


@pytest.mark.parametrize(
    ("velocity_name", "value", "range_name"),
    [
        ("x_vel", 0.31, "lin_vel_x"),
        ("y_vel", -0.11, "lin_vel_y"),
        ("yaw_vel", 0.21, "ang_vel_yaw"),
    ],
)
def test_walk_rejects_velocity_outside_stage_range(
    velocity_name, value, range_name
):
    module = load_module()

    with pytest.raises(ValueError, match=f"{velocity_name}.*H3.*{range_name}"):
        resolve(module, play_mode="walk", **{velocity_name: value})


def test_non_curriculum_walk_only_requires_finite_velocity():
    module = load_module()

    command = resolve(
        module,
        play_mode="walk",
        x_vel=2.0,
        y_vel=-1.0,
        yaw_vel=3.0,
        stage=None,
    )

    assert (command["x_vel"], command["y_vel"], command["yaw_vel"]) == (
        2.0, -1.0, 3.0
    )
```

- [ ] **Step 3: 运行测试并确认因模块缺失而失败**

Run: `conda run -n homie python -m pytest -q tests/test_elf3_inference_mode.py`

Expected: FAIL，提示 `inference mode module is missing`。

- [ ] **Step 4: 实现最小模式解析模块**

创建 `HomieRL/legged_gym/legged_gym/utils/inference_mode.py`：

```python
import math


CROUCH = "crouch"
WALK = "walk"
MODES = (CROUCH, WALK)
WALK_DEFAULTS = {"x_vel": 0.2, "y_vel": 0.0, "yaw_vel": 0.0}
STAGE_RANGES = {
    "x_vel": "lin_vel_x",
    "y_vel": "lin_vel_y",
    "yaw_vel": "ang_vel_yaw",
}


def resolve_play_command(
    *, play_mode, height_trajectory, x_vel, y_vel, yaw_vel, stage
):
    if play_mode not in (None, *MODES):
        raise ValueError(f"Unknown play mode: {play_mode}")
    if play_mode == WALK and height_trajectory:
        raise ValueError(
            "--height_trajectory cannot be used with --play_mode walk"
        )

    mode = play_mode or (CROUCH if height_trajectory else WALK)
    requested = {"x_vel": x_vel, "y_vel": y_vel, "yaw_vel": yaw_vel}
    for name, value in requested.items():
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if mode == CROUCH:
        if any(value not in (None, 0.0) for value in requested.values()):
            raise ValueError("crouch mode requires zero velocity")
        return {"mode": CROUCH, "x_vel": 0.0, "y_vel": 0.0, "yaw_vel": 0.0}

    command = {"mode": WALK}
    for name, default in WALK_DEFAULTS.items():
        command[name] = default if requested[name] is None else requested[name]
    if stage is not None:
        for name, range_name in STAGE_RANGES.items():
            lower, upper = stage[range_name]
            if not lower <= command[name] <= upper:
                raise ValueError(
                    f"{name}={command[name]} is outside stage "
                    f"{stage['name']} {range_name} range [{lower}, {upper}]"
                )
    return command
```

- [ ] **Step 5: 运行新模块测试并提交**

Run: `conda run -n homie python -m pytest -q tests/test_elf3_inference_mode.py`

Expected: PASS，无失败。

```bash
git add \
  tests/test_elf3_inference_mode.py \
  HomieRL/legged_gym/legged_gym/utils/inference_mode.py
git commit -m "Add ELF3 inference mode resolution"
```

### Task 2: 将双模式接入 play.py

**Files:**
- Modify: `HomieRL/legged_gym/tests/test_export_dimensions.py`
- Modify: `tests/test_elf3_homie_static.py`
- Modify: `HomieRL/legged_gym/legged_gym/scripts/play.py`

- [ ] **Step 1: 编写 CLI 和调用顺序失败测试**

在 `ExportDimensionTest` 中增加：

```python
    def test_play_exposes_and_resolves_dual_inference_modes(self):
        play_source = (
            PROJECT_ROOT / "legged_gym" / "scripts" / "play.py"
        ).read_text()

        for parameter in ("--play_mode", "--x_vel", "--y_vel", "--yaw_vel"):
            self.assertIn(parameter, play_source)
        self.assertIn("resolve_play_command(", play_source)
        self.assertLess(
            play_source.index("resolve_play_command("),
            play_source.index("task_registry.make_env"),
        )
```

在 `tests/test_elf3_homie_static.py` 中增加：

```python
def test_elf3_play_switches_between_crouch_and_walk_commands():
    source = PLAY_SCRIPT.read_text()

    assert 'play_command["mode"] == CROUCH' in source
    assert 'x_vel=play_command["x_vel"]' in source
    assert 'y_vel=play_command["y_vel"]' in source
    assert 'yaw_vel=play_command["yaw_vel"]' in source
    assert "play(args)" in source
    assert "play(args, x_vel=" not in source
```

同时在现有 `test_elf3_play_uses_deterministic_inference_configuration()` 中删除以下旧入口
字面量断言：

```python
    assert "x_vel=0.0" in source
    assert "y_vel=0.0" in source
    assert "yaw_vel=0.0" in source
```

零速度行为改由 `tests/test_elf3_inference_mode.py` 的 crouch 行为测试验证，静态测试不再
要求入口硬编码速度。

- [ ] **Step 2: 运行新增结构测试并确认失败**

Run:

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_export_dimensions.py::ExportDimensionTest::test_play_exposes_and_resolves_dual_inference_modes \
  tests/test_elf3_homie_static.py::test_elf3_play_switches_between_crouch_and_walk_commands
```

Expected: FAIL，`play.py` 尚未注册参数或调用 `resolve_play_command()`。

- [ ] **Step 3: 注册 CLI 并接入解析后的命令**

在 `play.py` 中导入：

```python
from legged_gym.utils.inference_mode import CROUCH, resolve_play_command
```

在 `PLAY_CUSTOM_PARAMETERS` 增加：

```python
    {"name": "--play_mode", "type": str, "default": None},
    {"name": "--x_vel", "type": float, "default": None},
    {"name": "--y_vel", "type": float, "default": None},
    {"name": "--yaw_vel", "type": float, "default": None},
```

将函数入口改为 `def play(args):`，在 `configure_inference_stage()` 后调用：

```python
    play_command = resolve_play_command(
        play_mode=args.play_mode,
        height_trajectory=args.height_trajectory,
        x_vel=args.x_vel,
        y_vel=args.y_vel,
        yaw_vel=args.yaw_vel,
        stage=stage,
    )
```

环境初始命令和每步 `set_policy_commands()` 都使用：

```python
    x_vel = play_command["x_vel"]
    y_vel = play_command["y_vel"]
    yaw_vel = play_command["yaw_vel"]
```

循环中的高度分支改为：

```python
        if play_command["mode"] == CROUCH:
            command_height = height_at_time(
                elapsed_s=step * env.dt,
                height_start=height_start,
                height_min=height_min,
                initial_hold_s=args.height_initial_hold_s,
                down_s=args.height_down_s,
                low_hold_s=args.height_low_hold_s,
                up_s=args.height_up_s,
            )
```

入口改为：

```python
    play(args)
```

- [ ] **Step 4: 运行推理脚本和轨迹相关测试并提交**

Run:

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  tests/test_elf3_height_trajectory.py \
  tests/test_elf3_homie_static.py -k "play or height_trajectory"
```

Expected: PASS，无失败。

```bash
git add \
  HomieRL/legged_gym/legged_gym/scripts/play.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  tests/test_elf3_homie_static.py
git commit -m "Add crouch and walk inference modes"
```

### Task 3: 更新公开命令并完成回归

**Files:**
- Modify: `README.md`
- Modify: `docs/elf3_homie.md`
- Modify: `tests/test_elf3_homie_static.py`

- [ ] **Step 1: 编写公开命令模式测试**

扩展现有 `test_documented_elf3_play_commands_include_explicit_stage()`：

```python
        for command in commands:
            assert "--command_stage" in command, path
            assert "--play_mode" in command, path
```

在同一文件增加：

```python
def test_readme_documents_both_elf3_play_modes():
    source = (ROOT / "README.md").read_text()

    assert "--play_mode crouch" in source
    assert "--play_mode walk" in source
    assert "--x_vel 0.2" in source
```

- [ ] **Step 2: 运行文档测试并确认失败**

Run:

```bash
conda run -n homie python -m pytest -q \
  tests/test_elf3_homie_static.py::test_documented_elf3_play_commands_include_explicit_stage \
  tests/test_elf3_homie_static.py::test_readme_documents_both_elf3_play_modes
```

Expected: FAIL，现有公开命令尚未包含两种 `--play_mode`。

- [ ] **Step 3: 更新 README 和 viewer 命令**

将 README 当前 H3 下蹲命令中的 `--height_trajectory` 替换为：

```bash
  --play_mode crouch \
```

紧接其后增加 H3 走路命令，使用相同 stage、run 和 checkpoint，并包含：

```bash
  --play_mode walk \
  --x_vel 0.2 \
  --y_vel 0.0 \
  --yaw_vel 0.0 \
```

在 `docs/elf3_homie.md` 的 viewer 命令中增加：

```bash
  --play_mode walk \
```

- [ ] **Step 4: 提交文档并运行完整 CPU 回归**

```bash
git add README.md docs/elf3_homie.md tests/test_elf3_homie_static.py
git commit -m "Document ELF3 crouch and walk inference"
```

Run:

```bash
conda run -n homie python -m pytest -q \
  tests/test_curriculum_checkpoint_loading.py \
  tests/test_elf3_command_curriculum.py \
  tests/test_elf3_inference_mode.py \
  tests/test_elf3_height_trajectory.py \
  tests/test_elf3_homie_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py
```

Expected: PASS，无失败；允许现有 TensorBoard `DeprecationWarning`。

- [ ] **Step 5: 执行语法、补丁和工作区检查**

Run:

```bash
conda run -n homie python -m py_compile \
  HomieRL/legged_gym/legged_gym/scripts/play.py \
  HomieRL/legged_gym/legged_gym/utils/inference_mode.py
git diff --check
git status --short
```

Expected: 语法和补丁检查退出码为 0。最终实现应已将用户现有的 `x_vel=0.2` 入口修改
转化为 walk 默认值；`run_command.md` 继续保持用户原有的未跟踪状态。
