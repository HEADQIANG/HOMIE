# ELF3 分阶段 Policy 推理 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 `play.py` 在创建环境前应用显式指定的 H0～H4、V1～V3 阶段，并在未覆盖时使用该阶段的 `walk_height` 作为推理起始高度。

**Architecture:** 在现有 `command_curriculum.py` 中增加两个无 Isaac Gym 依赖的推理配置函数，集中处理 curriculum 启用状态、必填阶段和阶段默认高度。`play.py` 只负责按正确顺序调用这些函数，现有 resume manifest 校验继续负责拒绝 checkpoint 与阶段不一致的组合。

**Tech Stack:** Python 3.8、PyTorch、Isaac Gym、pytest、unittest

---

## 文件结构

- 修改 `HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`：提供推理阶段应用和起始高度解析函数。
- 修改 `HomieRL/legged_gym/legged_gym/scripts/play.py`：在高度校验和环境创建前应用推理阶段。
- 修改 `tests/test_elf3_command_curriculum.py`：覆盖课程任务、非课程任务和高度覆盖规则的纯 Python 行为测试。
- 修改 `HomieRL/legged_gym/tests/test_export_dimensions.py`：验证 `play.py` 的阶段应用顺序和参数连接关系。

### Task 1: 增加可单测的推理阶段解析

**Files:**
- Modify: `tests/test_elf3_command_curriculum.py`
- Modify: `HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`

- [ ] **Step 1: 编写启用 curriculum 时阶段必填和阶段应用测试**

在 `tests/test_elf3_command_curriculum.py` 中增加：

```python
def test_configure_inference_stage_requires_explicit_stage():
    curriculum = load_module()
    commands_cfg = SimpleNamespace(crouch_walk_curriculum=make_cfg())

    with pytest.raises(ValueError, match="--command_stage is required"):
        curriculum.configure_inference_stage(
            commands_cfg=commands_cfg,
            stage_name=None,
            task_name="elf3",
        )


@pytest.mark.parametrize(("stage_name", "walk_height"), [("H0", 0.74), ("H4", 1.0)])
def test_configure_inference_stage_applies_selected_stage(stage_name, walk_height):
    curriculum = load_module()
    cfg = make_cfg()

    stage = curriculum.configure_inference_stage(
        commands_cfg=SimpleNamespace(crouch_walk_curriculum=cfg),
        stage_name=stage_name,
        task_name="elf3",
    )

    assert stage["name"] == stage_name
    assert stage["walk_height"] == walk_height
    assert cfg.command_stage == stage_name
```

- [ ] **Step 2: 编写非课程任务和高度默认值测试**

继续在同一测试文件中增加：

```python
def test_configure_inference_stage_preserves_non_curriculum_tasks():
    curriculum = load_module()
    commands_cfg = SimpleNamespace()

    assert curriculum.configure_inference_stage(
        commands_cfg=commands_cfg,
        stage_name=None,
        task_name="g1",
    ) is None

    with pytest.raises(ValueError, match="does not enable"):
        curriculum.configure_inference_stage(
            commands_cfg=commands_cfg,
            stage_name="H0",
            task_name="g1",
        )


@pytest.mark.parametrize(
    ("stage", "requested_height", "expected"),
    [
        ({"walk_height": 0.82}, None, 0.82),
        ({"walk_height": 0.82}, 0.75, 0.75),
        (None, None, 1.0),
        (None, 0.90, 0.90),
    ],
)
def test_resolve_inference_height_start(stage, requested_height, expected):
    curriculum = load_module()

    actual = curriculum.resolve_inference_height_start(
        stage=stage,
        requested_height=requested_height,
        base_height_target=1.0,
    )

    assert actual == expected
```

- [ ] **Step 3: 运行新增测试并确认失败**

Run:

```bash
pytest -q \
  tests/test_elf3_command_curriculum.py::test_configure_inference_stage_requires_explicit_stage \
  tests/test_elf3_command_curriculum.py::test_configure_inference_stage_applies_selected_stage \
  tests/test_elf3_command_curriculum.py::test_configure_inference_stage_preserves_non_curriculum_tasks \
  tests/test_elf3_command_curriculum.py::test_resolve_inference_height_start
```

Expected: FAIL，错误表明 `command_curriculum` 尚无 `configure_inference_stage` 和
`resolve_inference_height_start`。

- [ ] **Step 4: 实现推理阶段和高度解析函数**

在 `HomieRL/legged_gym/legged_gym/utils/command_curriculum.py` 的
`apply_stage()` 后增加：

```python
def configure_inference_stage(commands_cfg, stage_name, task_name):
    curriculum_cfg = getattr(commands_cfg, "crouch_walk_curriculum", None)
    enabled = curriculum_cfg is not None and getattr(
        curriculum_cfg, "enabled", False
    )
    if not enabled:
        if stage_name is not None:
            raise ValueError(
                f"Task {task_name} does not enable the crouch/walk curriculum"
            )
        return None
    if stage_name is None:
        raise ValueError("--command_stage is required")
    return apply_stage(curriculum_cfg, stage_name)


def resolve_inference_height_start(
    *, stage, requested_height, base_height_target
):
    if requested_height is not None:
        return requested_height
    if stage is not None:
        return stage["walk_height"]
    return base_height_target
```

- [ ] **Step 5: 运行 command curriculum 测试并确认通过**

Run: `pytest -q tests/test_elf3_command_curriculum.py`

Expected: PASS，现有阶段解析、命令采样和新增推理解析测试全部通过。

- [ ] **Step 6: 提交推理配置函数和测试**

```bash
git add \
  tests/test_elf3_command_curriculum.py \
  HomieRL/legged_gym/legged_gym/utils/command_curriculum.py
git commit -m "Add ELF3 inference stage resolution"
```

### Task 2: 将阶段配置接入 play.py

**Files:**
- Modify: `HomieRL/legged_gym/tests/test_export_dimensions.py`
- Modify: `HomieRL/legged_gym/legged_gym/scripts/play.py`

- [ ] **Step 1: 编写阶段应用顺序的失败测试**

在 `HomieRL/legged_gym/tests/test_export_dimensions.py` 的
`ExportDimensionTest` 中增加：

```python
    def test_play_applies_inference_stage_before_height_and_environment(self):
        play_source = (
            PROJECT_ROOT / "legged_gym" / "scripts" / "play.py"
        ).read_text()

        self.assertIn("configure_inference_stage(", play_source)
        self.assertIn("resolve_inference_height_start(", play_source)
        self.assertLess(
            play_source.index("configure_inference_stage("),
            play_source.index("training_height_bounds("),
        )
        self.assertLess(
            play_source.index("configure_inference_stage("),
            play_source.index("task_registry.make_env"),
        )
        self.assertIn("stage=stage", play_source)
        self.assertIn("requested_height=args.height_start", play_source)
```

- [ ] **Step 2: 运行顺序测试并确认失败**

Run:

```bash
pytest -q \
  HomieRL/legged_gym/tests/test_export_dimensions.py::ExportDimensionTest::test_play_applies_inference_stage_before_height_and_environment
```

Expected: FAIL，`play.py` 尚未调用两个推理配置函数。

- [ ] **Step 3: 在 play.py 中应用阶段并解析默认高度**

在 `HomieRL/legged_gym/legged_gym/scripts/play.py` 中增加 import：

```python
from legged_gym.utils.command_curriculum import (
    configure_inference_stage,
    resolve_inference_height_start,
)
```

把 `--height_start` 的 help 改为：

```python
"help": "Starting and final height in meters. Defaults to the selected stage walk_height or base_height_target.",
```

把 `play()` 开头调整为：

```python
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    stage = configure_inference_stage(
        commands_cfg=env_cfg.commands,
        stage_name=args.command_stage,
        task_name=args.task,
    )
    training_height_min, training_height_max = training_height_bounds(
        base_height_target=env_cfg.rewards.base_height_target,
        height_offsets=env_cfg.commands.ranges.height,
    )
    height_start = resolve_inference_height_start(
        stage=stage,
        requested_height=args.height_start,
        base_height_target=env_cfg.rewards.base_height_target,
    )
```

保留现有 `height_min`、`validate_height_trajectory()` 和后续环境配置代码不变。

- [ ] **Step 4: 运行 play.py 结构和推理高度测试**

Run:

```bash
pytest -q \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  tests/test_elf3_height_trajectory.py \
  tests/test_elf3_homie_static.py -k "play or height_trajectory"
```

Expected: PASS，阶段应用位于环境创建前，原有一次性下蹲站起轨迹和确定性推理配置保持有效。

- [ ] **Step 5: 提交 play.py 接入和结构测试**

```bash
git add \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  HomieRL/legged_gym/legged_gym/scripts/play.py
git commit -m "Apply ELF3 command stages during inference"
```

### Task 3: 完成 CPU 回归验证

**Files:**
- Verify: `HomieRL/legged_gym/legged_gym/scripts/play.py`
- Verify: `HomieRL/legged_gym/legged_gym/utils/command_curriculum.py`
- Verify: `tests/test_curriculum_checkpoint_loading.py`
- Verify: `tests/test_elf3_command_curriculum.py`
- Verify: `tests/test_elf3_height_trajectory.py`
- Verify: `tests/test_elf3_homie_static.py`
- Verify: `HomieRL/legged_gym/tests/test_export_dimensions.py`

- [ ] **Step 1: 检查补丁格式和限定范围**

Run:

```bash
git diff --check HEAD~2..HEAD
git status --short
```

Expected: `git diff --check` 无输出；状态中仅允许保留用户已有的未跟踪
`run_command.md`，不应存在本功能的未提交文件。

- [ ] **Step 2: 运行课程、checkpoint、高度和静态回归测试**

Run:

```bash
pytest -q \
  tests/test_curriculum_checkpoint_loading.py \
  tests/test_elf3_command_curriculum.py \
  tests/test_elf3_height_trajectory.py \
  tests/test_elf3_homie_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py
```

Expected: PASS，无失败；允许现有第三方依赖产生不影响结果的 warning。

- [ ] **Step 3: 执行 Python 语法编译检查**

Run:

```bash
python -m py_compile \
  HomieRL/legged_gym/legged_gym/scripts/play.py \
  HomieRL/legged_gym/legged_gym/utils/command_curriculum.py
```

Expected: 命令退出码为 0 且无输出。由于 GPU 可能正被训练占用，不运行实际 Isaac Gym
推理；最终交付给出按阶段直接执行的标准命令。
