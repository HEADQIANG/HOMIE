# ELF3 键盘推理控制实施计划

> **供 agentic worker 使用：** 必须使用 `subagent-driven-development`（推荐）或 `executing-plans` 按任务逐项执行。所有步骤使用复选框跟踪。

**目标：** 在 HomieRL 的 Isaac Gym 推理 viewer 中，用 `W/S/A/D/Q/E/R/F` 按住连续调节 ELF3 的三轴速度与目标高度，并把命令限制在训练范围内。

**架构：** 新增一个与 Isaac Gym 解耦的纯 Python 命令控制器，负责按键状态、按仿真时间积分和边界钳制；`BaseTask` 继续唯一消费 viewer 事件，并通过注册接口转发自定义动作；`play.py` 负责键位订阅、范围组装及每步同步 policy 命令。自动下蹲轨迹保留原有高度所有权，默认和 `walk` 模式启用完整四维键盘控制。

**技术栈：** Python 3、PyTorch、Isaac Gym viewer API、`pytest`

---

## 文件结构

- 新建 `HomieRL/legged_gym/legged_gym/utils/keyboard_command.py`：保存键盘动作常量和无 Isaac Gym 依赖的 `KeyboardCommandController`。
- 新建 `tests/test_elf3_keyboard_command.py`：验证连续积分、松开保持、反向抵消、边界与输入校验。
- 修改 `HomieRL/legged_gym/legged_gym/envs/base/base_task.py`：注册 viewer 自定义动作并在现有单次事件查询中转发。
- 修改 `HomieRL/legged_gym/legged_gym/scripts/play.py`：建立控制器、订阅八个键、确定训练边界并同步动态命令。
- 修改 `tests/test_elf3_homie_static.py`：覆盖 viewer 转发和 `play.py` 集成顺序。
- 修改 `README.md`、`docs/elf3_homie.md`：记录键位、焦点要求、初始值和边界。

## 任务 1：实现纯 Python 键盘命令控制器

**文件：**

- 新建：`tests/test_elf3_keyboard_command.py`
- 新建：`HomieRL/legged_gym/legged_gym/utils/keyboard_command.py`

- [ ] **步骤 1：编写按住、松开和 `dt` 比例的失败测试**

测试通过文件路径加载模块，避免测试环境依赖完整 `legged_gym` 安装：

```python
import importlib.util
import math
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = (
    ROOT / "HomieRL" / "legged_gym" / "legged_gym" / "utils"
    / "keyboard_command.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location(
        "keyboard_command_under_test", MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_controller(module):
    return module.KeyboardCommandController(
        initial={"x_vel": 0.0, "y_vel": 0.0, "yaw_vel": 0.0, "height": 0.6},
        bounds={
            "x_vel": (-0.2, 0.3),
            "y_vel": (-0.1, 0.1),
            "yaw_vel": (-0.2, 0.2),
            "height": (0.3, 1.0),
        },
    )


def test_held_key_integrates_by_rate_and_dt_until_release():
    module = load_module()
    controller = make_controller(module)

    controller.handle_event(module.INCREASE_X_VELOCITY, 1.0)
    assert controller.step(0.1)["x_vel"] == pytest.approx(0.05)
    assert controller.step(0.2)["x_vel"] == pytest.approx(0.15)

    controller.handle_event(module.INCREASE_X_VELOCITY, 0.0)
    assert controller.step(0.2)["x_vel"] == pytest.approx(0.15)


def test_different_dt_scales_yaw_and_height_increment():
    module = load_module()
    controller = make_controller(module)

    controller.handle_event(module.INCREASE_YAW_VELOCITY, 1.0)
    controller.handle_event(module.INCREASE_HEIGHT, 1.0)

    command = controller.step(0.25)
    assert command["yaw_vel"] == pytest.approx(0.2)
    assert command["height"] == pytest.approx(0.675)
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：

```bash
pytest -q tests/test_elf3_keyboard_command.py
```

预期：因 `keyboard_command.py` 尚不存在而失败。

- [ ] **步骤 3：实现动作常量、默认速率和最小控制器**

创建模块并保持公开接口如下：

```python
import math


INCREASE_X_VELOCITY = "increase_x_velocity"
DECREASE_X_VELOCITY = "decrease_x_velocity"
INCREASE_Y_VELOCITY = "increase_y_velocity"
DECREASE_Y_VELOCITY = "decrease_y_velocity"
INCREASE_YAW_VELOCITY = "increase_yaw_velocity"
DECREASE_YAW_VELOCITY = "decrease_yaw_velocity"
INCREASE_HEIGHT = "increase_height"
DECREASE_HEIGHT = "decrease_height"

COMMAND_FIELDS = ("x_vel", "y_vel", "yaw_vel", "height")
ACTION_DELTAS = {
    INCREASE_X_VELOCITY: ("x_vel", 1.0),
    DECREASE_X_VELOCITY: ("x_vel", -1.0),
    INCREASE_Y_VELOCITY: ("y_vel", 1.0),
    DECREASE_Y_VELOCITY: ("y_vel", -1.0),
    INCREASE_YAW_VELOCITY: ("yaw_vel", 1.0),
    DECREASE_YAW_VELOCITY: ("yaw_vel", -1.0),
    INCREASE_HEIGHT: ("height", 1.0),
    DECREASE_HEIGHT: ("height", -1.0),
}
DEFAULT_RATES = {
    "x_vel": 0.5,
    "y_vel": 0.5,
    "yaw_vel": 0.8,
    "height": 0.3,
}


class KeyboardCommandController:
    def __init__(self, *, initial, bounds, rates=None):
        self._commands = {name: float(initial[name]) for name in COMMAND_FIELDS}
        self._bounds = {
            name: (float(bounds[name][0]), float(bounds[name][1]))
            for name in COMMAND_FIELDS
        }
        selected_rates = DEFAULT_RATES if rates is None else rates
        self._rates = {name: float(selected_rates[name]) for name in COMMAND_FIELDS}
        self._pressed = set()

    @property
    def commands(self):
        return dict(self._commands)

    def handle_event(self, action, value):
        if action not in ACTION_DELTAS:
            return
        if value > 0.0:
            self._pressed.add(action)
        else:
            self._pressed.discard(action)

    def step(self, dt):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        directions = {name: 0.0 for name in COMMAND_FIELDS}
        for action in self._pressed:
            field, direction = ACTION_DELTAS[action]
            directions[field] += direction
        for field in COMMAND_FIELDS:
            lower, upper = self._bounds[field]
            updated = self._commands[field] + directions[field] * self._rates[field] * dt
            self._commands[field] = min(max(updated, lower), upper)
        return self.commands
```

- [ ] **步骤 4：运行目标测试并确认 GREEN**

运行：

```bash
pytest -q tests/test_elf3_keyboard_command.py
```

预期：`2 passed`。

- [ ] **步骤 5：补充抵消、钳制、幂等与非法输入的失败测试**

追加测试：

```python
def test_opposite_keys_cancel_each_other_on_every_axis():
    module = load_module()
    controller = make_controller(module)
    pairs = [
        (module.INCREASE_X_VELOCITY, module.DECREASE_X_VELOCITY),
        (module.INCREASE_Y_VELOCITY, module.DECREASE_Y_VELOCITY),
        (module.INCREASE_YAW_VELOCITY, module.DECREASE_YAW_VELOCITY),
        (module.INCREASE_HEIGHT, module.DECREASE_HEIGHT),
    ]
    before = controller.commands
    for positive, negative in pairs:
        controller.handle_event(positive, 1.0)
        controller.handle_event(negative, 1.0)

    assert controller.step(0.5) == before


@pytest.mark.parametrize(
    ("action", "field", "expected"),
    [
        ("increase_x_velocity", "x_vel", 0.3),
        ("decrease_x_velocity", "x_vel", -0.2),
        ("increase_y_velocity", "y_vel", 0.1),
        ("decrease_y_velocity", "y_vel", -0.1),
        ("increase_yaw_velocity", "yaw_vel", 0.2),
        ("decrease_yaw_velocity", "yaw_vel", -0.2),
        ("increase_height", "height", 1.0),
        ("decrease_height", "height", 0.3),
    ],
)
def test_each_command_is_clamped_to_its_training_bounds(action, field, expected):
    module = load_module()
    controller = make_controller(module)
    controller.handle_event(action, 1.0)
    assert controller.step(10.0)[field] == pytest.approx(expected)


def test_unknown_and_repeated_events_are_idempotent():
    module = load_module()
    controller = make_controller(module)
    controller.handle_event("unknown", 1.0)
    controller.handle_event(module.INCREASE_X_VELOCITY, 0.0)
    assert controller.step(0.1) == make_controller(module).commands


@pytest.mark.parametrize("dt", [0.0, -0.1, math.nan, math.inf])
def test_step_rejects_non_positive_or_non_finite_dt(dt):
    module = load_module()
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        make_controller(module).step(dt)
```

- [ ] **步骤 6：补全构造参数校验并保持 GREEN**

先追加会因当前构造函数缺少校验而失败的测试：

```python
@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("initial", "height", math.nan, "initial height"),
        ("initial", "x_vel", 0.31, "initial x_vel"),
        ("bounds", "x_vel", (0.3, -0.2), "bounds x_vel"),
        ("bounds", "height", (0.3, math.inf), "bounds height"),
        ("rates", "yaw_vel", -0.1, "rate yaw_vel"),
        ("rates", "height", math.nan, "rate height"),
    ],
)
def test_constructor_rejects_invalid_configuration(section, field, value, message):
    module = load_module()
    initial = {"x_vel": 0.0, "y_vel": 0.0, "yaw_vel": 0.0, "height": 0.6}
    bounds = {
        "x_vel": (-0.2, 0.3),
        "y_vel": (-0.1, 0.1),
        "yaw_vel": (-0.2, 0.2),
        "height": (0.3, 1.0),
    }
    rates = dict(module.DEFAULT_RATES)
    values = {"initial": initial, "bounds": bounds, "rates": rates}
    values[section][field] = value

    with pytest.raises(ValueError, match=message):
        module.KeyboardCommandController(
            initial=initial,
            bounds=bounds,
            rates=rates,
        )
```

运行该测试并确认因未抛出对应 `ValueError` 而失败：

```bash
pytest -q tests/test_elf3_keyboard_command.py::test_constructor_rejects_invalid_configuration
```

然后将构造函数替换为以下实现：

```python
def __init__(self, *, initial, bounds, rates=None):
    selected_rates = DEFAULT_RATES if rates is None else rates
    self._commands = {}
    self._bounds = {}
    self._rates = {}
    for field in COMMAND_FIELDS:
        initial_value = float(initial[field])
        if not math.isfinite(initial_value):
            raise ValueError(f"initial {field} must be finite")

        lower, upper = (float(value) for value in bounds[field])
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            raise ValueError(f"bounds {field} must be finite and ordered")
        if not lower <= initial_value <= upper:
            raise ValueError(f"initial {field} must be within bounds")

        rate = float(selected_rates[field])
        if not math.isfinite(rate) or rate < 0.0:
            raise ValueError(f"rate {field} must be finite and non-negative")

        self._commands[field] = initial_value
        self._bounds[field] = (lower, upper)
        self._rates[field] = rate
    self._pressed = set()
```

运行：

```bash
pytest -q tests/test_elf3_keyboard_command.py
```

预期：全部通过。

- [ ] **步骤 7：提交控制器**

```bash
git add tests/test_elf3_keyboard_command.py \
  HomieRL/legged_gym/legged_gym/utils/keyboard_command.py
git commit -m "feat: add ELF3 keyboard command controller"
```

## 任务 2：让 `BaseTask` 转发自定义 viewer 动作

**文件：**

- 修改：`HomieRL/legged_gym/legged_gym/envs/base/base_task.py`
- 修改：`tests/test_elf3_homie_static.py`

- [ ] **步骤 1：编写 viewer 转发接口的失败测试**

在静态测试中追加：

```python
BASE_TASK = LEGGED_GYM / "legged_gym" / "envs" / "base" / "base_task.py"


def test_base_task_owns_and_forwards_viewer_keyboard_events_once():
    source = BASE_TASK.read_text()

    assert "self._viewer_action_handlers = {}" in source
    assert "def register_viewer_keyboard_action(" in source
    assert "self.gym.subscribe_viewer_keyboard_event(" in source
    assert "handler = self._viewer_action_handlers.get(evt.action)" in source
    assert "handler(evt.value)" in source
    assert source.count("query_viewer_action_events(self.viewer)") == 1
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：

```bash
pytest -q tests/test_elf3_homie_static.py::test_base_task_owns_and_forwards_viewer_keyboard_events_once
```

预期：因注册接口和处理器字典不存在而失败。

- [ ] **步骤 3：实现最小注册和事件分发接口**

在 viewer 初始化前建立处理器字典，并新增方法：

```python
self._viewer_action_handlers = {}


def register_viewer_keyboard_action(self, key, action, handler):
    if self.viewer is None:
        return False
    if not callable(handler):
        raise TypeError("viewer action handler must be callable")
    if action in ("QUIT", "toggle_viewer_sync") or action in self._viewer_action_handlers:
        raise ValueError(f"viewer action is already registered: {action}")
    self.gym.subscribe_viewer_keyboard_event(self.viewer, key, action)
    self._viewer_action_handlers[action] = handler
    return True
```

在 `render()` 已有内建事件分支之后转发自定义事件：

```python
else:
    handler = self._viewer_action_handlers.get(evt.action)
    if handler is not None:
        handler(evt.value)
```

- [ ] **步骤 4：运行目标测试和基础静态回归**

运行：

```bash
pytest -q tests/test_elf3_homie_static.py
```

预期：全部通过，且事件队列仍只查询一次。

- [ ] **步骤 5：提交 viewer 事件转发**

```bash
git add HomieRL/legged_gym/legged_gym/envs/base/base_task.py \
  tests/test_elf3_homie_static.py
git commit -m "feat: forward custom viewer keyboard actions"
```

## 任务 3：接入 `play.py` 动态四维命令

**文件：**

- 修改：`HomieRL/legged_gym/legged_gym/scripts/play.py`
- 修改：`tests/test_elf3_homie_static.py`

- [ ] **步骤 1：编写八键订阅、范围和同步顺序的失败测试**

追加静态集成测试：

```python
def test_elf3_play_registers_keyboard_velocity_and_height_controls():
    source = PLAY_SCRIPT.read_text()

    bindings = {
        "gymapi.KEY_W": "INCREASE_X_VELOCITY",
        "gymapi.KEY_S": "DECREASE_X_VELOCITY",
        "gymapi.KEY_A": "INCREASE_Y_VELOCITY",
        "gymapi.KEY_D": "DECREASE_Y_VELOCITY",
        "gymapi.KEY_Q": "INCREASE_YAW_VELOCITY",
        "gymapi.KEY_E": "DECREASE_YAW_VELOCITY",
        "gymapi.KEY_R": "INCREASE_HEIGHT",
        "gymapi.KEY_F": "DECREASE_HEIGHT",
    }
    for key, action in bindings.items():
        assert f"({key}, {action})" in source
    assert "KeyboardCommandController(" in source
    assert "env.register_viewer_keyboard_action(" in source


def test_elf3_play_clamps_keyboard_commands_to_training_ranges():
    source = PLAY_SCRIPT.read_text()

    for range_name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
        assert f'"{range_name}"' in source
    assert '"height": (training_height_min, training_height_max)' in source


def test_elf3_play_updates_keyboard_command_before_policy_inference():
    source = PLAY_SCRIPT.read_text()

    assert "keyboard_command = keyboard_controller.step(env.dt)" in source
    assert source.index("keyboard_command = keyboard_controller.step(env.dt)") < source.index("set_policy_commands(")
    assert source.index("set_policy_commands(") < source.index("actions = policy(")
```

- [ ] **步骤 2：运行新增测试并确认 RED**

运行：

```bash
pytest -q \
  tests/test_elf3_homie_static.py::test_elf3_play_registers_keyboard_velocity_and_height_controls \
  tests/test_elf3_homie_static.py::test_elf3_play_clamps_keyboard_commands_to_training_ranges \
  tests/test_elf3_homie_static.py::test_elf3_play_updates_keyboard_command_before_policy_inference
```

预期：因 `play.py` 尚未建立控制器和键位绑定而失败。

- [ ] **步骤 3：导入控制器并定义键位绑定**

在 `play.py` 中显式导入 `gymapi` 和控制器公开常量：

```python
from isaacgym import gymapi
from legged_gym.utils.keyboard_command import (
    DECREASE_HEIGHT,
    DECREASE_X_VELOCITY,
    DECREASE_Y_VELOCITY,
    DECREASE_YAW_VELOCITY,
    INCREASE_HEIGHT,
    INCREASE_X_VELOCITY,
    INCREASE_Y_VELOCITY,
    INCREASE_YAW_VELOCITY,
    KeyboardCommandController,
)


KEYBOARD_BINDINGS = (
    (gymapi.KEY_W, INCREASE_X_VELOCITY),
    (gymapi.KEY_S, DECREASE_X_VELOCITY),
    (gymapi.KEY_A, INCREASE_Y_VELOCITY),
    (gymapi.KEY_D, DECREASE_Y_VELOCITY),
    (gymapi.KEY_Q, INCREASE_YAW_VELOCITY),
    (gymapi.KEY_E, DECREASE_YAW_VELOCITY),
    (gymapi.KEY_R, INCREASE_HEIGHT),
    (gymapi.KEY_F, DECREASE_HEIGHT),
)
```

- [ ] **步骤 4：建立训练边界和控制器并注册事件**

在配置解析完成后，阶段存在时使用阶段速度范围，否则使用环境命令范围：

```python
velocity_bounds = stage or {
    "lin_vel_x": env_cfg.commands.ranges.lin_vel_x,
    "lin_vel_y": env_cfg.commands.ranges.lin_vel_y,
    "ang_vel_yaw": env_cfg.commands.ranges.ang_vel_yaw,
}
keyboard_controller = KeyboardCommandController(
    initial={
        "x_vel": play_command["x_vel"],
        "y_vel": play_command["y_vel"],
        "yaw_vel": play_command["yaw_vel"],
        "height": height_start,
    },
    bounds={
        "x_vel": velocity_bounds["lin_vel_x"],
        "y_vel": velocity_bounds["lin_vel_y"],
        "yaw_vel": velocity_bounds["ang_vel_yaw"],
        "height": (training_height_min, training_height_max),
    },
)
```

环境创建后注册按键。headless 时 `register_viewer_keyboard_action()` 返回 `False`，无需单独分支：

```python
for key, action in KEYBOARD_BINDINGS:
    env.register_viewer_keyboard_action(
        key, action, keyboard_controller.handle_event
    )
```

- [ ] **步骤 5：在每步推理前同步动态命令**

循环开始先推进控制器。默认和 `walk` 模式使用控制器高度，自动下蹲模式继续使用轨迹高度：

```python
keyboard_command = keyboard_controller.step(env.dt)
command_height = keyboard_command["height"]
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

set_policy_commands(
    commands=env.commands,
    actor_obs=obs,
    actor_proprioceptive_obs_length=env.actor_proprioceptive_obs_length,
    one_step_obs=env.num_one_step_obs,
    command_scale=env.commands_scale,
    x_vel=keyboard_command["x_vel"],
    y_vel=keyboard_command["y_vel"],
    yaw_vel=keyboard_command["yaw_vel"],
    height=command_height,
)
```

删除循环内对固定 `play_command` 三种速度的写入，但保留 `resolve_play_command()` 的初始值与参数校验。

- [ ] **步骤 6：运行控制器、推理模式和静态集成测试**

运行：

```bash
pytest -q \
  tests/test_elf3_keyboard_command.py \
  tests/test_elf3_inference_mode.py \
  tests/test_elf3_height_trajectory.py \
  tests/test_elf3_homie_static.py
```

预期：全部通过。

- [ ] **步骤 7：执行语法和补丁检查**

运行：

```bash
python -m py_compile \
  HomieRL/legged_gym/legged_gym/utils/keyboard_command.py \
  HomieRL/legged_gym/legged_gym/envs/base/base_task.py \
  HomieRL/legged_gym/legged_gym/scripts/play.py
git diff --check
```

预期：两个命令均退出码为 `0`，无输出。

- [ ] **步骤 8：提交推理集成**

```bash
git add HomieRL/legged_gym/legged_gym/scripts/play.py \
  tests/test_elf3_homie_static.py
git commit -m "feat: control ELF3 inference commands from keyboard"
```

## 任务 4：更新使用文档并完成回归验证

**文件：**

- 修改：`README.md`
- 修改：`docs/elf3_homie.md`
- 修改：`tests/test_elf3_homie_static.py`

- [ ] **步骤 1：编写键盘使用文档的失败测试**

追加测试，要求两个正式说明文件都包含键位和 headless 行为：

```python
def test_elf3_docs_describe_keyboard_inference_controls():
    for path in (ROOT / "README.md", ROOT / "docs" / "elf3_homie.md"):
        source = path.read_text()
        for keys in ("W/S", "A/D", "Q/E", "R/F"):
            assert keys in source, path
        assert "viewer" in source, path
        assert "headless" in source, path
        assert "0.30" in source and "1.00" in source, path
```

- [ ] **步骤 2：运行文档测试并确认 RED**

运行：

```bash
pytest -q tests/test_elf3_homie_static.py::test_elf3_docs_describe_keyboard_inference_controls
```

预期：至少一个正式说明文件缺少完整键位或 headless 说明，测试失败。

- [ ] **步骤 3：更新两份推理说明**

在 ELF3 `play.py` 命令示例之后加入内容等价的中文说明：

```markdown
推理 viewer 获得键盘焦点后，可按住以下按键连续调整命令，松开后保持当前值：

- `W/S`：增加/减少前后速度。
- `A/D`：增加向左/向右速度。
- `Q/E`：增加向左/向右转向速度。
- `R/F`：升高/降低目标高度。

速度会限制在当前 `--command_stage` 的训练范围内，目标高度限制在 `0.30～1.00 m`。启动参数决定初始命令；`--headless` 没有 viewer 键盘输入，继续使用固定初始命令。自动 `crouch` 轨迹期间 `R/F` 不覆盖轨迹高度。
```

- [ ] **步骤 4：运行完整仓库测试**

运行：

```bash
pytest -q
```

预期：全部测试通过，无失败或错误。

- [ ] **步骤 5：执行最终语法、补丁和工作区检查**

运行：

```bash
python -m py_compile \
  HomieRL/legged_gym/legged_gym/utils/keyboard_command.py \
  HomieRL/legged_gym/legged_gym/envs/base/base_task.py \
  HomieRL/legged_gym/legged_gym/scripts/play.py
git diff --check
git status --short
```

预期：语法与补丁检查退出码为 `0`；状态仅包含本任务改动以及任务开始前已存在的未跟踪 `elf3-runtime-export.iR2C5C/`、`run_command.md`。

- [ ] **步骤 6：提交文档与最终测试**

```bash
git add README.md docs/elf3_homie.md tests/test_elf3_homie_static.py
git commit -m "docs: describe ELF3 keyboard inference controls"
```

## 人工验收

自动测试完成后，在可用 Isaac Gym 图形环境和目标 checkpoint 上运行仓库现有 ELF3 `play.py` 示例，点击 viewer 获取焦点并依次验证：

1. 按住 `W/S` 时前后速度连续改变，松开后保持。
2. 按住 `A/D` 时左右速度连续改变，松开后保持。
3. 按住 `Q/E` 时转向速度连续改变，松开后保持。
4. 按住 `R/F` 时目标高度连续改变，松开后保持。
5. 长按各键后命令停在当前阶段速度边界或 `0.30～1.00 m` 高度边界。
6. 同时按住同轴反向键时对应命令保持不变。
7. `Esc` 仍退出 viewer，`V` 仍切换 viewer 同步。
8. 使用 `--headless` 启动时不因键盘控制初始化而报错。

该人工验收依赖本机 Isaac Gym viewer、CUDA 和有效 checkpoint；若当前环境不具备条件，交付时必须明确记录未执行项，不能以静态测试替代人工交互结论。
