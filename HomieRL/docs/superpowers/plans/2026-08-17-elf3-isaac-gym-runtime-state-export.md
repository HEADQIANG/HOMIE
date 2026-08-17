# ELF3 Isaac Gym 运行时状态导出实施计划

> **For agentic workers:** 必须使用 `subagent-driven-development`（推荐）或 `executing-plans` 逐项实施本计划，并使用复选框跟踪步骤。

**目标：** 为 ELF3 的 Isaac Gym `play.py` 增加 env 0 运行时刚体属性、reset 后姿态和逐 control step 接触状态导出。

**架构：** 新增独立的 `runtime_state_exporter.py`，把 actor 属性回读、tensor 快照转换、校验和 JSON/JSONL 生命周期封装在一个只读导出器中。`play.py` 只通过 `--runtime_export_dir` 选择性创建导出器，并在 `env.reset()` 与每次 `env.step()` 后调用，不把文件 I/O 放入 `LeggedRobot`。

**技术栈：** Python 3.8、PyTorch、Isaac Gym actor API、JSON、JSON Lines、pytest

---

## 文件职责

- 新建 `HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py`：env 0 数据读取、结构化转换、校验、snapshot 原子发布和 contact trace 流式写入。
- 新建 `HomieRL/legged_gym/tests/test_runtime_state_exporter.py`：使用 fake gym 与 CPU tensor 覆盖矩阵方向、状态字段、接触阈值、错误路径和文件生命周期。
- 修改 `HomieRL/legged_gym/legged_gym/scripts/play.py`：新增 opt-in CLI，并在 reset 和 policy step 的正确时机调用导出器。
- 参考 `HomieRL/docs/superpowers/specs/2026-08-17-elf3-isaac-gym-runtime-state-export-design.md`：字段、单位、时序和验收标准的权威设计。

### 任务 1：回读运行时刚体属性与 reset 后姿态

**文件：**

- 新建：`HomieRL/legged_gym/tests/test_runtime_state_exporter.py`
- 新建：`HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py`

- [ ] **步骤 1：先写刚体属性和 reset 状态的失败测试**

新测试文件先建立以下 fake 环境。`Mat33.x/y/z` 按 PhysX `PxMat33` 语义表示三列，必须用非对称矩阵阻止误转置：

```python
import importlib
import json
import math
import os
import sys
import types
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class Mat33:
    def __init__(self, rows):
        self.x = Vec3(rows[0][0], rows[1][0], rows[2][0])
        self.y = Vec3(rows[0][1], rows[1][1], rows[2][1])
        self.z = Vec3(rows[0][2], rows[1][2], rows[2][2])


class RigidBodyProperty:
    def __init__(self, mass, com, inertia):
        self.mass = mass
        self.com = Vec3(*com)
        self.inertia = Mat33(inertia)


class FakeGym:
    def __init__(self, properties):
        self.properties = properties
        self.calls = []

    def get_actor_rigid_body_properties(self, env_handle, actor_handle):
        self.calls.append((env_handle, actor_handle))
        return self.properties


def make_env():
    properties = [
        RigidBodyProperty(
            2.0, [0.1, 0.2, 0.3],
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        ),
        RigidBodyProperty(
            3.5, [-0.1, -0.2, -0.3],
            [[10.0, 11.0, 12.0], [13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
        ),
    ]
    env = types.SimpleNamespace(
        num_envs=2,
        num_bodies=2,
        num_dof=2,
        body_names=["l_ankle_x_link", "r_ankle_x_link"],
        dof_names=["l_ankle_x_joint", "r_ankle_x_joint"],
        envs=["env-0", "env-1"],
        actor_handles=["actor-0", "actor-1"],
        gym=FakeGym(properties),
        root_states=torch.tensor([
            [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            [101.0, 102.0, 103.0, 0.0, 0.0, 0.0, 1.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
        ]),
        dof_pos=torch.tensor([[0.25, -0.5], [10.0, 20.0]]),
        dof_vel=torch.tensor([[1.25, -1.5], [30.0, 40.0]]),
        rigid_body_states=torch.tensor([
            [
                [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 0.1, 0.2, 0.3, 0.9, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            ],
            [[100.0] * 13, [200.0] * 13],
        ]),
        contact_forces=torch.tensor([
            [[0.6, 0.8, 0.0], [0.0, 0.0, 2.0]],
            [[100.0, 100.0, 100.0], [200.0, 200.0, 200.0]],
        ]),
        feet_indices=torch.tensor([1, 0]),
        contact_filt=torch.tensor([[True, False], [False, False]]),
        reset_buf=torch.tensor([0, 1]),
        dt=0.02,
    )
    return env
```

随后加入有效数据和失败数据测试：

```python
def test_reads_env_zero_runtime_properties_and_reset_state():
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    env = make_env()

    properties, total_mass = module.read_rigid_body_properties(env)
    reset_state = module.read_reset_state(env)

    assert env.gym.calls == [("env-0", "actor-0")]
    assert total_mass == pytest.approx(5.5)
    assert properties[0] == {
        "name": "l_ankle_x_link",
        "mass_kg": 2.0,
        "com_link_m": [0.1, 0.2, 0.3],
        "inertia_link_kg_m2": [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ],
    }
    assert properties[1]["inertia_link_kg_m2"] == [
        [10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0],
        [16.0, 17.0, 18.0],
    ]
    assert reset_state["base"]["position_world_m"] == [1.0, 2.0, 3.0]
    assert reset_state["base"]["orientation_world_xyzw"] == pytest.approx(
        [0.1, 0.2, 0.3, 0.9]
    )
    assert reset_state["base"]["linear_velocity_world_m_s"] == [4.0, 5.0, 6.0]
    assert reset_state["base"]["angular_velocity_world_rad_s"] == [7.0, 8.0, 9.0]
    assert reset_state["dofs"] == [
        {"name": "l_ankle_x_joint", "position_rad": 0.25, "velocity_rad_s": 1.25},
        {"name": "r_ankle_x_joint", "position_rad": -0.5, "velocity_rad_s": -1.5},
    ]
    assert reset_state["rigid_bodies"][1]["name"] == "r_ankle_x_link"
    assert reset_state["rigid_bodies"][1]["position_world_m"] == [9.0, 10.0, 11.0]


@pytest.mark.parametrize(
    ("mutation", "function_name", "message"),
    [
        (lambda env: setattr(env, "body_names", ["only-one"]), "properties", "body_names"),
        (lambda env: setattr(env, "dof_vel", torch.zeros(2, 3)), "state", "dof_vel"),
        (lambda env: env.root_states.__setitem__((0, 0), math.nan), "state", "root_states"),
    ],
)
def test_runtime_state_rejects_names_shapes_and_non_finite_values(
    mutation, function_name, message
):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    env = make_env()
    mutation(env)

    with pytest.raises(ValueError, match=message):
        if function_name == "properties":
            module.read_rigid_body_properties(env)
        else:
            module.read_reset_state(env)
```

- [ ] **步骤 2：运行测试并确认 RED**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
```

预期：测试收集成功，但因 `legged_gym.utils.runtime_state_exporter` 不存在而失败。

- [ ] **步骤 3：实现最小的属性与姿态读取函数**

新模块内容先实现以下边界：

```python
import math

ENV_ID = 0


def _finite_float(value, field):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {result}")
    return result


def _vec3(value, field):
    return [
        _finite_float(value.x, f"{field}.x"),
        _finite_float(value.y, f"{field}.y"),
        _finite_float(value.z, f"{field}.z"),
    ]


def _mat33_rows(value, field):
    columns = [
        _vec3(value.x, f"{field}.x"),
        _vec3(value.y, f"{field}.y"),
        _vec3(value.z, f"{field}.z"),
    ]
    return [[columns[column][row] for column in range(3)] for row in range(3)]


def _require_shape(tensor, expected, field):
    actual = tuple(tensor.shape)
    if actual != tuple(expected):
        raise ValueError(f"{field} shape must be {tuple(expected)}, got {actual}")


def _finite_tensor_rows(tensor, field):
    def convert(value, path):
        if isinstance(value, list):
            return [convert(item, f"{path}[{index}]") for index, item in enumerate(value)]
        return _finite_float(value, path)

    return convert(tensor.detach().cpu().tolist(), field)


def read_rigid_body_properties(env):
    names = list(env.body_names)
    properties = env.gym.get_actor_rigid_body_properties(
        env.envs[ENV_ID], env.actor_handles[ENV_ID]
    )
    if len(properties) != len(names):
        raise ValueError(
            f"body_names and rigid body properties length differ: {len(names)} != {len(properties)}"
        )
    result = []
    total_mass = 0.0
    for index, (name, prop) in enumerate(zip(names, properties)):
        mass = _finite_float(prop.mass, f"rigid_body_properties[{index}].mass")
        total_mass += mass
        result.append({
            "name": name,
            "mass_kg": mass,
            "com_link_m": _vec3(prop.com, f"rigid_body_properties[{index}].com"),
            "inertia_link_kg_m2": _mat33_rows(
                prop.inertia, f"rigid_body_properties[{index}].inertia"
            ),
        })
    return result, _finite_float(total_mass, "total_mass_kg")


def _state_13(values):
    return {
        "position_world_m": values[0:3],
        "orientation_world_xyzw": values[3:7],
        "linear_velocity_world_m_s": values[7:10],
        "angular_velocity_world_rad_s": values[10:13],
    }


def read_reset_state(env):
    names = list(env.body_names)
    dof_names = list(env.dof_names)
    _require_shape(env.root_states, (env.num_envs, 13), "root_states")
    _require_shape(env.dof_pos, (env.num_envs, len(dof_names)), "dof_pos")
    _require_shape(env.dof_vel, (env.num_envs, len(dof_names)), "dof_vel")
    _require_shape(env.rigid_body_states, (env.num_envs, len(names), 13), "rigid_body_states")
    root = _finite_tensor_rows(env.root_states[ENV_ID], "root_states[0]")
    positions = _finite_tensor_rows(env.dof_pos[ENV_ID], "dof_pos[0]")
    velocities = _finite_tensor_rows(env.dof_vel[ENV_ID], "dof_vel[0]")
    bodies = _finite_tensor_rows(env.rigid_body_states[ENV_ID], "rigid_body_states[0]")
    return {
        "base": _state_13(root),
        "dofs": [
            {"name": name, "position_rad": positions[index], "velocity_rad_s": velocities[index]}
            for index, name in enumerate(dof_names)
        ],
        "rigid_bodies": [
            {"name": name, **_state_13(bodies[index])}
            for index, name in enumerate(names)
        ],
    }
```

- [ ] **步骤 4：运行测试并确认 GREEN**

重复步骤 2 的命令。预期：有效数据测试与三个错误分支全部通过。

- [ ] **步骤 5：提交任务 1**

```bash
git add HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
git commit -m "feat: capture ELF3 runtime rigid-body state"
```

### 任务 2：生成全刚体接触记录

**文件：**

- 修改：`HomieRL/legged_gym/tests/test_runtime_state_exporter.py`
- 修改：`HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py`

- [ ] **步骤 1：先写接触边界与脚部名称映射测试**

```python
def test_contact_record_uses_all_bodies_strict_threshold_and_named_foot_filter():
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    record = module.read_contact_state(
        make_env(), step=0, phase="post_reset", contact_threshold_n=1.0
    )

    assert record["step"] == 0
    assert record["time_s"] == 0.0
    assert record["phase"] == "post_reset"
    assert record["reset_occurred"] is False
    assert record["bodies"][0]["magnitude_n"] == pytest.approx(1.0)
    assert record["bodies"][0]["in_contact"] is False
    assert record["bodies"][1] == {
        "name": "r_ankle_x_link",
        "net_force_world_n": [0.0, 0.0, 2.0],
        "magnitude_n": 2.0,
        "in_contact": True,
    }
    assert record["feet_contact_filt"] == {
        "r_ankle_x_link": True,
        "l_ankle_x_link": False,
    }


def test_contact_record_uses_policy_step_time_and_actual_reset_buffer():
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    env = make_env()
    env.reset_buf[0] = 1
    record = module.read_contact_state(
        env, step=3, phase="policy_step", contact_threshold_n=1.0
    )
    assert record["time_s"] == pytest.approx(0.06)
    assert record["reset_occurred"] is True


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda env: setattr(env, "contact_forces", torch.zeros(2, 3, 3)), "contact_forces"),
        (lambda env: setattr(env, "feet_indices", torch.tensor([0, 0])), "feet_indices"),
        (lambda env: env.contact_forces.__setitem__((0, 0, 0), math.inf), "contact_forces"),
    ],
)
def test_contact_record_rejects_invalid_dimensions_indices_and_values(mutation, message):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    env = make_env()
    mutation(env)
    with pytest.raises(ValueError, match=message):
        module.read_contact_state(
            env, step=1, phase="policy_step", contact_threshold_n=1.0
        )
```

- [ ] **步骤 2：运行新增测试并确认 RED**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py -k contact_record
```

预期：因 `read_contact_state` 尚不存在而失败。

- [ ] **步骤 3：实现接触记录读取**

```python
def _positive_finite_float(value, field):
    result = _finite_float(value, field)
    if result <= 0.0:
        raise ValueError(f"{field} must be positive, got {result}")
    return result


def read_contact_state(env, *, step, phase, contact_threshold_n=1.0):
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be an integer >= 0, got {step!r}")
    if phase not in ("post_reset", "policy_step"):
        raise ValueError(f"invalid phase: {phase!r}")
    threshold = _positive_finite_float(contact_threshold_n, "contact_threshold_n")
    control_dt = _positive_finite_float(env.dt, "control_dt_s")
    names = list(env.body_names)
    _require_shape(env.contact_forces, (env.num_envs, len(names), 3), "contact_forces")
    foot_indices = [int(value) for value in env.feet_indices.detach().cpu().tolist()]
    if len(set(foot_indices)) != len(foot_indices):
        raise ValueError(f"feet_indices must be unique, got {foot_indices}")
    if any(index < 0 or index >= len(names) for index in foot_indices):
        raise ValueError(f"feet_indices out of range for {len(names)} bodies")
    _require_shape(env.contact_filt, (env.num_envs, len(foot_indices)), "contact_filt")
    _require_shape(env.reset_buf, (env.num_envs,), "reset_buf")
    force_tensor = env.contact_forces[ENV_ID].detach()
    magnitude_tensor = force_tensor.norm(dim=-1)
    forces = _finite_tensor_rows(force_tensor, "contact_forces[0]")
    magnitudes = _finite_tensor_rows(magnitude_tensor, "contact_magnitudes[0]")
    contacts = (magnitude_tensor > threshold).cpu().tolist()
    filtered = env.contact_filt[ENV_ID].detach().cpu().tolist()
    bodies = []
    for index, (name, force) in enumerate(zip(names, forces)):
        bodies.append({
            "name": name,
            "net_force_world_n": force,
            "magnitude_n": magnitudes[index],
            "in_contact": bool(contacts[index]),
        })
    return {
        "step": step,
        "time_s": _finite_float(step * control_dt, "time_s"),
        "phase": phase,
        "reset_occurred": bool(env.reset_buf[ENV_ID].detach().cpu().item()),
        "bodies": bodies,
        "feet_contact_filt": {
            names[body_index]: bool(filtered[filter_index])
            for filter_index, body_index in enumerate(foot_indices)
        },
    }
```

- [ ] **步骤 4：运行完整导出器测试并确认 GREEN**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
```

预期：任务 1 和任务 2 的全部测试通过。

- [ ] **步骤 5：提交任务 2**

```bash
git add HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
git commit -m "feat: capture ELF3 runtime contacts"
```

### 任务 3：实现 snapshot 与 JSONL 文件生命周期

**文件：**

- 修改：`HomieRL/legged_gym/tests/test_runtime_state_exporter.py`
- 修改：`HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py`

- [ ] **步骤 1：先写正常写入、覆盖保护和异常关闭测试**

```python
def test_exporter_writes_snapshot_first_contact_and_policy_steps(tmp_path):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    env = make_env()
    with module.RuntimeStateExporter(env, tmp_path, task="elf3") as runtime_exporter:
        snapshot = runtime_exporter.capture_reset_snapshot()
        env.contact_forces[0, 0] = torch.tensor([0.0, 0.0, 3.0])
        runtime_exporter.record_contact_step(1)
        assert len((tmp_path / "contact_trace.jsonl").read_text().splitlines()) == 2

    written = json.loads((tmp_path / "runtime_snapshot.json").read_text())
    trace = [
        json.loads(line)
        for line in (tmp_path / "contact_trace.jsonl").read_text().splitlines()
    ]
    assert written == snapshot
    assert written["schema_version"] == 1
    assert written["task"] == "elf3"
    assert written["env_id"] == 0
    assert written["control_dt_s"] == 0.02
    assert written["contact_threshold_n"] == 1.0
    assert written["total_mass_kg"] == 5.5
    assert trace[0] == written["first_contact"]
    assert [record["step"] for record in trace] == [0, 1]
    assert trace[1]["bodies"][0]["magnitude_n"] == 3.0


@pytest.mark.parametrize("name", ["runtime_snapshot.json", "contact_trace.jsonl"])
def test_exporter_refuses_to_overwrite_existing_targets(tmp_path, name):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    (tmp_path / name).write_text("existing\n")
    with pytest.raises(FileExistsError, match=name):
        with module.RuntimeStateExporter(make_env(), tmp_path, task="elf3"):
            pass
    assert (tmp_path / name).read_text() == "existing\n"


def test_exporter_rejects_skipped_steps_and_closes_on_exception(tmp_path):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    runtime_exporter = None
    with pytest.raises(RuntimeError, match="boom"):
        with module.RuntimeStateExporter(make_env(), tmp_path, task="elf3") as runtime_exporter:
            runtime_exporter.capture_reset_snapshot()
            with pytest.raises(ValueError, match="expected step 1"):
                runtime_exporter.record_contact_step(2)
            raise RuntimeError("boom")
    assert runtime_exporter._trace_file.closed


def test_snapshot_publish_failure_leaves_no_output_or_temp(tmp_path, monkeypatch):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")

    def fail_link(source, target):
        raise OSError("link failed")

    monkeypatch.setattr(module.os, "link", fail_link)
    with module.RuntimeStateExporter(make_env(), tmp_path, task="elf3") as runtime_exporter:
        with pytest.raises(OSError, match="link failed"):
            runtime_exporter.capture_reset_snapshot()
    assert not (tmp_path / "runtime_snapshot.json").exists()
    assert not (tmp_path / "contact_trace.jsonl").exists()
    assert list(tmp_path.glob(".runtime_snapshot.json.*.tmp")) == []


def test_exporter_rejects_other_tasks_and_invalid_control_dt(tmp_path):
    module = importlib.import_module("legged_gym.utils.runtime_state_exporter")
    with pytest.raises(ValueError, match="only supports elf3"):
        module.RuntimeStateExporter(make_env(), tmp_path, task="g1")
    env = make_env()
    env.dt = 0.0
    with pytest.raises(ValueError, match="control_dt_s"):
        module.RuntimeStateExporter(env, tmp_path, task="elf3")
```

- [ ] **步骤 2：运行文件测试并确认 RED**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py \
  -k 'exporter or snapshot_publish'
```

预期：因 `RuntimeStateExporter` 尚不存在而失败。

- [ ] **步骤 3：实现拒绝覆盖的原子发布和流式导出器**

在模块顶部补充：

```python
import json
import os
import tempfile
from pathlib import Path
```

在模块中加入：

```python
SCHEMA_VERSION = 1
SNAPSHOT_NAME = "runtime_snapshot.json"
TRACE_NAME = "contact_trace.jsonl"


def _write_json_exclusive_atomic(path, payload):
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, sort_keys=True, indent=2, allow_nan=False)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.link(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


class RuntimeStateExporter:
    def __init__(self, env, output_dir, *, task="elf3", contact_threshold_n=1.0):
        if task != "elf3":
            raise ValueError(f"runtime state export only supports elf3, got {task!r}")
        self.env = env
        self.output_dir = Path(output_dir)
        self.snapshot_path = self.output_dir / SNAPSHOT_NAME
        self.trace_path = self.output_dir / TRACE_NAME
        self.task = task
        self.contact_threshold_n = _positive_finite_float(
            contact_threshold_n, "contact_threshold_n"
        )
        self.control_dt_s = _positive_finite_float(env.dt, "control_dt_s")
        self._entered = False
        self._snapshot_written = False
        self._last_step = None
        self._trace_file = None

    def __enter__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.snapshot_path, self.trace_path):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite existing {path.name}: {path}")
        self._entered = True
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.close()
        return False

    def _require_entered(self):
        if not self._entered:
            raise RuntimeError("RuntimeStateExporter must be used as a context manager")

    def capture_reset_snapshot(self):
        self._require_entered()
        if self._snapshot_written:
            raise RuntimeError("reset snapshot has already been captured")
        properties, total_mass = read_rigid_body_properties(self.env)
        first_contact = read_contact_state(
            self.env,
            step=0,
            phase="post_reset",
            contact_threshold_n=self.contact_threshold_n,
        )
        snapshot = {
            "schema_version": SCHEMA_VERSION,
            "task": self.task,
            "env_id": ENV_ID,
            "control_dt_s": self.control_dt_s,
            "contact_threshold_n": self.contact_threshold_n,
            "rigid_body_properties": properties,
            "total_mass_kg": total_mass,
            "reset_state": read_reset_state(self.env),
            "first_contact": first_contact,
        }
        _write_json_exclusive_atomic(self.snapshot_path, snapshot)
        trace_file = None
        try:
            trace_file = self.trace_path.open("x", encoding="utf-8")
            self._write_trace_record(trace_file, first_contact)
        except Exception:
            if trace_file is not None:
                trace_file.close()
            raise
        self._trace_file = trace_file
        self._snapshot_written = True
        self._last_step = 0
        return snapshot

    @staticmethod
    def _write_trace_record(trace_file, record):
        trace_file.write(
            json.dumps(
                record, sort_keys=True, separators=(",", ":"), allow_nan=False
            ) + "\n"
        )
        trace_file.flush()

    def record_contact_step(self, step):
        self._require_entered()
        if not self._snapshot_written or self._trace_file is None:
            raise RuntimeError("capture_reset_snapshot must be called first")
        expected_step = self._last_step + 1
        if step != expected_step:
            raise ValueError(f"expected step {expected_step}, got {step}")
        record = read_contact_state(
            self.env,
            step=step,
            phase="policy_step",
            contact_threshold_n=self.contact_threshold_n,
        )
        self._write_trace_record(self._trace_file, record)
        self._last_step = step
        return record

    def close(self):
        if self._trace_file is not None and not self._trace_file.closed:
            self._trace_file.close()
        self._entered = False
```

- [ ] **步骤 4：运行完整导出器测试并确认 GREEN**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
```

预期：全部测试通过，失败发布不留下 snapshot、trace 或临时文件。

- [ ] **步骤 5：提交任务 3**

```bash
git add HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
git commit -m "feat: stream ELF3 runtime state exports"
```

### 任务 4：接入 ELF3 `play.py`

**文件：**

- 修改：`HomieRL/legged_gym/tests/test_runtime_state_exporter.py`
- 修改：`HomieRL/legged_gym/legged_gym/scripts/play.py`

- [ ] **步骤 1：先写 opt-in、任务限制和调用顺序测试**

```python
def test_play_runtime_export_is_elf3_only_opt_in_and_ordered_after_steps():
    source = (PROJECT_ROOT / "legged_gym" / "scripts" / "play.py").read_text()
    assert '"name": "--runtime_export_dir"' in source
    assert "runtime state export only supports --task elf3" in source
    reset_index = source.index("obs, _ = env.reset()")
    constructor_index = source.index("RuntimeStateExporter(", reset_index)
    snapshot_index = source.index("capture_reset_snapshot()", constructor_index)
    step_index = source.index("env.step(actions.detach())", snapshot_index)
    trace_index = source.index("record_contact_step(step + 1)", step_index)
    assert reset_index < constructor_index < snapshot_index < step_index < trace_index
    assert "nullcontext()" in source
```

- [ ] **步骤 2：运行接入测试并确认 RED**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py -k play_runtime_export
```

预期：因 `play.py` 尚未包含 CLI 与导出调用而失败。

- [ ] **步骤 3：新增 CLI、ELF3 限制和导出上下文**

导入：

```python
from contextlib import nullcontext
from legged_gym.utils.runtime_state_exporter import RuntimeStateExporter
```

在 `PLAY_CUSTOM_PARAMETERS` 末尾加入：

```python
    {
        "name": "--runtime_export_dir",
        "type": str,
        "default": None,
        "help": "Export env 0 runtime physics, reset state, and contact trace.",
    },
```

在 `play(args)` 读取任务配置前拒绝其他任务：

```python
    if args.runtime_export_dir is not None and args.task != "elf3":
        raise ValueError("runtime state export only supports --task elf3")
```

把现有 reset 和推理循环改为以下结构；循环内部命令设置、policy 推理和相机逻辑保持原顺序：

```python
    obs, _ = env.reset()
    export_context = (
        RuntimeStateExporter(env, args.runtime_export_dir, task=args.task)
        if args.runtime_export_dir is not None
        else nullcontext()
    )
    with export_context as runtime_exporter:
        if runtime_exporter is not None:
            runtime_exporter.capture_reset_snapshot()
        for step in range(10 * int(env.max_episode_length)):
            command_height = height_start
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
                x_vel=play_command["x_vel"],
                y_vel=play_command["y_vel"],
                yaw_vel=play_command["yaw_vel"],
                height=command_height,
            )
            actions = policy(obs.detach())
            obs, _, _, _, _, _, _ = env.step(actions.detach())
            if runtime_exporter is not None:
                runtime_exporter.record_contact_step(step + 1)
            if MOVE_CAMERA:
                camera_position += camera_vel * env.dt
                env.set_camera(camera_position, camera_position + camera_direction)
```

- [ ] **步骤 4：运行接入与现有推理测试并确认 GREEN**

```bash
conda run -n homie python -m pytest -q \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  tests/test_elf3_homie_static.py \
  tests/test_elf3_inference_mode.py \
  tests/test_elf3_height_trajectory.py
```

预期：全部通过，现有 stage、双推理模式和高度轨迹无回归。

- [ ] **步骤 5：提交任务 4**

```bash
git add HomieRL/legged_gym/legged_gym/scripts/play.py \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
git commit -m "feat: export ELF3 runtime state from play"
```

### 任务 5：完整回归与真实 Isaac Gym 验收

**文件：**

- 验证：`HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py`
- 验证：`HomieRL/legged_gym/legged_gym/scripts/play.py`
- 验证：`HomieRL/legged_gym/tests/test_runtime_state_exporter.py`

- [ ] **步骤 1：运行语法和补丁检查**

```bash
conda run -n homie python -m py_compile \
  HomieRL/legged_gym/legged_gym/utils/runtime_state_exporter.py \
  HomieRL/legged_gym/legged_gym/scripts/play.py \
  HomieRL/legged_gym/tests/test_runtime_state_exporter.py
git diff --check
```

预期：均以状态码 0 结束，无语法或空白错误。

- [ ] **步骤 2：运行完整 CPU 测试集**

```bash
conda run -n homie python -m pytest -q tests HomieRL/legged_gym/tests
```

预期：所有测试通过，无失败、错误或 warning summary。

- [ ] **步骤 3：用现有 H3 checkpoint 运行真实 env 0 导出**

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
ELF3_RUNTIME_EXPORT_DIR="$(mktemp -d /tmp/elf3-runtime-export.XXXXXX)"
cd HomieRL
conda run -n homie python legged_gym/legged_gym/scripts/play.py \
  --task elf3 \
  --num_envs 1 \
  --resume \
  --command_stage H3 \
  --load_run Aug14_10-43-52_elf3_dual_capability_H3 \
  --checkpoint 799 \
  --rl_device cuda:0 \
  --headless \
  --play_mode walk \
  --x_vel 0.2 \
  --y_vel 0.0 \
  --yaw_vel 0.0 \
  --freeze_upper_body \
  --runtime_export_dir "$ELF3_RUNTIME_EXPORT_DIR"
cd ..
```

预期：进程状态码为 0，正常加载 policy，并生成两个目标文件。

- [ ] **步骤 4：独立校验真实导出文件**

```bash
ELF3_RUNTIME_EXPORT_DIR="$ELF3_RUNTIME_EXPORT_DIR" \
  conda run --no-capture-output -n homie python - <<'PY'
import json
import math
import os
from pathlib import Path

output_dir = Path(os.environ["ELF3_RUNTIME_EXPORT_DIR"])
snapshot = json.loads((output_dir / "runtime_snapshot.json").read_text())
trace = [
    json.loads(line)
    for line in (output_dir / "contact_trace.jsonl").read_text().splitlines()
]

assert snapshot["task"] == "elf3"
assert snapshot["env_id"] == 0
assert snapshot["control_dt_s"] > 0.0
assert snapshot["contact_threshold_n"] == 1.0
assert len(snapshot["rigid_body_properties"]) == len(snapshot["reset_state"]["rigid_bodies"])
assert len(snapshot["reset_state"]["dofs"]) > 0
assert math.isclose(
    snapshot["total_mass_kg"],
    sum(body["mass_kg"] for body in snapshot["rigid_body_properties"]),
)
assert trace[0] == snapshot["first_contact"]
assert trace[0]["step"] == 0
assert trace[0]["phase"] == "post_reset"
assert [record["step"] for record in trace] == list(range(len(trace)))
body_count = len(snapshot["rigid_body_properties"])
assert all(len(record["bodies"]) == body_count for record in trace)

def floats(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from floats(child)
    elif isinstance(value, list):
        for child in value:
            yield from floats(child)
    elif isinstance(value, float):
        yield value

assert all(math.isfinite(value) for value in floats(snapshot))
assert all(math.isfinite(value) for record in trace for value in floats(record))
for record in trace:
    for body in record["bodies"]:
        magnitude = math.sqrt(sum(value * value for value in body["net_force_world_n"]))
        assert math.isclose(body["magnitude_n"], magnitude, rel_tol=1e-6, abs_tol=1e-6)
        assert body["in_contact"] is (body["magnitude_n"] > 1.0)

print(json.dumps({
    "output_dir": str(output_dir),
    "body_count": body_count,
    "dof_count": len(snapshot["reset_state"]["dofs"]),
    "trace_steps": len(trace),
    "total_mass_kg": snapshot["total_mass_kg"],
}, indent=2))
PY
```

预期：状态码为 0，并输出实际目录、body 数、DOF 数、trace step 数和总质量。

- [ ] **步骤 5：确认实现工作区与 opt-in 路径**

```bash
git diff HEAD~1 -- HomieRL/legged_gym/legged_gym/scripts/play.py
git status --short
```

预期：`RuntimeStateExporter` 构造与全部 CPU 拷贝只在 `args.runtime_export_dir is not None` 分支发生；工作区只包含已知用户文件，不包含未提交实现。
