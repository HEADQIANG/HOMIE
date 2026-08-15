# ELF3 Hold 模式 Sim2Sim 对齐实施计划

> **供 agentic worker 使用：** 必须使用 `subagent-driven-development`（推荐）或 `executing-plans` 按任务逐项执行。所有步骤使用复选框跟踪。

**目标：** 以 BXI `elf3_homie_29dof.xml` 为权威模型，使 HomieRL 从头训练一个观察 29 个关节、输出 12 维腿部 action 的 hold 策略，并通过 Isaac Gym 与 MuJoCo 的能力门禁。

**架构：** HomieRL 新增结构化 MJCF->URDF 同步器和物理 curriculum，以 XML nominal dynamics 为中心训练；BXI 部署 contract 升级为 v2，明确区分 observation、command 和 policy joint 集合。旧 contract v1、旧 ONNX 和 fixed/hold 旧行为继续兼容，新策略使用独立产物文件。

**技术栈：** Python 3.8、`xml.etree.ElementTree`、NumPy、PyTorch、Isaac Gym、MuJoCo、ONNX、ONNX Runtime、ROS2、`unittest`、`pytest`

---

## 文件结构

### HomieRL 根仓库

- 新建 `HomieRL/legged_gym/tools/sync_elf3_homie_model.py`：解析 hold MJCF、生成训练 URDF、执行 `--check/--write`。
- 修改 `HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf`：同步生成的 29 DOF 模型。
- 新建 `HomieRL/legged_gym/legged_gym/utils/rigid_body_dynamics.py`：质量变化时显式缩放惯量。
- 新建 `HomieRL/legged_gym/legged_gym/utils/physics_curriculum.py`：P0/P1/P2 preset、校验和应用。
- 修改 `HomieRL/legged_gym/legged_gym/envs/base/legged_robot_config.py`：支持逐关节 armature 和保留显式惯量。
- 修改 `HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py`：应用 armature、腰 roll hold、质量/惯量同步缩放。
- 修改 `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`：29 DOF、80 维单帧 observation、hold gains 和物理 stage preset。
- 修改 `HomieRL/legged_gym/legged_gym/utils/helpers.py`、`scripts/train.py`、`scripts/play.py`：增加并应用 `--physics_stage`。
- 新建 `HomieRL/legged_gym/legged_gym/utils/capability_gate.py`：读取评估 JSON 并判定 P0/P1/P2 门禁。
- 新建 `HomieRL/legged_gym/tests/test_homie_model_sync.py`、`test_rigid_body_dynamics.py`、`test_physics_curriculum.py`、`test_capability_gate.py`。
- 修改 `HomieRL/legged_gym/tests/test_export_dimensions.py`、`test_virtual_sole_points.py`。

### `bxi_rl_controller_ros2_example` 子仓库

- 修改 `src/bxi_example_py_elf3/bxi_example_py_elf3/homie/contract.py`：并存 schema v1/v2。
- 修改 `homie/state.py`、`homie/observation.py`、`homie/runtime.py`、`homie/action.py`、`homie/safety.py`：29 关节 observation 与独立腰 roll hold。
- 修改 `tools/export_homie_policy.py`：从新 checkpoint 维度生成 v2 contract，不覆盖旧产物。
- 修改 `homie/evaluation.py`、`homie_eval_node.py`、`homie_eval_suite.py`：新增 1.0 m 行走、0.30 m 蹲起和 stage gate 报告。
- 修改 `launch/homie_sim.launch.py`、`launch/homie_eval.launch.py`：新 contract 可选择 hold 主验收路径。
- 修改 `tests/conftest.py` 并扩展 contract、state、observation、runtime、export、evaluation、launch 测试。
- 修改 `docs/homie_sim2sim.md`：新训练、导出、部署和验收命令。

## 任务 1：建立 MJCF->URDF 同步器

**文件：**

- 新建：`HomieRL/legged_gym/tools/sync_elf3_homie_model.py`
- 新建：`HomieRL/legged_gym/tests/test_homie_model_sync.py`
- 修改：`HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf`

- [ ] **步骤 1：编写模型转换失败测试**

测试必须直接读取实际 hold XML，并断言 29 个关节、30 个 body、逐项惯量和碰撞转换：

```python
class HomieModelSyncTest(unittest.TestCase):
    def test_generated_urdf_matches_hold_mjcf_contract(self):
        model = sync.load_mjcf_model(HOLD_XML)
        rendered = sync.render_urdf(model, mesh_prefix="./meshes")
        report = sync.compare_urdf_to_model(
            ET.fromstring(rendered), model, atol=1e-8
        )

        self.assertEqual(model.active_joint_names, EXPECTED_29_JOINTS)
        self.assertEqual(len(model.bodies), 30)
        self.assertEqual(report, [])

    def test_capsules_convert_to_cylinders_for_isaac_import(self):
        model = sync.load_mjcf_model(HOLD_XML)
        urdf = ET.fromstring(sync.render_urdf(model, mesh_prefix="./meshes"))
        foot = next(link for link in urdf.findall("link") if link.get("name") == "l_ankle_x_link")
        cylinders = foot.findall("collision/geometry/cylinder")
        self.assertEqual(len(cylinders), 7)
        self.assertEqual(cylinders[0].get("radius"), "0.01")
        self.assertEqual(cylinders[0].get("length"), "0.18")
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：

```bash
cd HomieRL/legged_gym
python -m unittest tests.test_homie_model_sync -v
```

预期：因 `tools/sync_elf3_homie_model.py` 不存在而失败。

- [ ] **步骤 3：实现结构化同步器**

实现公开数据结构和 API：

```python
@dataclass(frozen=True)
class JointModel:
    name: str
    parent: str
    child: str
    position: tuple
    rpy: tuple
    axis: tuple
    limits: tuple
    effort: float
    armature: float

@dataclass(frozen=True)
class BodyModel:
    name: str
    parent: object
    position: tuple
    rpy: tuple
    mass: float
    com: tuple
    inertia: tuple
    visual_mesh: object
    collisions: tuple

@dataclass(frozen=True)
class RobotModel:
    bodies: tuple
    joints: tuple

    @property
    def active_joint_names(self):
        return tuple(joint.name for joint in self.joints)

def load_mjcf_model(path):
    """解析 MJCF 默认类、body 树、joint、motor 和 geom，返回 RobotModel。"""

def render_urdf(model, mesh_prefix="./meshes"):
    """把 RobotModel 转换为确定性 URDF 文本。"""

def compare_urdf_to_model(urdf_root, model, atol=1e-8):
    """返回字段级差异列表；完全一致时返回空列表。"""
```

转换规则固定为：MJCF `quat` 使用 wxyz；旋转 `diag(I)` 得到 link frame 的完整对称惯量；capsule 的 cylinder 长度为 `2 * half_length`；`fromto` 使用中点和 z 轴到目标轴的旋转；sphere 保持半径；mesh 仅生成 visual。关节 effort 优先读取 joint `actuatorfrcrange`，否则读取 gear=1 motor `ctrlrange`。

- [ ] **步骤 4：生成 URDF 并确认 GREEN**

运行：

```bash
python tools/sync_elf3_homie_model.py --write
python tools/sync_elf3_homie_model.py --check
python -m unittest tests.test_homie_model_sync -v
```

预期：`--write` 报告 30 links/29 joints；`--check` 和测试通过。

- [ ] **步骤 5：提交 HomieRL 模型同步器**

```bash
git add HomieRL/legged_gym/tools/sync_elf3_homie_model.py HomieRL/legged_gym/tests/test_homie_model_sync.py HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf
git commit -m "feat: sync ELF3 training model from Homie MJCF"
```

## 任务 2：保留 XML 惯量并应用逐关节 armature

**文件：**

- 新建：`HomieRL/legged_gym/legged_gym/utils/rigid_body_dynamics.py`
- 新建：`HomieRL/legged_gym/tests/test_rigid_body_dynamics.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/base/legged_robot_config.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py`

- [ ] **步骤 1：编写惯量缩放和 armature 失败测试**

```python
class RigidBodyDynamicsTest(unittest.TestCase):
    def test_mass_scaling_preserves_com_and_scales_principal_inertia(self):
        result = scale_mass_properties(
            default_mass=2.0,
            default_inertia=(0.2, 0.3, 0.4),
            target_mass=3.0,
        )
        self.assertEqual(result.mass, 3.0)
        self.assertEqual(result.inertia, (0.3, 0.45, 0.6))

    def test_joint_armatures_follow_named_config(self):
        props = fake_dof_props(("waist_y_joint", "waist_x_joint"))
        apply_named_armatures(props, ("waist_y_joint", "waist_x_joint"), {
            "waist_y_joint": 0.0274702,
            "waist_x_joint": 0.0412054,
        })
        np.testing.assert_allclose(props["armature"], [0.0274702, 0.0412054])

    def test_nominal_contact_properties_are_applied_before_randomization(self):
        props = fake_shape_props(count=2, friction=1.0, restitution=0.5)
        apply_nominal_contact_properties(props, friction=0.6, restitution=0.0)
        self.assertEqual([prop.friction for prop in props], [0.6, 0.6])
        self.assertEqual([prop.restitution for prop in props], [0.0, 0.0])
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`cd HomieRL/legged_gym && python -m unittest tests.test_rigid_body_dynamics -v`

预期：因新 utility 不存在而失败。

- [ ] **步骤 3：实现纯函数并接入环境创建**

```python
@dataclass(frozen=True)
class ScaledMassProperties:
    mass: float
    inertia: tuple

def scale_mass_properties(default_mass, default_inertia, target_mass):
    if default_mass <= 0.0 or target_mass <= 0.0:
        raise ValueError("masses must be positive")
    scale = target_mass / default_mass
    return ScaledMassProperties(
        mass=float(target_mass),
        inertia=tuple(float(value) * scale for value in default_inertia),
    )

def apply_named_armatures(props, dof_names, values):
    missing = set(values) - set(dof_names)
    if missing:
        raise ValueError(f"unknown armature joints: {sorted(missing)}")
    for index, name in enumerate(dof_names):
        if name in values:
            props["armature"][index] = values[name]
    return props

def apply_nominal_contact_properties(props, friction, restitution):
    for prop in props:
        prop.friction = float(friction)
        prop.restitution = float(restitution)
    return props
```

在 `LeggedRobot` 中缓存默认 mass/inertia；随机化质量时同步缩放 inertia；将最终调用改为 `self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=False)`；创建 actor 前按名称写入 XML armature。基础配置的 nominal friction/restitution 使用 `None` 表示不覆盖，ELF3 设置为 `0.6/0.0` 后再叠加各 stage 随机化，避免影响其他机器人。

- [ ] **步骤 4：运行局部与现有测试**

```bash
python -m unittest tests.test_rigid_body_dynamics -v
python -m unittest tests.test_virtual_sole_points -v
```

预期：全部通过。

- [ ] **步骤 5：提交动力学处理**

```bash
git add HomieRL/legged_gym/legged_gym/utils/rigid_body_dynamics.py HomieRL/legged_gym/legged_gym/envs/base/legged_robot_config.py HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py HomieRL/legged_gym/tests/test_rigid_body_dynamics.py
git commit -m "fix: preserve explicit ELF3 inertia properties"
```

## 任务 3：升级 ELF3 为 29 关节 observation 和独立 hold

**文件：**

- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`
- 修改：`HomieRL/legged_gym/tests/test_virtual_sole_points.py`
- 修改：`HomieRL/legged_gym/tests/test_export_dimensions.py`

- [ ] **步骤 1：编写配置失败测试**

```python
def test_elf3_hold_observes_29_joints_but_controls_12(self):
    cfg = Elf3RoughCfg()
    self.assertEqual(cfg.env.num_dofs, 29)
    self.assertEqual(cfg.env.num_actions, 12)
    self.assertEqual(cfg.env.num_one_step_observations, 80)
    self.assertEqual(cfg.env.num_observations, 480)
    self.assertEqual(cfg.init_state.default_joint_angles["waist_x_joint"], 0.0)
    self.assertNotIn("waist_x_joint", cfg.asset.policy_controlled_joints)
    self.assertEqual(cfg.control.stiffness["waist_x"], 500)
    self.assertEqual(cfg.control.damping["waist_x"], 3)
    self.assertEqual(cfg.asset.imu_link, "torso_link")
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`cd HomieRL/legged_gym && python -m unittest tests.test_virtual_sole_points -v`

预期：28/78/468 与新断言不一致。

- [ ] **步骤 3：最小修改 ELF3 配置**

加入 `waist_x_joint: 0.0`、`waist_x: 500/3`、XML armature 映射；设置 `num_dofs=29`、`num_one_step_observations=80`、`num_observations=480`、`imu_link="torso_link"`。机器人和地面的 nominal friction/restitution 设置为 `0.6/0.0`。`policy_controlled_joints`、H0-H3 preset、奖励权重和 mode probabilities 保持逐值不变。

- [ ] **步骤 4：更新 exporter 维度测试并确认 GREEN**

将 `PolicyExporterHIM` 测试输入改为 `num_one_step_observations=80`、history `480`，断言 actor input 为 `80+35=115`。

运行：

```bash
python -m unittest tests.test_virtual_sole_points -v
python -m unittest tests.test_export_dimensions -v
```

- [ ] **步骤 5：提交训练接口升级**

```bash
git add HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py HomieRL/legged_gym/tests/test_virtual_sole_points.py HomieRL/legged_gym/tests/test_export_dimensions.py
git commit -m "feat: observe held ELF3 waist roll during training"
```

## 任务 4：实现 P0/P1/P2 物理 curriculum

**文件：**

- 新建：`HomieRL/legged_gym/legged_gym/utils/physics_curriculum.py`
- 新建：`HomieRL/legged_gym/tests/test_physics_curriculum.py`
- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`
- 修改：`HomieRL/legged_gym/legged_gym/utils/helpers.py`
- 修改：`HomieRL/legged_gym/legged_gym/scripts/train.py`
- 修改：`HomieRL/legged_gym/legged_gym/scripts/play.py`

- [ ] **步骤 1：编写 stage 解析失败测试**

```python
def test_physics_stages_increase_randomization_without_moving_nominal_model():
    p0 = resolve_stage(cfg, "P0")
    p1 = resolve_stage(cfg, "P1")
    p2 = resolve_stage(cfg, "P2")
    assert p0["randomize_link_mass"] is False
    assert p1["link_mass_range"] == [0.95, 1.05]
    assert p2["link_mass_range"] == [0.8, 1.2]
    assert p0["nominal_model"] == p1["nominal_model"] == p2["nominal_model"]

def test_unknown_stage_is_rejected():
    with pytest.raises(ValueError, match="Unknown physics stage"):
        apply_stage(cfg, "P9")
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`cd HomieRL/legged_gym && python -m unittest tests.test_physics_curriculum -v`

预期：模块不存在。

- [ ] **步骤 3：实现 preset 校验和应用**

```python
STAGES = ("P0", "P1", "P2")

def resolve_stage(cfg, stage_name):
    if stage_name not in STAGES:
        raise ValueError(f"Unknown physics stage: {stage_name}")
    preset = cfg.stage_presets[stage_name]
    required = set(cfg.randomized_fields)
    if set(preset) != required | {"nominal_model"}:
        raise ValueError(f"physics stage {stage_name} has invalid fields")
    return copy.deepcopy(preset)

def apply_stage(domain_rand_cfg, curriculum_cfg, stage_name):
    preset = resolve_stage(curriculum_cfg, stage_name)
    for name, value in preset.items():
        if name != "nominal_model":
            setattr(domain_rand_cfg, name, copy.deepcopy(value))
    curriculum_cfg.physics_stage = stage_name
    return preset
```

P0 关闭 link mass、payload、body displacement、friction、restitution、kp/kd、delay 和 push；P1 使用 ±5% link mass、摩擦 `[0.4,1.0]`、restitution `[0,0.2]`、kp/kd `[0.95,1.05]` 和较小 push；P2 恢复当前 ELF3 完整范围。

- [ ] **步骤 4：接入 CLI**

增加 `--physics_stage`；`train.py` 在 `make_env` 前应用 stage；`play.py` 在创建环境前应用 stage。ELF3 启用物理 curriculum 时该参数必填，其他 task 传入该参数时报错。

- [ ] **步骤 5：运行测试并提交**

```bash
python -m unittest tests.test_physics_curriculum tests.test_export_dimensions -v
git add HomieRL/legged_gym/legged_gym/utils/physics_curriculum.py HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py HomieRL/legged_gym/legged_gym/utils/helpers.py HomieRL/legged_gym/legged_gym/scripts/train.py HomieRL/legged_gym/legged_gym/scripts/play.py HomieRL/legged_gym/tests/test_physics_curriculum.py HomieRL/legged_gym/tests/test_export_dimensions.py
git commit -m "feat: add ELF3 physics curriculum stages"
```

## 任务 5：实现训练能力门禁

**文件：**

- 新建：`HomieRL/legged_gym/legged_gym/utils/capability_gate.py`
- 新建：`HomieRL/legged_gym/tests/test_capability_gate.py`

- [ ] **步骤 1：编写门禁失败测试**

```python
def test_p0_requires_five_complete_nominal_runs():
    reports = [passing_report() for _ in range(5)]
    result = evaluate_gate("P0", reports)
    assert result.passed
    assert result.next_stage == "P1"

def test_p1_requires_ninety_percent_of_one_hundred_environments():
    reports = [passing_report() for _ in range(89)] + [failed_report() for _ in range(11)]
    result = evaluate_gate("P1", reports)
    assert not result.passed
    assert "90%" in result.reason

def test_waist_limits_are_always_enforced():
    report = passing_report(waist_abs_max=0.1001)
    assert not evaluate_gate("P0", [report] * 5).passed
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`cd HomieRL/legged_gym && python -m unittest tests.test_capability_gate -v`

- [ ] **步骤 3：实现严格 JSON 门禁**

```python
@dataclass(frozen=True)
class GateResult:
    passed: bool
    stage: str
    next_stage: object
    reason: str

LIMITS = {
    "duration_seconds": 20.0,
    "command_height": 1.0,
    "command_vx": 0.15,
    "crouch_min_height": 0.30,
    "waist_abs_max": 0.10,
    "waist_rms": 0.05,
}

def evaluate_gate(stage, reports):
    """校验有限数值、身份、行走、蹲起、腰 roll 和成功率，返回 GateResult。"""
```

命令行 `python -m legged_gym.utils.capability_gate --stage P0 reports/p0-1.json reports/p0-2.json reports/p0-3.json reports/p0-4.json reports/p0-5.json` 输出确定性 JSON，并在未通过时返回 1。

- [ ] **步骤 4：运行测试并提交**

```bash
python -m unittest tests.test_capability_gate -v
git add HomieRL/legged_gym/legged_gym/utils/capability_gate.py HomieRL/legged_gym/tests/test_capability_gate.py
git commit -m "feat: gate ELF3 physics curriculum by capability"
```

## 任务 6：增加 BXI contract v2 和 29 关节状态路径

**文件：**

- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/contract.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/state.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/observation.py`
- 修改：`bxi_rl_controller_ros2_example/tests/conftest.py`
- 修改：`tests/test_homie_contract.py`、`test_homie_state.py`、`test_homie_observation.py`

- [ ] **步骤 1：添加 v2 fixture 和失败测试**

v2 fixture 使用：80 单帧、6 帧 history、480 输入、29 `observation_joint_names`、28 `command_joint_names`、12 `policy_joint_names` 和腰 hold 参数。

```python
def test_schema_v2_separates_observation_and_command_joints(contract_v2):
    assert len(contract_v2.observation_joint_names) == 29
    assert contract_v2.observation_joint_names[1] == "waist_x_joint"
    assert "waist_x_joint" not in contract_v2.command_joint_names
    assert contract_v2.waist_hold == WaistHold(0.0, 500.0, 3.0, 100.0)

def test_v2_state_reorders_real_waist_position_and_velocity(contract_v2):
    state = reorder_actuator_states(names, position, velocity, contract_v2.observation_joint_names)
    assert state.position.shape == (29,)
    assert state.velocity.shape == (29,)
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`cd bxi_rl_controller_ros2_example && python -m pytest tests/test_homie_contract.py tests/test_homie_state.py tests/test_homie_observation.py -q`

- [ ] **步骤 3：实现并存 schema loader**

`load_contract` 按 `schema_version` 分发；v1 返回兼容属性，v2 新增：

```python
@dataclass(frozen=True)
class WaistHold:
    target: float
    kp: float
    kd: float
    effort_limit: float

@dataclass(frozen=True)
class DeploymentContract:
    schema_version: int
    observation: ObservationContract
    model_output_dim: int
    action_scale: float
    control_hz: float
    observation_joint_names: tuple
    command_joint_names: tuple
    policy_joint_names: tuple
    default_joint_positions: tuple
    joint_position_lower: tuple
    joint_position_upper: tuple
    joint_kp: tuple
    joint_kd: tuple
    waist_hold: object
    command_limits: CommandLimits
    supported_waist_modes: tuple

    @property
    def active_joint_names(self):
        return self.command_joint_names
```

v1 loader 把 `active_joint_names` 同时映射为 observation/command 28 集合，并保持原始固定数值校验。

- [ ] **步骤 4：更新 observation builder**

position/velocity 长度使用 `observation_joint_names`；default positions 拆为 observation default positions；v2 固定生成 80 维，v1 仍为 78 维。

- [ ] **步骤 5：运行测试并提交 BXI contract**

```bash
python -m pytest tests/test_homie_contract.py tests/test_homie_state.py tests/test_homie_observation.py -q
git add src/bxi_example_py_elf3/bxi_example_py_elf3/homie/contract.py src/bxi_example_py_elf3/bxi_example_py_elf3/homie/state.py src/bxi_example_py_elf3/bxi_example_py_elf3/homie/observation.py tests/conftest.py tests/test_homie_contract.py tests/test_homie_state.py tests/test_homie_observation.py
git commit -m "feat: add Homie observation contract v2"
```

## 任务 7：接入 BXI runtime、action 与 safety

**文件：**

- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/runtime.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/action.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/safety.py`
- 修改：`tests/test_homie_runtime.py`、`test_homie_action.py`、`test_homie_safety.py`

- [ ] **步骤 1：编写 hold/fixed v2 失败测试**

```python
def test_v2_hold_observes_real_waist_and_commands_contract_gains(contract_v2):
    runtime = make_running_runtime(contract_v2, waist_mode="hold")
    runtime.update_actuator(names29, positions_with_waist(0.04), velocities29, 0.0)
    output = runtime.tick(0.0)
    assert inference.last_input.shape == (1, 480)
    waist = output.command.names.index("waist_x_joint")
    assert output.command.q_des[waist] == 0.0
    assert output.command.kp[waist] == 500.0
    assert output.command.kd[waist] == 3.0

def test_v2_fixed_synthesizes_zero_waist_observation(contract_v2):
    runtime = make_running_runtime(contract_v2, waist_mode="fixed")
    runtime.update_actuator(names28, positions28, velocities28, 0.0)
    runtime.tick(0.0)
    assert observed_waist_position(inference.last_input) == 0.0
    assert observed_waist_velocity(inference.last_input) == 0.0
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`python -m pytest tests/test_homie_runtime.py tests/test_homie_action.py tests/test_homie_safety.py -q`

- [ ] **步骤 3：按 contract 驱动 waist 行为**

`reorder_actuator_states` 接收 `waist_mode`：hold 要求真实腰关节；fixed 允许缺失并在 observation 顺序中填 0。`scatter_joint_command` 不再硬编码 500/3，改读 `contract.waist_hold`。safety 继续使用 0.10 rad 限值，并拒绝非有限腰状态。

- [ ] **步骤 4：运行 runtime 全集并提交**

```bash
python -m pytest tests/test_homie_runtime.py tests/test_homie_action.py tests/test_homie_safety.py tests/test_homie_ros_adapter.py -q
git add src/bxi_example_py_elf3/bxi_example_py_elf3/homie/runtime.py src/bxi_example_py_elf3/bxi_example_py_elf3/homie/action.py src/bxi_example_py_elf3/bxi_example_py_elf3/homie/safety.py tests/test_homie_runtime.py tests/test_homie_action.py tests/test_homie_safety.py tests/test_homie_ros_adapter.py
git commit -m "feat: observe held waist in Homie runtime"
```

## 任务 8：升级新 checkpoint 导出流程

**文件：**

- 修改：`bxi_rl_controller_ros2_example/tools/export_homie_policy.py`
- 修改：`bxi_rl_controller_ros2_example/tests/test_export_homie_policy.py`

- [ ] **步骤 1：编写 480 维 v2 导出失败测试**

```python
def test_v2_export_uses_checkpoint_dimensions_and_distinct_basename(tmp_path):
    result = exporter.export_policy(
        checkpoint_path,
        output_dir=tmp_path,
        expected_sha256=digest,
        expected_iteration=4000,
        contract_version=2,
    )
    contract = json.loads(result.contract_path.read_text())
    assert contract["schema_version"] == 2
    assert contract["observation"]["single_frame_dim"] == 80
    assert contract["observation"]["model_input_dim"] == 480
    assert len(contract["observation_joint_names"]) == 29
    assert result.model_path.name != "elf3_homie_model_15800.onnx"
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`python -m pytest tests/test_export_homie_policy.py -q`

- [ ] **步骤 3：参数化模型维度和 artifact 身份**

保持 v1 默认路径可验证旧 checkpoint；v2 必须显式传 checkpoint SHA、iteration 和 basename。v2 网络使用 estimator input 480、target 80、actor input 115、output 12，并从 checkpoint state dict 严格验证 Linear shape。生成 contract 时写入 29 observation names、28 command names和 `waist_hold`。

- [ ] **步骤 4：验证 ONNX/PyTorch parity 并提交**

```bash
python -m pytest tests/test_export_homie_policy.py -q
git add tools/export_homie_policy.py tests/test_export_homie_policy.py
git commit -m "feat: export Homie hold observation policies"
```

## 任务 9：扩展 MuJoCo 能力评估和阶段门禁

**文件：**

- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie/evaluation.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie_eval_node.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/bxi_example_py_elf3/homie_eval_suite.py`
- 修改：`tests/test_homie_evaluation.py`、`test_homie_eval_node.py`、`test_homie_eval_suite.py`

- [ ] **步骤 1：编写新能力 case 和 gate 失败测试**

```python
def test_v2_cases_include_required_walk_and_crouch_cycle():
    cases = evaluation_cases(schema_version=2)
    walk = case_by_name(cases, "walk_1m")
    crouch = case_by_name(cases, "crouch_cycle")
    assert walk.segments[0].command == (0.15, 0.0, 0.0, 1.0)
    assert walk.segments[0].duration_seconds == 20.0
    assert [segment.command_height for segment in crouch.segments] == [1.0, 0.30, 1.0]

def test_p2_summary_requires_randomized_isaac_and_hold_mujoco_passes():
    result = evaluate_stage_gate("P2", isaac_reports, mujoco_reports)
    assert result.passed
    assert result.metrics["waist_abs_max"] <= 0.10
    assert result.metrics["waist_rms"] <= 0.05
```

- [ ] **步骤 2：运行测试并确认 RED**

运行：`python -m pytest tests/test_homie_evaluation.py tests/test_homie_eval_node.py tests/test_homie_eval_suite.py -q`

- [ ] **步骤 3：实现 schema 驱动 case 和报告**

v1 继续使用现有 0.74 m cases；v2 使用 `walk_1m` 和 `crouch_cycle`。报告增加 `duration_seconds`、`crouch_completed`、`waist_abs_max`、`waist_rms`、速度 RMSE 和高度 MAE。JSON 禁止 NaN/Infinity。

- [ ] **步骤 4：运行评估测试并提交**

```bash
python -m pytest tests/test_homie_evaluation.py tests/test_homie_eval_node.py tests/test_homie_eval_suite.py -q
git add src/bxi_example_py_elf3/bxi_example_py_elf3/homie/evaluation.py src/bxi_example_py_elf3/bxi_example_py_elf3/homie_eval_node.py src/bxi_example_py_elf3/bxi_example_py_elf3/homie_eval_suite.py tests/test_homie_evaluation.py tests/test_homie_eval_node.py tests/test_homie_eval_suite.py
git commit -m "feat: evaluate Homie hold capability gates"
```

## 任务 10：更新 launch、文档并完成端到端验证

**文件：**

- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/launch/homie_sim.launch.py`
- 修改：`bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/launch/homie_eval.launch.py`
- 修改：`bxi_rl_controller_ros2_example/docs/homie_sim2sim.md`
- 修改：`bxi_rl_controller_ros2_example/tests/test_homie_launch.py`、`test_homie_eval_launch.py`、`test_homie_packaging.py`
- 修改：`docs/elf3_homie.md`

- [ ] **步骤 1：编写 launch/packaging 失败测试**

断言新 v2 model/contract 可通过 launch 参数选择、hold 加载 `elf3_homie_29dof.xml`、fixed 加载 28 DOF XML，且新文档命令包含 `--physics_stage P0/P1/P2` 和从头训练要求。

- [ ] **步骤 2：运行测试并确认 RED**

运行：

```bash
cd bxi_rl_controller_ros2_example
python -m pytest tests/test_homie_launch.py tests/test_homie_eval_launch.py tests/test_homie_packaging.py -q
```

- [ ] **步骤 3：更新 launch 和中文文档**

文档必须给出：P0 从头训练命令、P1/P2 在能力门禁通过后的 resume 命令、v2 导出命令、hold/fixed 推理命令、MuJoCo suite 命令和 JSON gate 命令。明确禁止使用旧 checkpoint 热启动 v2。

- [ ] **步骤 4：执行 HomieRL CPU 测试**

```bash
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL/legged_gym
python tools/sync_elf3_homie_model.py --check
python -m unittest discover -s tests -v
```

预期：同步检查和全部 `unittest` 通过。

- [ ] **步骤 5：执行 BXI 测试**

```bash
cd /home/hpf/yuelk/HOMIE_ELF3/bxi_rl_controller_ros2_example
python -m pytest tests -q
```

预期：全部 Homie 测试通过；需要 MuJoCo 的模型加载测试通过。

- [ ] **步骤 6：执行真实模型 smoke test**

```bash
conda activate homie
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL
python legged_gym/legged_gym/scripts/play.py --task elf3 --num_envs 1 --physics_stage P0 --command_stage H3 --play_mode walk --x_vel 0.15 --height_start 1.0 --rl_device cuda:0
```

预期：环境创建报告 29 DOF、30 dynamic bodies、XML 对齐总质量，腰 roll 使用 500/3 hold；未训练的新 policy 不在本步骤声明能力通过。

- [ ] **步骤 7：检查差异并分别提交**

```bash
git diff --check
git status --short
git add docs/elf3_homie.md HomieRL/legged_gym
git commit -m "docs: document ELF3 hold training workflow"

git -C bxi_rl_controller_ros2_example diff --check
git -C bxi_rl_controller_ros2_example status --short
git -C bxi_rl_controller_ros2_example add src/bxi_example_py_elf3/launch docs/homie_sim2sim.md tests/test_homie_launch.py tests/test_homie_eval_launch.py tests/test_homie_packaging.py
git -C bxi_rl_controller_ros2_example commit -m "docs: document Homie hold deployment workflow"
```

只提交本计划产生的文件；不得加入用户的 `run_command.md` 或其他无关修改。

## 完成条件

- HomieRL 同步检查证明训练模型的 29 关节、30 body、惯量、effort、armature 和碰撞转换来自 hold XML。
- CPU 测试全部通过，真实 Isaac Gym 能创建 29 DOF 环境。
- BXI contract v1 测试保持通过，v2 480 维 observation 测试通过。
- 新策略可从 P0 开始训练；P0/P1/P2 只能通过能力报告晋级。
- 只有获得新 checkpoint 后，才能执行 ONNX 导出和最终 MuJoCo 能力验收；实现完成不等同于策略训练完成。
