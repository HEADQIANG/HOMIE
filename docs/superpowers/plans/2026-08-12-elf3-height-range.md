# ELF3 高度范围调整实施计划

> **供代理执行者使用：** 必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans`，逐项执行本计划。所有步骤使用复选框（`- [ ]`）跟踪状态。

**目标：** 将 ELF3 的默认目标基座高度统一调整为 `1.0 m`，高度偏移统一调整为 `[-0.75, 0] m`，并让训练、推理测试和文档共同采用 `[0.25, 1.0] m` 的有效范围。

**架构：** 保留现有“默认目标高度加高度偏移”的命令生成逻辑，分别更新 `HomieRL` 与 `isaaclab_ext` 的 ELF3 配置，不创建共享模块或跨包依赖。使用现有 AST 静态配置测试锁定两套环境的数值契约，再同步参数化轨迹测试和 README 推理示例。

**技术栈：** Python、pytest、Isaac Gym 配置类、Isaac Lab `configclass`、Markdown

---

## 文件结构

- 修改 `tests/test_elf3_homie_static.py`：验证 `HomieRL` ELF3 的默认高度和偏移范围。
- 修改 `tests/test_isaaclab_elf3_static.py`：验证 `isaaclab_ext` ELF3 的默认高度和偏移范围。
- 修改 `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`：设置主训练环境的 ELF3 高度参数。
- 修改 `isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env_cfg.py`：设置迁移环境的 ELF3 高度参数。
- 修改 `tests/test_elf3_height_trajectory.py`：使用新的 `[0.25, 1.0] m` 训练边界验证轨迹和校验行为。
- 修改 `README.md`：更新 ELF3 推理命令和中文说明。

### 任务 1：锁定并实现两套 ELF3 配置契约

**文件：**

- 修改：`tests/test_elf3_homie_static.py:225`
- 修改：`tests/test_isaaclab_elf3_static.py:203`
- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:91`
- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:235`
- 修改：`isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env_cfg.py:202`
- 修改：`isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env_cfg.py:210`

- [ ] **步骤 1：先写 `HomieRL` 的失败断言**

在 `test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping` 中，在 `env` 维度断言之后增加：

```python
    assert cfg["commands"]["ranges"]["height"] == [-0.75, 0.0]
    assert cfg["rewards"]["base_height_target"] == 1.0
```

- [ ] **步骤 2：先写 `isaaclab_ext` 的失败断言**

在 `test_isaaclab_env_cfg_matches_first_training_dimensions` 中增加：

```python
    assert cfg["base_height_target"] == 1.0
    assert cfg["height_range"] == (-0.75, 0.0)
```

- [ ] **步骤 3：运行定向测试并确认按预期失败**

运行：

```bash
pytest -q \
  tests/test_elf3_homie_static.py::test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping \
  tests/test_isaaclab_elf3_static.py::test_isaaclab_env_cfg_matches_first_training_dimensions
```

预期：两个测试均因实际值仍分别为 `0.74`、`[-0.5, 0.0]` 或 `(-0.5, 0.0)` 而失败；不得出现导入、语法或测试收集错误。

- [ ] **步骤 4：修改 `HomieRL` ELF3 配置**

将高度范围改为：

```python
            height = [-0.75, 0.0]
```

将默认目标高度改为：

```python
        base_height_target = 1.0
```

- [ ] **步骤 5：修改 `isaaclab_ext` ELF3 配置**

将对应配置改为：

```python
    base_height_target = 1.0
```

```python
    height_range = (-0.75, 0.0)
```

- [ ] **步骤 6：运行定向测试并确认通过**

运行：

```bash
pytest -q \
  tests/test_elf3_homie_static.py::test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping \
  tests/test_isaaclab_elf3_static.py::test_isaaclab_env_cfg_matches_first_training_dimensions
```

预期：`2 passed`。

- [ ] **步骤 7：提交配置契约修改**

```bash
git add \
  tests/test_elf3_homie_static.py \
  tests/test_isaaclab_elf3_static.py \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py \
  isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3/elf3_homie_env_cfg.py
git commit -m "Update ELF3 height command range"
```

### 任务 2：将高度轨迹用例同步到新训练边界

**文件：**

- 修改：`tests/test_elf3_height_trajectory.py:23-139`

- [ ] **步骤 1：更新单次下蹲轨迹的期望值**

将参数表改为：

```python
    [
        (0.0, 1.0),
        (1.0, 1.0),
        (2.5, 0.625),
        (4.0, 0.25),
        (5.0, 0.25),
        (6.5, 0.625),
        (8.0, 1.0),
        (20.0, 1.0),
    ],
```

并将函数调用参数改为：

```python
        height_start=1.0,
        height_min=0.25,
```

- [ ] **步骤 2：更新轨迹参数校验边界**

将越界样例改为：

```python
        ({"height_start": 0.24}, "height_start must be within"),
        ({"height_start": 1.01}, "height_start must be within"),
        ({"height_min": 0.24}, "height_min must be within"),
        ({"height_min": 1.01}, "height_min must be within"),
```

将默认有效参数改为：

```python
        "height_start": 1.0,
        "height_min": 0.25,
        "training_height_min": 0.25,
        "training_height_max": 1.0,
```

保留 `height_min > height_start`、非有限数和时间参数校验用例。

- [ ] **步骤 3：更新边界接受与范围推导用例**

边界接受用例使用：

```python
        height_start=1.0,
        height_min=0.25,
        training_height_min=0.25,
        training_height_max=1.0,
```

范围推导用例使用：

```python
        base_height_target=1.0,
        height_offsets=[-0.75, 0.0],
```

并断言：

```python
    assert math.isclose(actual_min, 0.25, abs_tol=1e-9)
    assert math.isclose(actual_max, 1.0, abs_tol=1e-9)
```

同步将文件后续非有限数校验参数中的训练范围改为 `[0.25, 1.0]`，保证整份测试数据一致。

- [ ] **步骤 4：运行高度轨迹测试**

运行：

```bash
pytest -q tests/test_elf3_height_trajectory.py
```

预期：全部通过，且没有 warning 或收集错误。

- [ ] **步骤 5：提交轨迹测试修改**

```bash
git add tests/test_elf3_height_trajectory.py
git commit -m "Align ELF3 trajectory tests with height range"
```

### 任务 3：同步推理文档并执行回归验证

**文件：**

- 修改：`README.md:149-158`

- [ ] **步骤 1：更新 README 推理命令**

将高度参数改为：

```bash
  --height_start 1.0 \
  --height_min 0.25 \
```

将说明改为：

```markdown
该命令让 ELF3 在 `1.0 m` 站稳 `1 s`，用 `3 s` 下蹲到 `0.25 m`，保持
`1 s` 后再用 `3 s` 站回 `1.0 m`，随后保持站立。`--freeze_upper_body`
会让腰部和双臂保持配置中的默认关节位置。
```

- [ ] **步骤 2：检查 ELF3 运行文件中是否残留旧高度值**

运行：

```bash
rg -n "base_height_target = 0\\.74|height = \\[-0\\.5|height_range = \\(-0\\.5|height_start 0\\.74|height_min 0\\.24" \
  HomieRL/legged_gym/legged_gym/envs/elf3 \
  isaaclab_ext/source/openhomie_isaaclab/openhomie_isaaclab/tasks/locomotion/elf3 \
  README.md
```

预期：无输出，退出码为 `1`，表示指定范围内不存在旧配置。不要修改 G1 配置，也不要将历史设计文档中的变更前数值视为残留。

- [ ] **步骤 3：运行相关回归测试**

运行：

```bash
pytest -q \
  tests/test_elf3_height_trajectory.py \
  tests/test_elf3_homie_static.py \
  tests/test_isaaclab_elf3_static.py
```

预期：全部通过，且没有失败、错误或新增 warning。

- [ ] **步骤 4：检查补丁格式和修改范围**

运行：

```bash
git diff --check
git status --short
```

预期：`git diff --check` 无输出；状态只包含 README 的待提交修改以及用户原有的未跟踪文件，不应包含 G1 配置或无关生成文件。

- [ ] **步骤 5：提交文档修改**

```bash
git add README.md
git commit -m "Document updated ELF3 height trajectory"
```

- [ ] **步骤 6：记录最终提交与状态**

运行：

```bash
git log -4 --oneline
git status --short
```

预期：日志包含本计划、配置契约、轨迹测试和 README 的提交；工作区仅保留任务开始前已存在且未纳入本次工作的用户文件。
