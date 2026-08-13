# ELF3 行走优先课程稳定化实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 ELF3 课程训练调整为以 `1.0 m` 高度行走为首要目标，通过 `80/15/3/2` 模式分布和低强度 PPO 更新保护 warm-start 策略，并让下蹲指标不再阻塞阶段晋级。

**Architecture:** 训练分布和 PPO 参数继续由 ELF3 专用配置覆盖，不修改公共 PPO 算法。训练 manifest 新增 `ppo` 合约并在同阶段恢复时校验；评估保留完整三套诊断结果，同时新增仅由高位行走指标决定的晋级结果。

**Tech Stack:** Python 3.8、PyTorch、NumPy、Isaac Gym、rsl_rl、pytest、TensorBoard、JSON

---

## 文件结构

- 修改 `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`：课程模式概率和 ELF3 PPO 稳定化参数。
- 修改 `HomieRL/legged_gym/legged_gym/utils/training_manifest.py`：记录并校验实际 PPO 参数。
- 修改 `HomieRL/legged_gym/legged_gym/utils/task_registry.py`：将当前 algorithm 配置传入 manifest 构建器。
- 修改 `HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py`：拆分完整诊断结果和行走晋级结果。
- 修改 `HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py`：输出两类结果和失败项。
- 修改 `tests/test_elf3_command_curriculum.py`：验证新模式采样边界和统计分布。
- 修改 `tests/test_elf3_homie_static.py`：验证 ELF3 静态配置和评估报告接线。
- 修改 `tests/test_training_manifest.py`：验证 PPO manifest 内容和恢复合约。
- 修改 `tests/test_elf3_curriculum_evaluation.py`：验证下蹲失败不阻塞行走晋级。
- 修改 `README.md`：给出每阶段最多 800 iterations、每 200 iterations 检查的训练流程。

### 任务 1：调整训练分布与 PPO 稳定化参数

**文件：**
- 修改：`tests/test_elf3_command_curriculum.py`
- 修改：`tests/test_elf3_homie_static.py:240-290`
- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:86-142,332-337`

- [ ] **步骤 1：把课程单元测试的配置改为新概率**

在 `tests/test_elf3_command_curriculum.py` 的 `make_cfg()` 中写入：

```python
mode_probabilities=[0.80, 0.15, 0.03, 0.02],
```

将概率边界测试改成覆盖四个新区间：

```python
def test_sample_modes_maps_probability_boundaries():
    curriculum = load_module()
    draws = torch.tensor(
        [0.0, 0.79, 0.80, 0.949, 0.95, 0.979, 0.98, 0.999]
    )

    modes = curriculum.sample_modes(draws, [0.80, 0.15, 0.03, 0.02])

    assert modes.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
```

将统计分布测试中的输入和期望值都改为：

```python
probabilities = torch.tensor([0.80, 0.15, 0.03, 0.02])
modes = curriculum.sample_modes(draws, probabilities.tolist())
torch.testing.assert_close(
    fractions,
    probabilities,
    atol=0.005,
    rtol=0.0,
)
```

- [ ] **步骤 2：增加 ELF3 静态配置失败断言**

在 `test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping()` 中将模式概率断言改为：

```python
assert curriculum["mode_probabilities"] == [0.80, 0.15, 0.03, 0.02]
```

并在 PPO 断言区加入：

```python
assert ppo["algorithm"]["learning_rate"] == 1e-4
assert ppo["algorithm"]["schedule"] == "fixed"
assert ppo["algorithm"]["entropy_coef"] == 0.001
```

- [ ] **步骤 3：运行定向测试并确认失败**

运行：

```bash
pytest -q \
  tests/test_elf3_command_curriculum.py::test_sample_modes_maps_probability_boundaries \
  tests/test_elf3_command_curriculum.py::test_sample_modes_matches_configured_distribution \
  tests/test_elf3_homie_static.py::test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping
```

预期：静态配置仍返回旧概率和旧 PPO 参数，测试失败；纯采样函数使用显式新概率时通过。

- [ ] **步骤 4：最小修改 ELF3 配置**

在 `commands.crouch_walk_curriculum` 中替换：

```python
mode_probabilities = [0.80, 0.15, 0.03, 0.02]
```

在 `Elf3RoughCfgPPO.algorithm` 中显式覆盖：

```python
learning_rate = 1e-4
schedule = "fixed"
entropy_coef = 0.001
```

保留 `use_flip`、`symmetry_scale`、网络结构和 PPO 公共实现不变。

- [ ] **步骤 5：运行课程与静态测试**

运行：

```bash
pytest -q tests/test_elf3_command_curriculum.py tests/test_elf3_homie_static.py
```

预期：全部通过。

- [ ] **步骤 6：提交训练参数改动**

```bash
git add \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py \
  tests/test_elf3_command_curriculum.py \
  tests/test_elf3_homie_static.py
git commit -m "Stabilize ELF3 walk-priority training parameters"
```

### 任务 2：把 PPO 参数纳入训练 Manifest 合约

**文件：**
- 修改：`tests/test_training_manifest.py`
- 修改：`HomieRL/legged_gym/legged_gym/utils/training_manifest.py:55-96,128-131`
- 修改：`HomieRL/legged_gym/legged_gym/utils/task_registry.py:180-201`

- [ ] **步骤 1：为测试构造 PPO 配置**

在 `tests/test_training_manifest.py` 中增加：

```python
def make_algorithm():
    return SimpleNamespace(
        learning_rate=1e-4,
        schedule="fixed",
        entropy_coef=0.001,
    )
```

调用 `build_manifest()` 时新增：

```python
algorithm_cfg=make_algorithm(),
```

并断言：

```python
assert manifest["ppo"] == {
    "learning_rate": 1e-4,
    "schedule": "fixed",
    "entropy_coef": 0.001,
}
```

- [ ] **步骤 2：扩展 resume 合约失败测试**

将基础 manifest 改为：

```python
base = {
    "stage": {"name": "H0", "walk_height": 0.74},
    "mode_probabilities": [0.80, 0.15, 0.03, 0.02],
    "crouch": {"min_height": 0.30, "focus_max_height": 0.45},
    "ppo": {
        "learning_rate": 1e-4,
        "schedule": "fixed",
        "entropy_coef": 0.001,
    },
}
```

在变化参数列表中加入：

```python
(
    "ppo",
    {
        "learning_rate": 2e-4,
        "schedule": "fixed",
        "entropy_coef": 0.001,
    },
),
```

- [ ] **步骤 3：增加 task registry 接线断言**

在 `test_task_registry_writes_and_validates_manifest_before_loading()` 中加入：

```python
assert "algorithm_cfg=train_cfg.algorithm" in source
```

- [ ] **步骤 4：运行测试并确认签名失败**

运行：

```bash
pytest -q tests/test_training_manifest.py
```

预期：`build_manifest()` 尚不接受 `algorithm_cfg`，测试以 `TypeError` 失败。

- [ ] **步骤 5：实现 PPO manifest 字段**

将 `build_manifest()` 签名扩展为：

```python
def build_manifest(
    *,
    curriculum_cfg,
    command_resampling_time,
    seed,
    rewards_cfg,
    algorithm_cfg,
    source_checkpoint,
    load_mode,
    repo_root,
):
```

在返回字典中增加：

```python
"ppo": {
    "learning_rate": float(algorithm_cfg.learning_rate),
    "schedule": str(algorithm_cfg.schedule),
    "entropy_coef": float(algorithm_cfg.entropy_coef),
},
```

将恢复合约键扩展为：

```python
for key in ("stage", "mode_probabilities", "crouch", "ppo"):
```

不改变现有 schema 数值和旧 checkpoint 的评估兼容开关；缺少 `ppo` 的旧课程 manifest 不能用于新配置的同阶段 `--resume`。

- [ ] **步骤 6：从 task registry 传入有效 algorithm 配置**

在 `build_manifest()` 调用中加入：

```python
algorithm_cfg=train_cfg.algorithm,
```

该值必须来自命令行覆盖完成后的 `train_cfg`，使 manifest 记录实际运行参数。

- [ ] **步骤 7：运行 manifest 测试**

运行：

```bash
pytest -q tests/test_training_manifest.py
```

预期：全部通过。

- [ ] **步骤 8：提交 manifest 合约改动**

```bash
git add \
  HomieRL/legged_gym/legged_gym/utils/training_manifest.py \
  HomieRL/legged_gym/legged_gym/utils/task_registry.py \
  tests/test_training_manifest.py
git commit -m "Record ELF3 PPO settings in training manifests"
```

### 任务 3：拆分完整诊断与行走晋级结果

**文件：**
- 修改：`tests/test_elf3_curriculum_evaluation.py`
- 修改：`tests/test_elf3_homie_static.py:378-405`
- 修改：`HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py`
- 修改：`HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py:256-280`

- [ ] **步骤 1：定义下蹲失败但允许晋级的测试**

在 `tests/test_elf3_curriculum_evaluation.py` 新增：

```python
def test_crouch_diagnostics_do_not_block_walk_promotion():
    evaluation = load_module()
    metrics = passing_metrics()
    metrics["static"]["low_survival"] = 0.10
    metrics["recovery"]["survival"] = 0.10

    result = evaluation.evaluate_suite(metrics, H0)

    assert result["passed"] is False
    assert result["failures"] == [
        "static.low_survival",
        "recovery.survival",
    ]
    assert result["promotion_passed"] is True
    assert result["promotion_failures"] == []
```

增加行走失败同时阻塞诊断和晋级的测试：

```python
def test_walk_failure_blocks_promotion():
    evaluation = load_module()
    metrics = passing_metrics()
    metrics["walk"]["survival"] = 0.94

    result = evaluation.evaluate_suite(metrics, H0)

    assert result["passed"] is False
    assert result["promotion_passed"] is False
    assert result["promotion_failures"] == ["walk.survival"]
```

- [ ] **步骤 2：将连续晋级测试改为读取行走字段**

把 `test_promotion_requires_last_three_results_to_pass()` 的输入替换为：

```python
assert not evaluation.eligible_for_promotion(
    [{"promotion_passed": True}] * 2
)
assert not evaluation.eligible_for_promotion(
    [
        {"promotion_passed": True},
        {"promotion_passed": False},
        {"promotion_passed": True},
    ]
)
assert evaluation.eligible_for_promotion(
    [
        {"promotion_passed": False},
        {"promotion_passed": True},
        {"promotion_passed": True},
        {"promotion_passed": True},
    ]
)
```

- [ ] **步骤 3：增加评估脚本静态契约断言**

在 `test_curriculum_evaluation_script_has_three_suites_and_stable_output()` 中加入：

```python
assert '"promotion_passed"' in source
assert '"promotion_failures"' in source
assert '"PROMOTION PASS"' in source
assert '"PROMOTION FAIL"' in source
```

- [ ] **步骤 4：运行评估测试并确认失败**

运行：

```bash
pytest -q \
  tests/test_elf3_curriculum_evaluation.py \
  tests/test_elf3_homie_static.py::test_curriculum_evaluation_script_has_three_suites_and_stable_output
```

预期：结果中缺少 `promotion_passed` 和 `promotion_failures`，测试失败。

- [ ] **步骤 5：实现两套失败列表**

在 `curriculum_evaluation.py` 中，完整 thresholds 和 `failures` 的计算保持不变。完成计算后加入：

```python
promotion_failures = [
    failure for failure in failures if failure.startswith("walk.")
]
return {
    "passed": not failures,
    "failures": failures,
    "promotion_passed": not promotion_failures,
    "promotion_failures": promotion_failures,
    "thresholds": thresholds,
}
```

将连续 checkpoint 晋级逻辑改为：

```python
def eligible_for_promotion(results):
    return len(results) >= 3 and all(
        item["promotion_passed"] for item in results[-3:]
    )
```

这里保留完整 `passed/failures` 的旧含义，下蹲失败仍会被报告，但只要所有 `walk.*` 指标通过，`promotion_passed` 就为真。

- [ ] **步骤 6：扩展评估 JSON 与终端输出**

在报告中加入：

```python
"promotion_passed": result["promotion_passed"],
"promotion_failures": result["promotion_failures"],
```

终端第一行改为：

```python
print(
    "PROMOTION PASS"
    if report["promotion_passed"]
    else "PROMOTION FAIL"
)
```

随后继续打印完整诊断状态和失败项：

```python
print("DIAGNOSTICS PASS" if report["passed"] else "DIAGNOSTICS FAIL")
for failure in report["failures"]:
    print(failure)
```

- [ ] **步骤 7：运行评估与静态测试**

运行：

```bash
pytest -q tests/test_elf3_curriculum_evaluation.py tests/test_elf3_homie_static.py
```

预期：全部通过。

- [ ] **步骤 8：提交评估语义改动**

```bash
git add \
  HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py \
  HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py \
  tests/test_elf3_curriculum_evaluation.py \
  tests/test_elf3_homie_static.py
git commit -m "Prioritize walking in ELF3 curriculum promotion"
```

### 任务 4：更新行走优先训练说明

**文件：**
- 修改：`README.md:160-215`

- [ ] **步骤 1：更新 H0 训练命令**

把示例命令的 run 名称和轮数改为：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 4096 \
  --headless \
  --command_stage H0 \
  --warm_start \
  --load_run Aug11_21-10-09_elf3_homie \
  --checkpoint 15800 \
  --run_name elf3_walk_priority_H0 \
  --max_iterations 800 \
  --rl_device cuda:0
```

明确写出当前退化 run `Aug13_16-20-26_elf3_crouch_walk_H0` 不得作为来源。

- [ ] **步骤 2：记录固定参数和检查规则**

在命令后增加：

```text
该配置使用 WALK/HIGH_STAND/CROUCH_LOW/CROUCH_FULL = 80/15/3/2，
PPO 使用固定 learning_rate=1e-4 和 entropy_coef=0.001。
每阶段最多训练 800 iterations，每 200 iterations 评估一次；达到行走晋级条件后可提前结束。
```

列出手工停止条件：

```text
- iteration 200 时 mean_episode_length 持续低于 800；
- Policy/mean_noise_std 超过 0.60；
- 连续两个 checkpoint 的行走评估都差于来源 checkpoint。
```

- [ ] **步骤 3：更新评估结果说明**

将原“全部三套测试 PASS 才晋级”替换为：

```text
`promotion_passed` 只由 walk 指标决定；`passed` 仍表示行走、静态高度和恢复三套诊断全部通过。
最近连续三个 checkpoint 的 `promotion_passed` 均为 true，并且训练日志同时满足
mean_episode_length >= 900、Policy/mean_noise_std <= 0.55 后，才进入下一阶段。
下蹲失败必须记录，但不阻塞 H0～V3 晋级。
```

- [ ] **步骤 4：检查文档内容和差异**

运行：

```bash
rg -n "max_iterations|80/15/3/2|entropy_coef|promotion_passed|mean_noise_std" README.md
git diff --check -- README.md
```

预期：训练命令为 `800`，稳定化参数、晋级语义和停止规则均存在，且无空白错误。

- [ ] **步骤 5：提交训练说明**

```bash
git add README.md
git commit -m "Document ELF3 walk-priority training workflow"
```

### 任务 5：执行完整回归验证

**文件：**
- 验证：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`
- 验证：`HomieRL/legged_gym/legged_gym/utils/training_manifest.py`
- 验证：`HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py`
- 验证：`README.md`

- [ ] **步骤 1：运行定向课程测试**

```bash
pytest -q \
  tests/test_elf3_command_curriculum.py \
  tests/test_training_manifest.py \
  tests/test_elf3_curriculum_evaluation.py \
  tests/test_elf3_homie_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py
```

预期：全部通过。

- [ ] **步骤 2：运行仓库完整测试**

```bash
pytest -q
```

预期：全部通过；若存在环境依赖导致的跳过，应记录跳过数量和原因，不把跳过描述成通过。

- [ ] **步骤 3：执行静态语法检查**

```bash
/home/hpf/miniconda3/envs/homie/bin/python -m py_compile \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py \
  HomieRL/legged_gym/legged_gym/utils/training_manifest.py \
  HomieRL/legged_gym/legged_gym/utils/task_registry.py \
  HomieRL/legged_gym/legged_gym/utils/curriculum_evaluation.py \
  HomieRL/legged_gym/legged_gym/scripts/evaluate_elf3_curriculum.py
```

预期：无输出，退出码为 0。

- [ ] **步骤 4：核对最终差异和工作区**

```bash
git diff --check
git status --short
git log --oneline -6
```

预期：无未提交的本次实现改动；用户原有未跟踪文件 `run_command.md` 保持未修改、未提交。

- [ ] **步骤 5：生成最终 H0 训练命令但不自动启动**

交付以下命令：

```bash
conda activate homie
cd /home/hpf/yuelk/HOMIE_ELF3/HomieRL

python legged_gym/legged_gym/scripts/train.py \
  --task elf3 \
  --num_envs 4096 \
  --headless \
  --command_stage H0 \
  --warm_start \
  --load_run Aug11_21-10-09_elf3_homie \
  --checkpoint 15800 \
  --run_name elf3_walk_priority_H0 \
  --max_iterations 800 \
  --rl_device cuda:0
```

启动前由用户在旧训练终端按 `Ctrl+C` 停止 PID `305026` 对应的退化 run。本实施不自动结束训练进程，也不同时启动第二个 GPU 训练任务。
