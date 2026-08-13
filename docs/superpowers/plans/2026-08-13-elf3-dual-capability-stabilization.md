# ELF3 下蹲与高位行走双能力稳定化实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 通过 `60/15/15/10` 模式分布和低强度 PPO 更新，同时保留 ELF3 的 `1.0 → 0.30 → 1.0 m` 下蹲恢复能力，并逐阶段训练其在 `1.0 m` 高度稳定站立和行走。

**Architecture:** 训练分布和 PPO 参数由 ELF3 专用配置覆盖，不修改公共 PPO 算法。训练 manifest 新增实际 `ppo` 参数并在同阶段恢复时校验；现有独立评估继续把高位行走、静态下蹲和完整恢复全部作为晋级硬门槛。

**Tech Stack:** Python 3.8、PyTorch、NumPy、Isaac Gym、rsl_rl、pytest、TensorBoard、JSON

---

## 文件结构

- 修改 `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`：课程模式概率和 ELF3 PPO 稳定化参数。
- 修改 `HomieRL/legged_gym/legged_gym/utils/training_manifest.py`：记录并校验实际 PPO 参数。
- 修改 `HomieRL/legged_gym/legged_gym/utils/task_registry.py`：将当前 algorithm 配置传入 manifest 构建器。
- 修改 `tests/test_elf3_command_curriculum.py`：验证新模式采样边界和统计分布。
- 修改 `tests/test_elf3_homie_static.py`：验证 ELF3 静态配置。
- 修改 `tests/test_training_manifest.py`：验证 PPO manifest 内容和恢复合约。
- 修改 `README.md`：给出双能力训练、评估和手工停止流程。

### 任务 1：调整训练分布与 PPO 稳定化参数

**文件：**
- 修改：`tests/test_elf3_command_curriculum.py`
- 修改：`tests/test_elf3_homie_static.py:240-290`
- 修改：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:86-142,332-337`

- [ ] **步骤 1：先修改课程单元测试以表达新分布**

在 `tests/test_elf3_command_curriculum.py` 的 `make_cfg()` 中写入：

```python
mode_probabilities=[0.60, 0.15, 0.15, 0.10],
```

将概率边界测试改成覆盖四个新区间：

```python
def test_sample_modes_maps_probability_boundaries():
    curriculum = load_module()
    draws = torch.tensor(
        [0.0, 0.59, 0.60, 0.749, 0.75, 0.899, 0.90, 0.999]
    )

    modes = curriculum.sample_modes(
        draws, [0.60, 0.15, 0.15, 0.10]
    )

    assert modes.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
```

将统计分布测试中的显式概率和期望值改为：

```python
probabilities = torch.tensor([0.60, 0.15, 0.15, 0.10])
modes = curriculum.sample_modes(draws, probabilities.tolist())
fractions = torch.bincount(modes, minlength=4).float() / modes.numel()

torch.testing.assert_close(
    fractions,
    probabilities,
    atol=0.005,
    rtol=0.0,
)
```

- [ ] **步骤 2：增加 ELF3 静态配置断言**

在 `test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping()` 中将模式概率断言改为：

```python
assert curriculum["mode_probabilities"] == [0.60, 0.15, 0.15, 0.10]
```

并在 PPO 断言区加入：

```python
assert ppo["algorithm"]["learning_rate"] == 1e-4
assert ppo["algorithm"]["schedule"] == "fixed"
assert ppo["algorithm"]["entropy_coef"] == 0.001
```

- [ ] **步骤 3：运行定向测试并确认 RED**

```bash
pytest -q \
  tests/test_elf3_command_curriculum.py::test_sample_modes_maps_probability_boundaries \
  tests/test_elf3_command_curriculum.py::test_sample_modes_matches_configured_distribution \
  tests/test_elf3_homie_static.py::test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping
```

预期：纯采样函数使用显式新概率时通过；静态配置仍返回旧概率和旧 PPO 参数，因此失败。

- [ ] **步骤 4：最小修改 ELF3 配置**

在 `commands.crouch_walk_curriculum` 中替换：

```python
mode_probabilities = [0.60, 0.15, 0.15, 0.10]
```

在 `Elf3RoughCfgPPO.algorithm` 中显式覆盖：

```python
learning_rate = 1e-4
schedule = "fixed"
entropy_coef = 0.001
```

保留 `use_flip`、`symmetry_scale`、网络结构和 PPO 公共实现不变。

- [ ] **步骤 5：运行课程与静态测试并确认 GREEN**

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
git commit -m "Stabilize ELF3 dual-capability training parameters"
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
    "mode_probabilities": [0.60, 0.15, 0.15, 0.10],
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

- [ ] **步骤 4：运行测试并确认 RED**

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

现有 schema 数值保持不变。缺少 `ppo` 的旧课程 manifest 不能用于新配置的同阶段
`--resume`，但旧 checkpoint 仍可通过 `--warm_start` 作为新 run 的权重来源。

- [ ] **步骤 6：从 task registry 传入有效 algorithm 配置**

在 `build_manifest()` 调用中加入：

```python
algorithm_cfg=train_cfg.algorithm,
```

该值来自命令行覆盖完成后的 `train_cfg`，因此 manifest 记录实际运行参数。

- [ ] **步骤 7：运行 manifest 测试并确认 GREEN**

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

### 任务 3：更新双能力训练说明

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
  --run_name elf3_dual_capability_H0 \
  --max_iterations 800 \
  --rl_device cuda:0
```

明确写出退化 run `Aug13_16-20-26_elf3_crouch_walk_H0` 不得作为来源。

- [ ] **步骤 2：记录固定参数和训练检查规则**

在命令后写明：

```text
该配置使用 WALK/HIGH_STAND/CROUCH_LOW/CROUCH_FULL = 60/15/15/10，
PPO 使用固定 learning_rate=1e-4 和 entropy_coef=0.001。
每阶段最多训练 800 iterations，每 200 iterations 评估一次；达到全部晋级条件后可提前结束。
```

列出手工停止条件：

```text
- iteration 200 时 mean_episode_length 持续低于 800；
- Policy/mean_noise_std 超过 0.60；
- 任一下蹲模式的 rollout 驻留比例显著低于配置且由提前终止导致；
- 连续两个 checkpoint 的行走或下蹲恢复评估都差于来源 checkpoint。
```

- [ ] **步骤 3：明确双能力晋级规则**

将原训练说明更新为：

```text
同一阶段最近连续三个 checkpoint 必须全部通过 walk、static 和 recovery 三套测试。
训练日志还必须满足 mean_episode_length >= 900、Policy/mean_noise_std <= 0.55。
下蹲失败不得由行走得分抵消，行走失败也不得由下蹲得分抵消。
```

保留现有评估命令和 `passed/failures` JSON 说明，不增加 `promotion_passed` 字段。

- [ ] **步骤 4：检查文档内容和差异**

```bash
rg -n "max_iterations|60/15/15/10|entropy_coef|mean_noise_std|static|recovery" README.md
git diff --check -- README.md
```

预期：训练命令为 `800`，双能力参数、晋级语义和停止规则均存在，且无空白错误。

- [ ] **步骤 5：提交训练说明**

```bash
git add README.md
git commit -m "Document ELF3 dual-capability training workflow"
```

### 任务 4：执行完整回归验证

**文件：**
- 验证：`HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`
- 验证：`HomieRL/legged_gym/legged_gym/utils/training_manifest.py`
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

预期：全部通过，并确认原有完整三套评估门槛未被破坏。

- [ ] **步骤 2：运行仓库完整测试**

```bash
pytest -q
```

预期：全部通过；若存在环境依赖导致的跳过，记录跳过数量和原因，不把跳过描述成通过。

- [ ] **步骤 3：执行静态语法检查**

```bash
/home/hpf/miniconda3/envs/homie/bin/python -m py_compile \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py \
  HomieRL/legged_gym/legged_gym/utils/training_manifest.py \
  HomieRL/legged_gym/legged_gym/utils/task_registry.py
```

预期：无输出，退出码为 0。

- [ ] **步骤 4：核对最终差异和工作区**

```bash
git diff --check
git status --short
git log --oneline -8
```

预期：无未提交的本次实现改动；用户原有未跟踪文件 `run_command.md` 保持未修改、未提交。

- [ ] **步骤 5：交付新的 H0 训练命令但不自动启动**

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
  --run_name elf3_dual_capability_H0 \
  --max_iterations 800 \
  --rl_device cuda:0
```

本实施不自动启动 GPU 训练。训练开始后首先检查 iteration `0/200` 的 episode 长度、policy
std、四模式驻留比例，并对 `model_200.pt` 执行完整 walk/static/recovery 独立评估。

