# ELF3 Fixed Waist Roll Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the HomieRL ELF3 `waist_x_joint` at 0 rad and migrate its Isaac Gym training contract from 29 to 28 active DOFs.

**Architecture:** Make the HomieRL URDF the source of physical truth by changing the roll joint to `fixed`, then align the ELF3 configuration, observation sizes, and symmetry permutation with the imported 28-DOF order. Preserve the explicit name-based policy mapping and leave the separate Isaac Lab asset and task unchanged.

**Tech Stack:** URDF/XML, Python configuration, PyTorch mirror transforms, pytest, Isaac Gym static integration tests

---

## File Map

- Modify `tests/test_elf3_homie_static.py`: define the expected 28-DOF order, fixed-joint invariant, dimensions, action scatter, and symmetry behavior.
- Modify `HomieRL/legged_gym/tests/test_export_dimensions.py`: verify 78-value one-step observations and 468-value actor histories.
- Modify `HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf`: make `waist_x_joint` fixed at its zero transform.
- Modify `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`: remove the inactive roll joint from active-joint configuration and install the 28-DOF dimensions and mirror mapping. Keep the filename for task import compatibility.
- Modify `docs/elf3_homie.md`: document the HomieRL-only 28-DOF fork while retaining the BXI source model's 29-DOF identity.
- Do not modify files below `isaaclab_ext/`.

### Task 1: Specify The 28-DOF Contract In Tests

**Files:**
- Modify: `tests/test_elf3_homie_static.py:17-114`
- Modify: `tests/test_elf3_homie_static.py:172-329`
- Modify: `HomieRL/legged_gym/tests/test_export_dimensions.py:47-72`

- [ ] **Step 1: Replace the expected active joint order and index constants**

Remove `waist_x_joint` from `ELF3_JOINTS`, then define the policy and upper-body indices from the new order:

```python
ELF3_JOINTS = [
    "waist_y_joint",
    "waist_z_joint",
    "l_hip_y_joint",
    "l_hip_x_joint",
    "l_hip_z_joint",
    "l_knee_y_joint",
    "l_ankle_y_joint",
    "l_ankle_x_joint",
    "r_hip_y_joint",
    "r_hip_x_joint",
    "r_hip_z_joint",
    "r_knee_y_joint",
    "r_ankle_y_joint",
    "r_ankle_x_joint",
    "l_shoulder_y_joint",
    "l_shoulder_x_joint",
    "l_shoulder_z_joint",
    "l_elbow_y_joint",
    "l_wrist_x_joint",
    "l_wrist_y_joint",
    "l_wrist_z_joint",
    "r_shoulder_y_joint",
    "r_shoulder_x_joint",
    "r_shoulder_z_joint",
    "r_elbow_y_joint",
    "r_wrist_x_joint",
    "r_wrist_y_joint",
    "r_wrist_z_joint",
]

POLICY_JOINTS = ELF3_JOINTS[2:14]
UPPER_INDICES = [0, 1, *range(14, 28)]
```

- [ ] **Step 2: Replace the expected DOF mirror permutation and signs**

Use the permutation induced by removing old DOF index 1:

```python
ELF3_DOF_MIRROR_INDICES = [
    0, 1,
    8, 9, 10, 11, 12, 13,
    2, 3, 4, 5, 6, 7,
    21, 22, 23, 24, 25, 26, 27,
    14, 15, 16, 17, 18, 19, 20,
]
ELF3_DOF_MIRROR_SIGNS = [
    1, -1,
    1, -1, -1, 1, 1, -1,
    1, -1, -1, 1, 1, -1,
    1, -1, -1, 1, -1, 1, -1,
    1, -1, -1, 1, -1, 1, -1,
]
```

Keep `ELF3_ACTION_MIRROR_INDICES` and `ELF3_ACTION_MIRROR_SIGNS` unchanged.

- [ ] **Step 3: Add the fixed-roll URDF assertion**

Extend `test_elf3_asset_is_copied_with_expected_urdf_invariants`:

```python
waist_roll = next(joint for joint in root.findall("joint") if joint.get("name") == "waist_x_joint")
assert waist_roll.get("type") == "fixed"
origin = waist_roll.find("origin")
assert origin is not None
assert origin.get("xyz") == "0 0 0"
assert origin.get("rpy") == "0 0 0"
assert waist_roll.find("axis") is None
assert waist_roll.find("limit") is None
```

- [ ] **Step 4: Change the configuration and action-scatter expectations**

Use these assertions in `test_elf3_config_exposes_homie_training_dimensions_and_joint_mapping`:

```python
assert env["num_dofs"] == 28
assert env["num_actions"] == 12
assert env["num_one_step_observations"] == 78
assert env["num_observations"] == 468
assert env["num_one_step_privileged_obs"] == 81
assert env["num_privileged_obs"] == 81
assert "waist_x_joint" not in cfg["init_state"]["default_joint_angles"]
assert "waist_x" not in cfg["control"]["stiffness"]
assert "waist_x" not in cfg["control"]["damping"]
assert lower_indices == list(range(2, 14))
assert upper_indices == UPPER_INDICES
```

Update action scattering to allocate 28 values and use the new indices:

```python
lower_indices = torch.tensor(list(range(2, 14)), dtype=torch.long)
upper_indices = torch.tensor(UPPER_INDICES, dtype=torch.long)
full_actions = torch.zeros(1, 28)
full_actions[:, lower_indices] = policy_actions
full_actions[:, upper_indices] = current_upper_actions

assert torch.equal(full_actions[:, 2:14], policy_actions)
assert torch.equal(full_actions[:, upper_indices], current_upper_actions)
assert full_actions[0, 0].item() == 0.0
assert full_actions[0, 1].item() == -1.0
```

- [ ] **Step 5: Change mirror tensor sizes and one-step slices**

Use `78`, `81`, and `468` for the transform and tensors. Update the one-step layout boundaries:

```python
mirror = MirrorTransform(
    mirror_spec,
    num_one_step_obs=78,
    num_one_step_critic_obs=81,
    actor_history_length=6,
    critic_history_length=1,
    device="cpu",
)
actor_obs = torch.arange(2 * 468, dtype=torch.float).view(2, 468)
critic_obs = torch.arange(2 * 81, dtype=torch.float).view(2, 81)
```

For the one-step mapping test:

```python
one_step = torch.arange(78, dtype=torch.float).unsqueeze(0)
expected[:, 10:38] = one_step[:, 10 + dof_indices] * dof_signs
expected[:, 38:66] = one_step[:, 38 + dof_indices] * dof_signs
expected[:, 66:78] = one_step[:, 66 + action_indices] * action_signs
```

- [ ] **Step 6: Change export dimension expectations**

Update `ExportDimensionTest`:

```python
exporter = helpers.PolicyExporterHIM(
    _ActorCritic(),
    num_one_step_observations=78,
)
obs_history = torch.arange(2 * 468, dtype=torch.float32).reshape(2, 468)
actor_input = exporter(obs_history)

self.assertEqual(actor_input.shape, (2, 83))
torch.testing.assert_close(actor_input[:, :78], obs_history[:, -78:])
```

Set the ONNX dummy configuration to `num_observations=468` and assert shape `(1, 468)`.

- [ ] **Step 7: Run the focused tests and verify the old implementation fails**

Run:

```bash
/home/hpf/miniconda3/envs/air/bin/python -m pytest -q \
  tests/test_elf3_homie_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py
```

Expected: failures report the still-revolute `waist_x_joint`, 29 active joints, old dimensions, and old mirror mapping. Do not change implementation until this failure is observed.

### Task 2: Fix The Physical Joint And Align The Training Configuration

**Files:**
- Modify: `HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf:77-83`
- Modify: `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:7-76`
- Modify: `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py:246-349`
- Test: `tests/test_elf3_homie_static.py`
- Test: `HomieRL/legged_gym/tests/test_export_dimensions.py`

- [ ] **Step 1: Make the waist roll joint fixed at its zero transform**

Replace the URDF joint with:

```xml
  <joint name="waist_x_joint" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="waist_y_link"/>
    <child link="waist_x_link"/>
  </joint>
```

Do not change the link, inertial, visual, or collision definitions.

- [ ] **Step 2: Remove active-joint-only waist roll configuration**

Delete these entries from `Elf3RoughCfg`:

```python
"waist_x_joint": 0.0,
"waist_x": 500,
"waist_x": 3,
```

Do not remove `waist_x_link` references from the URDF because the fixed link remains part of the body tree.

- [ ] **Step 3: Change the environment dimensions**

Set:

```python
class env(LeggedRobotCfg.env):
    num_envs = 4096
    num_actions = 12
    num_dofs = 28
    num_one_step_observations = 2 * num_dofs + 10 + num_actions
    num_one_step_privileged_obs = num_one_step_observations + 3
    num_actor_history = 6
    num_critic_history = 1
    num_observations = num_actor_history * num_one_step_observations
    num_privileged_obs = num_critic_history * num_one_step_privileged_obs
```

This evaluates to `78`, `81`, `468`, and `81` for the derived dimensions.

- [ ] **Step 4: Install the 28-DOF symmetry arrays**

Replace only `dof_mirror_indices` and `dof_mirror_signs` with the exact arrays from Task 1. Keep the action, leading observation, and critic-tail mirror specifications unchanged.

- [ ] **Step 5: Run focused tests and verify they pass**

Run:

```bash
/home/hpf/miniconda3/envs/air/bin/python -m pytest -q \
  tests/test_elf3_homie_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  HomieRL/legged_gym/tests/test_virtual_sole_points.py
```

Expected: all selected tests pass, including fixed-joint parsing, action scatter, double flip, expected signs, exporter slicing, and unchanged virtual sole geometry.

- [ ] **Step 6: Commit the tested asset and training contract**

```bash
git add \
  tests/test_elf3_homie_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py
git commit -m "Fix ELF3 waist roll in HomieRL"
```

### Task 3: Update The HomieRL Migration Documentation

**Files:**
- Modify: `docs/elf3_homie.md`

- [ ] **Step 1: Distinguish the source model from the HomieRL training fork**

Keep the statement that the BXI source asset is `elf3_dof29_hand`, then add:

```markdown
HomieRL 的训练资产将 `waist_x_joint` 固定在 0 rad，因此训练时导入 28 个活动 DOF。
`isaaclab_ext` 保留原始 29 DOF 资产，不属于本次变更范围。
```

- [ ] **Step 2: Replace the HomieRL active-joint table and mappings**

Remove the active `waist_x_joint` row, renumber subsequent rows `0..27`, and document:

```python
lower_dof_indices = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
upper_dof_indices = [0, 1, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
```

- [ ] **Step 3: Replace HomieRL dimensions and nominal configuration examples**

Document:

```python
num_dofs = 28
num_actions = 12
num_one_step_observations = 2 * 28 + 10 + 12  # 78
num_actor_history = 6
num_observations = 78 * 6  # 468
num_one_step_privileged_obs = 78 + 3  # 81
num_critic_history = 1
num_privileged_obs = 81
```

Remove `"waist_x_joint": 0.0` from the nominal active-joint configuration example.

- [ ] **Step 4: Update validation expectations and audit stale values**

Change the asset/config checks to 28 active joints, policy indices `[2..13]`, and dimensions `28/12/78/468/81`. Run:

```bash
rg -n "num_dofs == 29|num_dofs = 29|2 \* 29|== 80|== 480|== 83|indices 为 `\[3\.\.14\]`" docs/elf3_homie.md
```

Expected: no HomieRL training-contract matches. References explicitly describing the untouched BXI or Isaac Lab 29-DOF source are allowed.

- [ ] **Step 5: Commit the documentation update**

```bash
git add docs/elf3_homie.md docs/superpowers/plans/2026-08-11-elf3-fixed-waist-roll.md
git commit -m "Document 28-DOF ELF3 HomieRL contract"
```

### Task 4: Verify Scope And Repository Integrity

**Files:**
- Verify: `HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf`
- Verify: `HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py`
- Verify unchanged: `isaaclab_ext/`

- [ ] **Step 1: Parse the final HomieRL URDF independently**

Run:

```bash
python - <<'PY'
import xml.etree.ElementTree as ET
from pathlib import Path

path = Path("HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf")
root = ET.parse(path).getroot()
active = [joint.get("name") for joint in root.findall("joint") if joint.get("type") != "fixed"]
roll = next(joint for joint in root.findall("joint") if joint.get("name") == "waist_x_joint")
assert len(active) == 28, active
assert active[0:2] == ["waist_y_joint", "waist_z_joint"]
assert active[2:14] == [
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
    "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
    "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
]
assert roll.get("type") == "fixed"
assert roll.find("origin").get("rpy") == "0 0 0"
print("HomieRL ELF3 active DOFs: 28; waist roll: fixed at 0 rad")
PY
```

Expected output: `HomieRL ELF3 active DOFs: 28; waist roll: fixed at 0 rad`.

- [ ] **Step 2: Run all migration-related regression tests**

Run:

```bash
/home/hpf/miniconda3/envs/air/bin/python -m pytest -q \
  tests/test_elf3_homie_static.py \
  tests/test_isaaclab_elf3_static.py \
  HomieRL/legged_gym/tests/test_export_dimensions.py \
  HomieRL/legged_gym/tests/test_virtual_sole_points.py
```

Expected: all tests pass. The Isaac Lab tests continuing to expect 29 DOFs proves the scoped path was not changed.

- [ ] **Step 3: Compile all affected Python modules**

Run:

```bash
python -m py_compile \
  HomieRL/legged_gym/legged_gym/envs/elf3/elf3_29dof_config.py \
  HomieRL/legged_gym/legged_gym/envs/base/legged_robot.py \
  HomieRL/rsl_rl/rsl_rl/algorithms/him_ppo.py
```

Expected: exit code 0 with no output.

- [ ] **Step 4: Confirm Isaac Lab is unchanged and inspect the final diff**

Run:

```bash
git diff HEAD~2 -- isaaclab_ext
git status --short
git log -3 --oneline
```

Expected: no Isaac Lab diff; no uncommitted implementation files; commits show the design, implementation, and documentation changes.

- [ ] **Step 5: Record the runtime limitation**

State in the handoff that full Isaac Gym simulation was not run unless the Isaac Gym runtime is available and a one-environment smoke test was actually executed. Do not infer simulation success from static tests.
