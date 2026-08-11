# ELF3 Fixed Waist Roll Design

## Goal

Fix the ELF3 waist roll joint at the neutral angle in the HomieRL Isaac Gym
training path. The physical asset and the training contract must expose 28
active DOFs instead of retaining a non-moving 29th DOF.

The Isaac Lab extension is explicitly out of scope and remains a 29-DOF ELF3
implementation.

## Asset Change

Change `waist_x_joint` in
`HomieRL/legged_gym/resources/robots/elf3_description/urdf/elf3.urdf` from a
revolute joint to a fixed joint. Preserve its zero origin transform, so the
fixed roll angle is 0 rad. Remove the revolute-only axis and limit elements.

This keeps `waist_x_link` in the kinematic tree while removing
`waist_x_joint` from the active DOF list.

## Training Contract

The resulting active joint order is:

1. `waist_y_joint`
2. `waist_z_joint`
3. Six left-leg joints
4. Six right-leg joints
5. Seven left-arm joints
6. Seven right-arm joints

The policy remains a 12-dimensional leg policy. Its active DOF indices change
from `3..14` to `2..13`; the environment must continue resolving these indices
from `policy_controlled_joints` rather than relying on numeric slices.

The dimensions become:

| Contract | Current | New |
|---|---:|---:|
| Active robot DOFs | 29 | 28 |
| Policy actions | 12 | 12 |
| Upper-body DOFs | 17 | 16 |
| One-step actor observations | 80 | 78 |
| Six-step actor history | 480 | 468 |
| One-step critic observations | 83 | 81 |

Remove `waist_x_joint` from the default joint position map. Remove its
dedicated stiffness and damping entries so the configuration describes only
active joints.

## Symmetry

Retain symmetry augmentation. Rebuild the DOF mirror permutation and signs for
the 28-DOF order:

- `waist_y_joint` maps to itself with positive sign.
- `waist_z_joint` maps to itself with negative sign.
- Left and right leg joints swap using the existing axis signs.
- Left and right arm joints swap using the existing axis signs.
- The 12-dimensional action mirror mapping is unchanged because the policy
  action order is unchanged.

The mirror transform must remain an involution: applying it twice restores the
original actor observation, critic observation, and action tensors.

## Compatibility

Existing 29-DOF ELF3 HomieRL checkpoints are incompatible because the actor
input changes from 480 to 468 values and the estimator's one-step input changes
from 80 to 78 values. Training must start with a model created from the new
configuration.

The G1 task is unchanged. The Isaac Lab ELF3 task and its copied URDF remain
29-DOF by explicit scope decision.

## Validation

Update tests before implementation so they require:

- exactly 28 revolute joints in the HomieRL ELF3 URDF;
- `waist_x_joint` to be fixed at the zero origin;
- the 28-DOF joint order and explicit 12-joint policy mapping;
- observation dimensions `78`, `468`, and `81`;
- action scattering only into the twelve leg joints;
- the new symmetry transform to pass double-flip and expected-sign checks;
- export helpers to accept a 468-value actor history and select the final 78
  values as the current observation.

Run the focused ELF3 tests and Python syntax checks. Full Isaac Gym simulation
is desirable when the runtime is available, but is not required for the
repository-level implementation because this workspace does not provide the
Isaac Gym runtime.
