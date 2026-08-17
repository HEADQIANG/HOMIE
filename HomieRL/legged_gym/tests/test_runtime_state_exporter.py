import math
import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "legged_gym" / "utils" / "runtime_state_exporter.py"
MODULE_SPEC = importlib.util.spec_from_file_location("runtime_state_exporter", MODULE_PATH)
runtime_state_exporter = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(runtime_state_exporter)

ENV_ID = runtime_state_exporter.ENV_ID
read_reset_state = runtime_state_exporter.read_reset_state
read_rigid_body_properties = runtime_state_exporter.read_rigid_body_properties
read_contact_state = runtime_state_exporter.read_contact_state

import torch


class FakeVec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


class FakeMat33:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


class FakeRigidBodyProperty:
    def __init__(self, mass, com, inertia):
        self.mass = mass
        self.com = com
        self.inertia = inertia


class FakeGym:
    def __init__(self, properties):
        self.properties = properties
        self.calls = []

    def get_actor_rigid_body_properties(self, env_handle, actor_handle):
        self.calls.append((env_handle, actor_handle))
        return self.properties


class TrackedTensorSlice:
    def __init__(self, tensor, name, events):
        self.tensor = tensor
        self.name = name
        self.events = events

    def detach(self):
        self.events.append((self.name, "detach"))
        return self

    def cpu(self):
        self.events.append((self.name, "cpu"))
        return self

    def tolist(self):
        self.events.append((self.name, "tolist"))
        return self.tensor.tolist()


class TrackedTensor:
    def __init__(self, tensor, name, events):
        self.tensor = tensor
        self.name = name
        self.events = events
        self.shape = tensor.shape

    def __getitem__(self, index):
        self.events.append((self.name, "index", index))
        return TrackedTensorSlice(self.tensor[index], self.name, self.events)


class FakeEnv:
    def __init__(self):
        self.num_envs = 2
        self.envs = ["env-zero", "env-one"]
        self.actor_handles = ["actor-zero", "actor-one"]
        self.body_names = ["base", "foot"]
        self.dof_names = ["hip", "knee"]
        self.gym = FakeGym(
            [
                FakeRigidBodyProperty(
                    4.0,
                    FakeVec3(0.1, 0.2, 0.3),
                    FakeMat33(
                        FakeVec3(1.0, 4.0, 7.0),
                        FakeVec3(2.0, 5.0, 8.0),
                        FakeVec3(3.0, 6.0, 9.0),
                    ),
                ),
                FakeRigidBodyProperty(
                    1.5,
                    FakeVec3(-0.1, 0.0, 0.2),
                    FakeMat33(
                        FakeVec3(10.0, 13.0, 16.0),
                        FakeVec3(11.0, 14.0, 17.0),
                        FakeVec3(12.0, 15.0, 18.0),
                    ),
                ),
            ]
        )
        self.root_states = torch.tensor(
            [
                [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.4, 4.0, 5.0, 6.0, 0.4, 0.5, 0.6],
                [101.0, 102.0, 103.0, 0.1, 0.2, 0.3, 0.4, 104.0, 105.0, 106.0, 10.4, 10.5, 10.6],
            ],
            dtype=torch.float64,
        )
        self.dof_pos = torch.tensor([[0.7, 0.8], [10.7, 10.8]], dtype=torch.float64)
        self.dof_vel = torch.tensor([[1.7, 1.8], [11.7, 11.8]], dtype=torch.float64)
        self.rigid_body_states = torch.tensor(
            [
                [
                    [11.0, 12.0, 13.0, 0.0, 0.1, 0.2, 0.3, 14.0, 15.0, 16.0, 0.4, 0.5, 0.6],
                    [21.0, 22.0, 23.0, 0.4, 0.5, 0.6, 0.7, 24.0, 25.0, 26.0, 0.7, 0.8, 0.9],
                ],
                [
                    [111.0, 112.0, 113.0, 0.0, 0.1, 0.2, 0.3, 114.0, 115.0, 116.0, 10.4, 10.5, 10.6],
                    [121.0, 122.0, 123.0, 0.4, 0.5, 0.6, 0.7, 124.0, 125.0, 126.0, 10.7, 10.8, 10.9],
                ],
            ],
            dtype=torch.float64,
        )
        self.contact_forces = torch.tensor(
            [
                [[0.6, 0.8, 0.0], [0.0, 0.0, 2.0]],
                [[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]],
            ],
            dtype=torch.float32,
        )
        self.feet_indices = torch.tensor([1, 0])
        self.contact_filt = torch.tensor([[True, False], [False, False]])
        self.reset_buf = torch.tensor([0, 1])
        self.dt = 0.02


def test_reads_env_zero_runtime_properties_and_reset_state():
    env = FakeEnv()

    properties, total_mass = read_rigid_body_properties(env)
    reset_state = read_reset_state(env)

    assert ENV_ID == 0
    assert env.gym.calls == [("env-zero", "actor-zero")]
    assert total_mass == 5.5
    assert properties == [
        {
            "name": "base",
            "mass_kg": 4.0,
            "com_link_m": [0.1, 0.2, 0.3],
            "inertia_link_kg_m2": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        },
        {
            "name": "foot",
            "mass_kg": 1.5,
            "com_link_m": [-0.1, 0.0, 0.2],
            "inertia_link_kg_m2": [[10.0, 11.0, 12.0], [13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
        },
    ]
    assert reset_state == {
        "base": {
            "position_world_m": [1.0, 2.0, 3.0],
            "orientation_world_xyzw": [0.1, 0.2, 0.3, 0.4],
            "linear_velocity_world_m_s": [4.0, 5.0, 6.0],
            "angular_velocity_world_rad_s": [0.4, 0.5, 0.6],
        },
        "dofs": [
            {"name": "hip", "position_rad": 0.7, "velocity_rad_s": 1.7},
            {"name": "knee", "position_rad": 0.8, "velocity_rad_s": 1.8},
        ],
        "rigid_bodies": [
            {
                "name": "base",
                "position_world_m": [11.0, 12.0, 13.0],
                "orientation_world_xyzw": [0.0, 0.1, 0.2, 0.3],
                "linear_velocity_world_m_s": [14.0, 15.0, 16.0],
                "angular_velocity_world_rad_s": [0.4, 0.5, 0.6],
            },
            {
                "name": "foot",
                "position_world_m": [21.0, 22.0, 23.0],
                "orientation_world_xyzw": [0.4, 0.5, 0.6, 0.7],
                "linear_velocity_world_m_s": [24.0, 25.0, 26.0],
                "angular_velocity_world_rad_s": [0.7, 0.8, 0.9],
            },
        ],
    }


def test_reads_only_env_zero_before_copying_each_state_tensor():
    env = FakeEnv()
    events = []
    for name in ("root_states", "dof_pos", "dof_vel", "rigid_body_states"):
        setattr(env, name, TrackedTensor(getattr(env, name), name, events))

    read_reset_state(env)

    assert events == [
        ("root_states", "index", 0),
        ("root_states", "detach"),
        ("root_states", "cpu"),
        ("root_states", "tolist"),
        ("dof_pos", "index", 0),
        ("dof_pos", "detach"),
        ("dof_pos", "cpu"),
        ("dof_pos", "tolist"),
        ("dof_vel", "index", 0),
        ("dof_vel", "detach"),
        ("dof_vel", "cpu"),
        ("dof_vel", "tolist"),
        ("rigid_body_states", "index", 0),
        ("rigid_body_states", "detach"),
        ("rigid_body_states", "cpu"),
        ("rigid_body_states", "tolist"),
    ]


def test_uses_num_envs_for_runtime_state_shape_validation():
    env = FakeEnv()
    env.envs = ["env-zero"]

    reset_state = read_reset_state(env)

    assert reset_state["base"]["position_world_m"] == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("mutate", "field_name"),
    [
        (lambda env: setattr(env, "body_names", ["base"]), "body_names"),
        (lambda env: setattr(env, "dof_vel", torch.zeros(2, 1)), "dof_vel"),
        (lambda env: env.root_states.__setitem__((0, 0), math.nan), "root_states"),
    ],
)
def test_rejects_invalid_runtime_state_inputs(mutate, field_name):
    env = FakeEnv()
    mutate(env)

    with pytest.raises(ValueError, match=field_name):
        if field_name == "body_names":
            read_rigid_body_properties(env)
        else:
            read_reset_state(env)


def test_contact_record_uses_all_bodies_strict_threshold_and_named_foot_filter():
    env = FakeEnv()

    contact_state = read_contact_state(
        env, step=0, phase="post_reset", contact_threshold_n=1.0
    )

    assert contact_state == {
        "step": 0,
        "time_s": 0.0,
        "phase": "post_reset",
        "reset_occurred": False,
        "bodies": [
            {
                "name": "base",
                "net_force_world_n": [0.6000000238418579, 0.800000011920929, 0.0],
                "magnitude_n": 1.0,
                "in_contact": False,
            },
            {
                "name": "foot",
                "net_force_world_n": [0.0, 0.0, 2.0],
                "magnitude_n": 2.0,
                "in_contact": True,
            },
        ],
        "feet_contact_filt": {"foot": True, "base": False},
    }


def test_contact_record_uses_policy_step_time_and_actual_reset_buffer():
    env = FakeEnv()
    env.reset_buf[ENV_ID] = 1

    contact_state = read_contact_state(env, step=3, phase="policy_step")

    assert contact_state["step"] == 3
    assert contact_state["time_s"] == 0.06
    assert contact_state["phase"] == "policy_step"
    assert contact_state["reset_occurred"] is True


@pytest.mark.parametrize(
    ("mutate", "field_name"),
    [
        (lambda env: setattr(env, "contact_forces", torch.zeros(2, 3, 3)), "contact_forces"),
        (lambda env: setattr(env, "feet_indices", torch.tensor([0, 0])), "feet_indices"),
        (lambda env: setattr(env, "feet_indices", torch.tensor([True, False])), "feet_indices"),
        (lambda env: setattr(env, "feet_indices", torch.tensor([1.0, 0.0])), "feet_indices"),
        (lambda env: setattr(env, "feet_indices", torch.tensor(0)), "feet_indices"),
        (lambda env: env.contact_forces.__setitem__((0, 0, 0), math.inf), "contact_forces"),
        (lambda env: setattr(env, "contact_filt", torch.tensor([[math.nan, 0.0], [0.0, 0.0]])), "contact_filt"),
        (lambda env: setattr(env, "contact_filt", torch.tensor([[0.5, 0.0], [0.0, 0.0]])), "contact_filt"),
        (lambda env: env.reset_buf.__setitem__(ENV_ID, -1), "reset_buf"),
    ],
)
def test_rejects_invalid_contact_state_inputs(mutate, field_name):
    env = FakeEnv()
    mutate(env)

    with pytest.raises(ValueError, match=field_name):
        read_contact_state(env, step=0, phase="post_reset")
