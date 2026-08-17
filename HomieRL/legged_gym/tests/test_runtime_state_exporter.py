import importlib
import itertools
import inspect
import json
import math
import importlib.util
import os
import fcntl
import errno
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = PROJECT_ROOT / "legged_gym"
PLAY_MODULE_PATH = PACKAGE_DIR / "scripts" / "play.py"
MODULE_PATH = PACKAGE_DIR / "utils" / "runtime_state_exporter.py"
MODULE_SPEC = importlib.util.spec_from_file_location("runtime_state_exporter", MODULE_PATH)
runtime_state_exporter = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(runtime_state_exporter)

ENV_ID = runtime_state_exporter.ENV_ID
read_reset_state = runtime_state_exporter.read_reset_state
read_rigid_body_properties = runtime_state_exporter.read_rigid_body_properties
read_contact_state = runtime_state_exporter.read_contact_state
RuntimeStateExporter = runtime_state_exporter.RuntimeStateExporter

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


class FaultyTraceFile:
    def __init__(self, trace_file, failure):
        self._trace_file = trace_file
        self.failure = failure
        self._failed_once = False

    @property
    def closed(self):
        return self._trace_file.closed

    def fileno(self):
        return self._trace_file.fileno()

    def tell(self):
        return self._trace_file.tell()

    def seek(self, offset):
        return self._trace_file.seek(offset)

    def truncate(self, offset=None):
        return self._trace_file.truncate(offset)

    def write(self, value):
        if self.failure == "partial_write" and not self._failed_once:
            self._failed_once = True
            self._trace_file.write(value[: len(value) // 2])
            raise OSError("partial write failure")
        if self.failure == "keyboard_interrupt" and not self._failed_once:
            self._failed_once = True
            self._trace_file.write(value[: len(value) // 2])
            raise KeyboardInterrupt("interrupted write")
        if self.failure == "write":
            raise OSError("write failure")
        return self._trace_file.write(value)

    def flush(self):
        if self.failure == "flush" and not self._failed_once:
            self._failed_once = True
            raise OSError("flush failure")
        return self._trace_file.flush()

    def close(self):
        self._trace_file.close()
        if self.failure == "close":
            raise OSError("close failure")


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


class PlayFakeEnv:
    def __init__(self, events):
        self.events = events
        self.commands = torch.zeros(1, 5)
        self.action_curriculum_ratio = 1.0
        self.device = "cpu"
        self.max_episode_length = 1
        self.dt = 0.02
        self.actor_proprioceptive_obs_length = 8
        self.num_one_step_obs = 8
        self.commands_scale = torch.ones(3)
        self._step = 0

    def reset(self):
        self.events.append(("reset",))
        return torch.zeros(1, 8), None

    def step(self, actions):
        self._step += 1
        self.events.append(("step", self._step))
        return torch.zeros(1, 8), None, None, None, None, None, None


_PLAY_MODULE_SEQUENCE = itertools.count()


def _load_play_module():
    dependency_names = (
        "isaacgym",
        "legged_gym",
        "legged_gym.envs",
        "legged_gym.utils",
        "legged_gym.utils.command_curriculum",
        "legged_gym.utils.height_trajectory",
        "legged_gym.utils.inference_mode",
        "legged_gym.utils.runtime_state_exporter",
        "legged_gym.scripts",
        "legged_gym.scripts.play",
    )
    missing = object()
    previous_modules = {
        name: sys.modules.get(name, missing) for name in dependency_names
    }
    parent_states = []
    for module_name, attribute_names in (
        ("legged_gym", ("envs", "utils", "scripts")),
        (
            "legged_gym.utils",
            (
                "command_curriculum",
                "height_trajectory",
                "inference_mode",
                "runtime_state_exporter",
            ),
        ),
        ("legged_gym.scripts", ("play",)),
    ):
        parent = previous_modules.get(module_name, missing)
        if isinstance(parent, types.ModuleType):
            parent_states.append(
                (
                    parent,
                    {
                        name: getattr(parent, name, missing)
                        for name in attribute_names
                    },
                )
            )

    isaacgym_stub = types.ModuleType("isaacgym")
    envs_stub = types.ModuleType("legged_gym.envs")
    envs_stub.__path__ = [str(PACKAGE_DIR / "envs")]
    utils_stub = types.ModuleType("legged_gym.utils")
    utils_stub.__path__ = [str(PACKAGE_DIR / "utils")]
    utils_stub.get_args = lambda **kwargs: None
    utils_stub.export_policy_as_jit = lambda *args, **kwargs: None
    utils_stub.task_registry = SimpleNamespace()
    utils_stub.Logger = object
    try:
        for name in dependency_names:
            sys.modules.pop(name, None)

        package_spec = importlib.util.spec_from_file_location(
            "legged_gym",
            PACKAGE_DIR / "__init__.py",
            submodule_search_locations=[str(PACKAGE_DIR)],
        )
        package = importlib.util.module_from_spec(package_spec)
        sys.modules["legged_gym"] = package
        package_spec.loader.exec_module(package)

        sys.modules["isaacgym"] = isaacgym_stub
        sys.modules["legged_gym.envs"] = envs_stub
        sys.modules["legged_gym.utils"] = utils_stub
        package.envs = envs_stub
        package.utils = utils_stub

        module_name = "_play_runtime_export_under_test_%d" % next(
            _PLAY_MODULE_SEQUENCE
        )
        spec = importlib.util.spec_from_file_location(module_name, PLAY_MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous_module in previous_modules.items():
            if previous_module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_module
        for parent, previous_attributes in parent_states:
            for name, previous_attribute in previous_attributes.items():
                if previous_attribute is missing:
                    if hasattr(parent, name):
                        delattr(parent, name)
                else:
                    setattr(parent, name, previous_attribute)

    assert Path(module.__file__).resolve() == PLAY_MODULE_PATH
    return module


def _play_args(*, runtime_export_dir=None, task="elf3"):
    return SimpleNamespace(
        task=task,
        runtime_export_dir=runtime_export_dir,
        command_stage="H0",
        play_mode="walk",
        height_trajectory=False,
        x_vel=0.0,
        y_vel=0.0,
        yaw_vel=0.0,
        height_start=None,
        height_min=None,
        height_initial_hold_s=1.0,
        height_down_s=3.0,
        height_low_hold_s=1.0,
        height_up_s=3.0,
        freeze_upper_body=False,
    )


def _configure_play_runtime(monkeypatch, play_module, events):
    env_cfg = SimpleNamespace(
        commands=SimpleNamespace(ranges=SimpleNamespace(height=[-0.5, 0.0])),
        rewards=SimpleNamespace(base_height_target=1.0),
        env=SimpleNamespace(num_envs=1),
        terrain=SimpleNamespace(),
        noise=SimpleNamespace(),
        domain_rand=SimpleNamespace(),
        asset=SimpleNamespace(),
        viewer=SimpleNamespace(pos=[1.0, 2.0, 3.0], lookat=[0.0, 0.0, 0.0]),
    )
    train_cfg = SimpleNamespace(
        runner=SimpleNamespace(resume=False, experiment_name="test")
    )
    env = PlayFakeEnv(events)

    class FakeRunner:
        def get_inference_policy(self, device):
            def policy(obs):
                events.append(("policy",))
                return torch.zeros(1, 1)

            return policy

    class FakeTaskRegistry:
        def get_cfgs(self, name):
            events.append(("get_cfgs", name))
            return env_cfg, train_cfg

        def make_env(self, name, args, env_cfg):
            events.append(("make_env", name))
            return env, None

        def make_alg_runner(self, env, name, args, train_cfg):
            events.append(("make_alg_runner", name))
            return FakeRunner(), train_cfg

    monkeypatch.setattr(play_module, "task_registry", FakeTaskRegistry())
    monkeypatch.setattr(
        play_module,
        "configure_inference_stage",
        lambda **kwargs: {"name": "H0"},
    )
    monkeypatch.setattr(
        play_module,
        "resolve_play_command",
        lambda **kwargs: {"mode": "walk", "x_vel": 0.0, "y_vel": 0.0, "yaw_vel": 0.0},
    )
    monkeypatch.setattr(play_module, "training_height_bounds", lambda **kwargs: (0.5, 1.0))
    monkeypatch.setattr(play_module, "resolve_inference_height_start", lambda **kwargs: 1.0)
    monkeypatch.setattr(play_module, "validate_height_trajectory", lambda **kwargs: None)
    monkeypatch.setattr(
        play_module,
        "set_policy_commands",
        lambda **kwargs: events.append(("set_policy_commands",)),
    )
    monkeypatch.setattr(play_module, "EXPORT_POLICY", False, raising=False)
    monkeypatch.setattr(play_module, "MOVE_CAMERA", False, raising=False)
    return env


def _install_tracking_exporter(monkeypatch, play_module, events):
    class TrackingExporter:
        def __init__(self, actual_env, actual_output_dir, *, task):
            events.append(("exporter_init", actual_env, actual_output_dir, task))

        def __enter__(self):
            events.append(("exporter_enter",))
            return self

        def capture_reset_snapshot(self):
            events.append(("capture_reset_snapshot",))

        def record_contact_step(self, step):
            events.append(("record_contact_step", step))

        def __exit__(self, exc_type, exc_value, traceback):
            events.append(("exporter_exit", exc_type))

    monkeypatch.setattr(play_module, "RuntimeStateExporter", TrackingExporter)


def test_play_runtime_export_loader_restores_package_import_state():
    package = importlib.import_module("legged_gym")
    missing = object()
    previous_scripts_module = sys.modules.get("legged_gym.scripts", missing)
    previous_scripts_attribute = getattr(package, "scripts", missing)
    scripts_package = importlib.import_module("legged_gym.scripts")
    package_path = Path(package.__file__).resolve().parent
    module_names = (
        "isaacgym",
        "legged_gym.envs",
        "legged_gym.utils",
        "legged_gym.utils.command_curriculum",
        "legged_gym.utils.height_trajectory",
        "legged_gym.utils.inference_mode",
        "legged_gym.utils.runtime_state_exporter",
        "legged_gym.scripts.play",
    )
    previous_modules = {name: sys.modules.get(name, missing) for name in module_names}
    previous_attributes = {
        name: getattr(package, name, missing) for name in ("envs", "utils")
    }
    previous_play_attribute = getattr(scripts_package, "play", missing)

    baseline_isaacgym = types.ModuleType("isaacgym")
    baseline_envs = types.ModuleType("legged_gym.envs")
    baseline_utils = types.ModuleType("legged_gym.utils")
    baseline_utils.__path__ = [str(package_path / "utils")]
    baseline_utils.get_args = lambda **kwargs: None
    baseline_utils.export_policy_as_jit = lambda *args, **kwargs: None
    baseline_utils.task_registry = SimpleNamespace(source="baseline")
    baseline_utils.Logger = object

    baseline_command_curriculum = types.ModuleType(
        "legged_gym.utils.command_curriculum"
    )
    baseline_command_curriculum.configure_inference_stage = lambda **kwargs: None
    baseline_command_curriculum.resolve_inference_height_start = (
        lambda **kwargs: None
    )
    baseline_height_trajectory = types.ModuleType(
        "legged_gym.utils.height_trajectory"
    )
    baseline_height_trajectory.height_at_time = lambda **kwargs: None
    baseline_height_trajectory.set_policy_commands = lambda **kwargs: None
    baseline_height_trajectory.training_height_bounds = lambda **kwargs: None
    baseline_height_trajectory.validate_height_trajectory = lambda **kwargs: None
    baseline_inference_mode = types.ModuleType("legged_gym.utils.inference_mode")
    baseline_inference_mode.CROUCH = "baseline-crouch"
    baseline_inference_mode.resolve_play_command = lambda **kwargs: None
    baseline_runtime_exporter = types.ModuleType(
        "legged_gym.utils.runtime_state_exporter"
    )
    baseline_runtime_exporter.RuntimeStateExporter = type(
        "BaselineRuntimeStateExporter", (), {}
    )
    baseline_submodules = {
        "legged_gym.utils.command_curriculum": baseline_command_curriculum,
        "legged_gym.utils.height_trajectory": baseline_height_trajectory,
        "legged_gym.utils.inference_mode": baseline_inference_mode,
        "legged_gym.utils.runtime_state_exporter": baseline_runtime_exporter,
    }
    sys.modules["isaacgym"] = baseline_isaacgym
    sys.modules["legged_gym.envs"] = baseline_envs
    sys.modules["legged_gym.utils"] = baseline_utils
    for name, baseline_submodule in baseline_submodules.items():
        sys.modules[name] = baseline_submodule
        setattr(baseline_utils, name.rsplit(".", 1)[1], baseline_submodule)
    sys.modules.pop("legged_gym.scripts.play", None)
    package.envs = baseline_envs
    if hasattr(package, "utils"):
        delattr(package, "utils")

    try:
        isolated_module = _load_play_module()

        assert isolated_module.__name__.startswith("_play_runtime_export_under_test_")
        assert isolated_module.__name__ not in sys.modules
        assert "legged_gym.scripts.play" not in sys.modules
        assert sys.modules["legged_gym"] is package
        assert sys.modules["isaacgym"] is baseline_isaacgym
        assert sys.modules["legged_gym.envs"] is baseline_envs
        assert sys.modules["legged_gym.utils"] is baseline_utils
        for name, baseline_submodule in baseline_submodules.items():
            short_name = name.rsplit(".", 1)[1]
            assert sys.modules[name] is baseline_submodule
            assert getattr(baseline_utils, short_name) is baseline_submodule
        assert package.envs is baseline_envs
        assert not hasattr(package, "utils")
        assert (
            isolated_module.RuntimeStateExporter
            is not baseline_runtime_exporter.RuntimeStateExporter
        )

        canonical_module = importlib.import_module("legged_gym.scripts.play")
        assert canonical_module is not isolated_module
        assert canonical_module.task_registry is baseline_utils.task_registry
    finally:
        for name, previous_module in previous_modules.items():
            if previous_module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_module
        for name, previous_attribute in previous_attributes.items():
            if previous_attribute is missing:
                if hasattr(package, name):
                    delattr(package, name)
            else:
                setattr(package, name, previous_attribute)
        if previous_play_attribute is missing:
            if hasattr(scripts_package, "play"):
                delattr(scripts_package, "play")
        else:
            scripts_package.play = previous_play_attribute
        if previous_scripts_module is missing:
            sys.modules.pop("legged_gym.scripts", None)
        else:
            sys.modules["legged_gym.scripts"] = previous_scripts_module
        if previous_scripts_attribute is missing:
            if hasattr(package, "scripts"):
                delattr(package, "scripts")
        else:
            package.scripts = previous_scripts_attribute


def test_play_runtime_export_loader_uses_current_checkout():
    play_module = _load_play_module()

    assert Path(play_module.__file__).resolve() == PLAY_MODULE_PATH
    assert play_module.LEGGED_GYM_ROOT_DIR == str(PROJECT_ROOT)
    exporter_source = inspect.getsourcefile(play_module.RuntimeStateExporter.__init__)
    assert Path(exporter_source).resolve() == MODULE_PATH


def test_play_runtime_export_parameter_is_opt_in_and_last():
    play_module = _load_play_module()

    parameter = play_module.PLAY_CUSTOM_PARAMETERS[-1]

    assert parameter == {
        "name": "--runtime_export_dir",
        "type": str,
        "default": None,
        "help": "Export env 0 runtime physics, reset state, and contact trace.",
    }


def test_play_runtime_export_rejects_non_elf3_before_config_side_effects(monkeypatch):
    play_module = _load_play_module()
    calls = []

    class RejectingRegistry:
        def get_cfgs(self, name):
            calls.append(("get_cfgs", name))
            pytest.fail("play read task config before rejecting runtime export")

    monkeypatch.setattr(play_module, "task_registry", RejectingRegistry())

    with pytest.raises(
        ValueError,
        match="^runtime state export only supports --task elf3$",
    ):
        play_module.play(_play_args(runtime_export_dir="unused", task="g1"))

    assert calls == []


def test_play_runtime_export_captures_after_reset_and_records_after_each_step(
    tmp_path, monkeypatch
):
    play_module = _load_play_module()
    events = []
    env = _configure_play_runtime(monkeypatch, play_module, events)
    output_dir = tmp_path / "runtime-state"
    _install_tracking_exporter(monkeypatch, play_module, events)

    play_module.play(_play_args(runtime_export_dir=str(output_dir)))

    exporter_events = [
        event
        for event in events
        if event[0]
        in {
            "reset",
            "exporter_init",
            "exporter_enter",
            "capture_reset_snapshot",
            "step",
            "record_contact_step",
            "exporter_exit",
        }
    ]
    assert exporter_events[:4] == [
        ("reset",),
        ("exporter_init", env, str(output_dir), "elf3"),
        ("exporter_enter",),
        ("capture_reset_snapshot",),
    ]
    assert exporter_events[4:-1] == [
        event
        for step in range(1, 11)
        for event in (("step", step), ("record_contact_step", step))
    ]
    assert exporter_events[-1] == ("exporter_exit", None)


def test_play_runtime_export_preserves_step_errors_while_closing_exporter(
    tmp_path, monkeypatch
):
    play_module = _load_play_module()
    events = []
    env = _configure_play_runtime(monkeypatch, play_module, events)
    _install_tracking_exporter(monkeypatch, play_module, events)

    def fail_step(actions):
        raise RuntimeError("step boom")

    monkeypatch.setattr(env, "step", fail_step)

    with pytest.raises(RuntimeError, match="^step boom$"):
        play_module.play(_play_args(runtime_export_dir=str(tmp_path / "runtime-state")))

    assert ("exporter_exit", RuntimeError) in events


def test_play_runtime_export_disabled_uses_nullcontext_without_exporter_io(
    tmp_path, monkeypatch
):
    play_module = _load_play_module()
    events = []
    env = _configure_play_runtime(monkeypatch, play_module, events)

    class ForbiddenRuntimeTensor:
        def detach(self):
            pytest.fail("disabled runtime export detached a runtime tensor")

        def cpu(self):
            pytest.fail("disabled runtime export copied a runtime tensor to CPU")

        def tolist(self):
            pytest.fail("disabled runtime export converted a runtime tensor")

    forbidden_tensor = ForbiddenRuntimeTensor()
    for name in (
        "root_states",
        "dof_pos",
        "dof_vel",
        "rigid_body_states",
        "contact_forces",
        "contact_filt",
        "reset_buf",
        "feet_indices",
    ):
        setattr(env, name, forbidden_tensor)

    class TrackingNullContext:
        def __enter__(self):
            events.append(("nullcontext_enter",))
            return None

        def __exit__(self, exc_type, exc_value, traceback):
            events.append(("nullcontext_exit", exc_type))

    def tracking_nullcontext():
        events.append(("nullcontext",))
        return TrackingNullContext()

    def reject_exporter_construction(*args, **kwargs):
        pytest.fail("disabled runtime export constructed RuntimeStateExporter")

    monkeypatch.setattr(play_module, "nullcontext", tracking_nullcontext, raising=False)
    monkeypatch.setattr(play_module, "RuntimeStateExporter", reject_exporter_construction)
    monkeypatch.chdir(tmp_path)

    play_module.play(_play_args(runtime_export_dir=None))

    assert ("nullcontext",) in events
    assert ("nullcontext_enter",) in events
    assert ("nullcontext_exit", None) in events
    assert list(tmp_path.iterdir()) == []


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
    env.envs.append("env-two")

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


def _invoke_runtime_reader(reader_name, env):
    if reader_name == "properties":
        return read_rigid_body_properties(env)
    if reader_name == "reset":
        return read_reset_state(env)
    return read_contact_state(env, step=0, phase="post_reset")


class ChangingAttributeEnv:
    def __init__(self, env, field_name, replacement):
        self._env = env
        self._field_name = field_name
        self._replacement = replacement
        self.read_count = 0

    def __getattr__(self, name):
        if name == self._field_name:
            self.read_count += 1
            if self.read_count > 1:
                return self._replacement
        return getattr(self._env, name)


@pytest.mark.parametrize("reader_name", ["properties", "reset", "contact"])
@pytest.mark.parametrize("num_envs", [0, True, 1.5])
def test_runtime_readers_reject_invalid_num_envs_before_indexing(reader_name, num_envs):
    env = FakeEnv()
    env.num_envs = num_envs
    env.envs = []
    env.actor_handles = []

    with pytest.raises(ValueError, match="num_envs"):
        _invoke_runtime_reader(reader_name, env)

    assert env.gym.calls == []


@pytest.mark.parametrize("reader_name", ["properties", "reset", "contact"])
@pytest.mark.parametrize("field_name", ["envs", "actor_handles"])
def test_runtime_readers_reject_short_environment_handles(reader_name, field_name):
    env = FakeEnv()
    setattr(env, field_name, ["only-one"])

    with pytest.raises(ValueError, match=field_name):
        _invoke_runtime_reader(reader_name, env)

    assert env.gym.calls == []


@pytest.mark.parametrize("reader_name", ["properties", "reset", "contact"])
@pytest.mark.parametrize(
    ("field_name", "names"),
    [
        ("body_names", ["base", "base"]),
        ("body_names", ["base", 7]),
        ("dof_names", ["hip", "hip"]),
        ("dof_names", ["hip", None]),
    ],
)
def test_runtime_readers_reject_non_unique_or_non_string_names(
    reader_name, field_name, names
):
    env = FakeEnv()
    setattr(env, field_name, names)

    with pytest.raises(ValueError, match=field_name):
        _invoke_runtime_reader(reader_name, env)

    assert env.gym.calls == []


@pytest.mark.parametrize(
    ("field_name", "replacement", "reader_name"),
    [
        ("envs", [], "properties"),
        ("actor_handles", [], "properties"),
        ("body_names", ["base", "base"], "properties"),
        ("dof_names", ["hip", "hip"], "reset"),
    ],
)
def test_runtime_readers_consume_the_same_frozen_layout_they_validate(
    field_name, replacement, reader_name
):
    original_env = FakeEnv()
    env = ChangingAttributeEnv(original_env, field_name, replacement)

    result = _invoke_runtime_reader(reader_name, env)

    assert env.read_count == 1
    if reader_name == "properties":
        assert [body["name"] for body in result[0]] == ["base", "foot"]
        assert original_env.gym.calls == [("env-zero", "actor-zero")]
    else:
        assert [dof["name"] for dof in result["dofs"]] == ["hip", "knee"]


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


def test_exporter_writes_snapshot_first_contact_and_policy_steps(tmp_path):
    env = FakeEnv()

    with RuntimeStateExporter(env, tmp_path, task="elf3") as exporter:
        snapshot = exporter.capture_reset_snapshot()
        env.contact_forces[ENV_ID, 0] = torch.tensor([3.0, 4.0, 0.0])
        policy_step = exporter.record_contact_step(1)

        trace_lines = (tmp_path / "contact_trace.jsonl").read_text().splitlines()
        assert len(trace_lines) == 2
        assert [json.loads(line)["step"] for line in trace_lines] == [0, 1]

    written_snapshot = json.loads((tmp_path / "runtime_snapshot.json").read_text())
    trace = [json.loads(line) for line in (tmp_path / "contact_trace.jsonl").read_text().splitlines()]

    assert written_snapshot == snapshot
    assert snapshot["schema_version"] == 1
    assert snapshot["task"] == "elf3"
    assert snapshot["env_id"] == 0
    assert snapshot["control_dt_s"] == 0.02
    assert snapshot["contact_threshold_n"] == 1.0
    assert snapshot["total_mass_kg"] == 5.5
    assert trace[0] == snapshot["first_contact"]
    assert [record["step"] for record in trace] == [0, 1]
    assert trace[1] == policy_step
    assert trace[1]["bodies"][0]["net_force_world_n"] == [3.0, 4.0, 0.0]
    assert trace[1]["bodies"][0]["magnitude_n"] == 5.0


@pytest.mark.parametrize("filename", ["runtime_snapshot.json", "contact_trace.jsonl"])
def test_exporter_refuses_existing_output_files_without_modifying_them(tmp_path, filename):
    existing = tmp_path / filename
    existing.write_text("keep this exact content\n")

    with pytest.raises(FileExistsError, match=filename):
        with RuntimeStateExporter(FakeEnv(), tmp_path):
            pass

    assert existing.read_text() == "keep this exact content\n"


@pytest.mark.parametrize("filename", ["runtime_snapshot.json", "contact_trace.jsonl"])
def test_exporter_refuses_dangling_output_symlinks(tmp_path, filename):
    output_path = tmp_path / filename
    os.symlink(tmp_path / "missing-target", output_path)
    other_filename = (
        "contact_trace.jsonl" if filename == "runtime_snapshot.json" else "runtime_snapshot.json"
    )

    with pytest.raises(FileExistsError, match=filename):
        with RuntimeStateExporter(FakeEnv(), tmp_path):
            pass

    assert os.path.lexists(output_path)
    assert not (tmp_path / other_filename).exists()


def test_exporter_rejects_skipped_steps_and_closes_trace_when_context_exits_with_error(tmp_path):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with pytest.raises(RuntimeError, match="boom"):
        with exporter:
            exporter.capture_reset_snapshot()
            with pytest.raises(ValueError, match="expected step 1"):
                exporter.record_contact_step(2)
            raise RuntimeError("boom")

    assert exporter._trace_file.closed


def test_exporter_cleans_up_when_atomic_snapshot_publish_fails(tmp_path, monkeypatch):
    def fail_link(source_fd, directory_fd, target_name):
        raise OSError("link failure")

    monkeypatch.setattr(runtime_state_exporter, "_link_fd_exclusive", fail_link)
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with exporter:
        with pytest.raises(OSError, match="link failure"):
            exporter.capture_reset_snapshot()

    assert not (tmp_path / "runtime_snapshot.json").exists()
    assert not (tmp_path / "contact_trace.jsonl").exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("task", "dt", "threshold", "field_name"),
    [
        ("other", 0.02, 1.0, "task"),
        ("elf3", 0.0, 1.0, "dt"),
        ("elf3", math.inf, 1.0, "dt"),
        ("elf3", 0.02, 0.0, "contact_threshold_n"),
        ("elf3", 0.02, math.nan, "contact_threshold_n"),
    ],
)
def test_exporter_validates_constructor_inputs(tmp_path, task, dt, threshold, field_name):
    env = FakeEnv()
    env.dt = dt

    with pytest.raises(ValueError, match=field_name):
        RuntimeStateExporter(env, tmp_path, task=task, contact_threshold_n=threshold)


def test_exporter_rejects_lifecycle_misuse(tmp_path):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with pytest.raises(RuntimeError, match="context"):
        exporter.capture_reset_snapshot()

    with exporter:
        with pytest.raises(RuntimeError, match="capture"):
            exporter.record_contact_step(1)
        exporter.capture_reset_snapshot()
        with pytest.raises(RuntimeError, match="once"):
            exporter.capture_reset_snapshot()


def test_capture_cleanup_preserves_concurrently_replaced_output_files(tmp_path, monkeypatch):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with exporter:
        def replace_outputs_then_fail(record):
            exporter.trace_path.write_text("trace replacement\n")
            exporter.snapshot_path.write_text("snapshot replacement\n")
            raise OSError("write failure")

        monkeypatch.setattr(exporter, "_write_trace_record", replace_outputs_then_fail)
        with pytest.raises(OSError, match="write failure"):
            exporter.capture_reset_snapshot()

    assert exporter.trace_path.read_text() == "trace replacement\n"
    assert exporter.snapshot_path.read_text() == "snapshot replacement\n"


def test_capture_cleanup_keeps_original_error_when_close_and_unlock_fail(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    release_attempts = []
    original_release = exporter._release_directory_lock

    def fail_release():
        release_attempts.append(True)
        if len(release_attempts) == 1:
            raise OSError("unlock failure")
        return original_release()

    with exporter:
        exporter._trace_file = FaultyTraceFile(exporter._trace_file, "write")

        def write_then_close_failure(value):
            exporter._trace_file.failure = "close"
            raise OSError("write failure")

        monkeypatch.setattr(exporter._trace_file, "write", write_then_close_failure)
        monkeypatch.setattr(exporter, "_release_directory_lock", fail_release)
        with pytest.raises(OSError, match="write failure"):
            exporter.capture_reset_snapshot()

    assert release_attempts
    assert not exporter.snapshot_path.exists()


def test_capture_cleanup_retries_directory_fd_close_after_transient_failure(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    original_close = runtime_state_exporter.os.close
    failed_once = []
    directory_fd = None

    def fail_directory_close_once(descriptor):
        if descriptor == directory_fd and not failed_once:
            failed_once.append(True)
            raise OSError("directory close failure")
        return original_close(descriptor)

    try:
        with exporter:
            directory_fd = exporter._lock_fd
            monkeypatch.setattr(
                runtime_state_exporter.os, "close", fail_directory_close_once
            )
            monkeypatch.setattr(
                exporter,
                "_write_trace_record",
                lambda record: (_ for _ in ()).throw(OSError("write failure")),
            )
            with pytest.raises(OSError, match="write failure"):
                exporter.capture_reset_snapshot()

        assert failed_once == [True]
        assert exporter._lock_fd is None
        with pytest.raises(OSError):
            os.fstat(directory_fd)
    finally:
        try:
            original_close(directory_fd)
        except (OSError, TypeError):
            pass


def test_context_exit_preserves_body_exception_when_close_fails(tmp_path):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with pytest.raises(RuntimeError, match="boom"):
        with exporter:
            exporter.capture_reset_snapshot()
            exporter._trace_file = FaultyTraceFile(exporter._trace_file, "close")
            raise RuntimeError("boom")


def test_context_exit_preserves_keyboard_interrupt_when_close_fails(tmp_path):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with pytest.raises(KeyboardInterrupt, match="stop"):
        with exporter:
            exporter._trace_file = FaultyTraceFile(exporter._trace_file, "close")
            raise KeyboardInterrupt("stop")


@pytest.mark.parametrize(
    ("failure", "error_message"),
    [("partial_write", "partial write failure"), ("flush", "flush failure")],
)
def test_policy_write_failure_rolls_back_and_poison_exporter(tmp_path, failure, error_message):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with exporter:
        exporter.capture_reset_snapshot()
        exporter._trace_file = FaultyTraceFile(exporter._trace_file, failure)
        with pytest.raises(OSError, match=error_message):
            exporter.record_contact_step(1)
        with pytest.raises(RuntimeError, match="failed"):
            exporter.record_contact_step(1)

    trace = [json.loads(line) for line in exporter.trace_path.read_text().splitlines()]
    assert [record["step"] for record in trace] == [0]


def test_exporters_compete_for_an_output_directory_lock(tmp_path):
    first = RuntimeStateExporter(FakeEnv(), tmp_path)
    second = RuntimeStateExporter(FakeEnv(), tmp_path)

    with first:
        with pytest.raises(RuntimeError, match="locked"):
            second.__enter__()
        assert second._lock_fd is None


def test_enter_failure_releases_directory_lock(tmp_path):
    (tmp_path / "runtime_snapshot.json").write_text("existing\n")
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with pytest.raises(FileExistsError, match="runtime_snapshot.json"):
        exporter.__enter__()

    descriptor = os.open(str(tmp_path), os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def test_capture_cleanup_closes_staging_before_releasing_directory_lock(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    observed_lock_state = []

    with exporter:
        exporter._trace_file = FaultyTraceFile(exporter._trace_file, "write")
        original_close = exporter._trace_file.close

        def observe_close():
            observed_lock_state.append(exporter._lock_fd is not None)
            return original_close()

        monkeypatch.setattr(exporter._trace_file, "close", observe_close)
        monkeypatch.setattr(
            exporter,
            "_write_trace_record",
            lambda record: (_ for _ in ()).throw(OSError("write failure")),
        )
        with pytest.raises(OSError, match="write failure"):
            exporter.capture_reset_snapshot()

    assert observed_lock_state == [True]
    assert exporter._lock_fd is None


def test_repeated_enter_preserves_active_lock_and_poisoned_exporter_does_no_io(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with exporter:
        active_lock_fd = exporter._lock_fd
        with monkeypatch.context() as no_io:
            no_io.setattr(
                runtime_state_exporter.Path,
                "mkdir",
                lambda *args, **kwargs: pytest.fail("repeated enter called mkdir"),
            )
            no_io.setattr(
                runtime_state_exporter.Path,
                "open",
                lambda *args, **kwargs: pytest.fail("repeated enter opened a file"),
            )
            no_io.setattr(
                exporter,
                "_acquire_directory_lock",
                lambda: pytest.fail("repeated enter acquired a lock"),
            )
            with pytest.raises(RuntimeError, match="already active"):
                exporter.__enter__()
        assert exporter._lock_fd == active_lock_fd

        third = RuntimeStateExporter(FakeEnv(), tmp_path)
        with pytest.raises(RuntimeError, match="locked"):
            third.__enter__()

    poisoned = RuntimeStateExporter(FakeEnv(), tmp_path / "poisoned")
    with poisoned:
        monkeypatch.setattr(
            poisoned,
            "_write_trace_record",
            lambda record: (_ for _ in ()).throw(OSError("write failure")),
        )
        with pytest.raises(OSError, match="write failure"):
            poisoned.capture_reset_snapshot()
    with monkeypatch.context() as no_io:
        no_io.setattr(
            runtime_state_exporter.Path,
            "mkdir",
            lambda *args, **kwargs: pytest.fail("poisoned enter called mkdir"),
        )
        no_io.setattr(
            runtime_state_exporter.Path,
            "open",
            lambda *args, **kwargs: pytest.fail("poisoned enter opened a file"),
        )
        no_io.setattr(
            poisoned,
            "_acquire_directory_lock",
            lambda: pytest.fail("poisoned enter acquired a lock"),
        )
        with pytest.raises(RuntimeError, match="failed"):
            poisoned.__enter__()

    policy_failed = RuntimeStateExporter(FakeEnv(), tmp_path / "policy-failed")
    with policy_failed:
        policy_failed.capture_reset_snapshot()
        policy_failed._trace_file = FaultyTraceFile(policy_failed._trace_file, "write")
        with pytest.raises(OSError, match="write failure"):
            policy_failed.record_contact_step(1)
    with pytest.raises(RuntimeError, match="failed"):
        policy_failed.__enter__()


def test_enter_stages_trace_without_publishing_target(tmp_path):
    with RuntimeStateExporter(FakeEnv(), tmp_path):
        assert not (tmp_path / "runtime_snapshot.json").exists()
        assert not (tmp_path / "contact_trace.jsonl").exists()


def test_directory_fd_keeps_exports_together_across_rename_and_recreate(tmp_path):
    output_dir = tmp_path / "runtime-state"
    moved_dir = tmp_path / "runtime-state-moved"
    first = RuntimeStateExporter(FakeEnv(), output_dir)

    with first:
        os.rename(output_dir, moved_dir)
        output_dir.mkdir()
        with RuntimeStateExporter(FakeEnv(), output_dir) as second:
            first.capture_reset_snapshot()
            second.capture_reset_snapshot()
            first.record_contact_step(1)
            second.record_contact_step(1)

    for directory in (moved_dir, output_dir):
        snapshot = json.loads((directory / "runtime_snapshot.json").read_text())
        trace = [
            json.loads(line)
            for line in (directory / "contact_trace.jsonl").read_text().splitlines()
        ]
        assert snapshot["first_contact"] == trace[0]
        assert [record["step"] for record in trace] == [0, 1]


def test_capture_failure_before_publication_never_unlinks_formal_targets(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    original_unlink = runtime_state_exporter.os.unlink
    formal_unlinks = []

    def replace_before_formal_unlink(path, *args, **kwargs):
        if Path(path).name in {"runtime_snapshot.json", "contact_trace.jsonl"}:
            formal_unlinks.append(Path(path).name)
            original_unlink(path, *args, **kwargs)
            Path(path).write_text("foreign replacement\n")
            original_unlink(path, *args, **kwargs)
            return
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(runtime_state_exporter.os, "unlink", replace_before_formal_unlink)
    with exporter:
        monkeypatch.setattr(
            exporter,
            "_write_trace_record",
            lambda record: (_ for _ in ()).throw(OSError("write failure")),
        )
        with pytest.raises(OSError, match="write failure"):
            exporter.capture_reset_snapshot()

    assert formal_unlinks == []
    assert not (tmp_path / "runtime_snapshot.json").exists()
    assert not (tmp_path / "contact_trace.jsonl").exists()


def test_enter_staging_failure_preserves_concurrent_trace_target(tmp_path, monkeypatch):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    original_open = runtime_state_exporter.os.open

    def fail_after_unnamed_open(path, flags, mode=0o777, *, dir_fd=None):
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            foreign_fd = original_open(
                "contact_trace.jsonl",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=dir_fd,
            )
            os.write(foreign_fd, b'{"foreign":true}\n')
            os.close(foreign_fd)
            os.close(descriptor)
            raise OSError("staging failure")
        return descriptor

    monkeypatch.setattr(runtime_state_exporter.os, "open", fail_after_unnamed_open)
    with pytest.raises(OSError, match="staging failure"):
        exporter.__enter__()

    assert json.loads((tmp_path / "contact_trace.jsonl").read_text()) == {
        "foreign": True
    }
    assert exporter._lock_fd is None


def test_unsupported_o_tmpfile_fails_with_output_context_and_no_fallback(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    original_open = runtime_state_exporter.os.open

    def reject_o_tmpfile(path, flags, mode=0o777, *, dir_fd=None):
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(errno.EOPNOTSUPP, "operation not supported")
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(runtime_state_exporter.os, "open", reject_o_tmpfile)
    with pytest.raises(OSError, match=str(tmp_path)):
        exporter.__enter__()

    assert list(tmp_path.iterdir()) == []


def test_first_publication_failure_leaves_no_formal_outputs(tmp_path, monkeypatch):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    def fail_first_link(source_fd, directory_fd, target_name):
        raise OSError("snapshot link failure")

    monkeypatch.setattr(runtime_state_exporter, "_link_fd_exclusive", fail_first_link)
    with exporter:
        with pytest.raises(OSError, match="snapshot link failure"):
            exporter.capture_reset_snapshot()

    assert not (tmp_path / "runtime_snapshot.json").exists()
    assert not (tmp_path / "contact_trace.jsonl").exists()


def test_second_publication_failure_preserves_snapshot_and_foreign_trace(
    tmp_path, monkeypatch
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)
    original_link = runtime_state_exporter._link_fd_exclusive

    def fail_trace_link(source_fd, directory_fd, target_name):
        if target_name == "runtime_snapshot.json":
            return original_link(source_fd, directory_fd, target_name)
        foreign_fd = os.open(
            target_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
            dir_fd=directory_fd,
        )
        os.write(foreign_fd, b'{"foreign":true}\n')
        os.close(foreign_fd)
        return original_link(source_fd, directory_fd, target_name)

    monkeypatch.setattr(runtime_state_exporter, "_link_fd_exclusive", fail_trace_link)
    with exporter:
        with pytest.raises(FileExistsError) as error:
            exporter.capture_reset_snapshot()

    assert error.value.errno == errno.EEXIST
    snapshot = json.loads((tmp_path / "runtime_snapshot.json").read_text())
    foreign_trace = json.loads((tmp_path / "contact_trace.jsonl").read_text())
    assert snapshot["first_contact"]["step"] == 0
    assert foreign_trace == {"foreign": True}


def test_capture_keyboard_interrupt_poison_closes_staging_without_formal_outputs(
    tmp_path,
):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with pytest.raises(KeyboardInterrupt, match="interrupted write"):
        with exporter:
            exporter._trace_file = FaultyTraceFile(
                exporter._trace_file, "keyboard_interrupt"
            )
            exporter.capture_reset_snapshot()

    assert exporter._failed is True
    assert exporter._lock_fd is None
    assert not (tmp_path / "runtime_snapshot.json").exists()
    assert not (tmp_path / "contact_trace.jsonl").exists()


def test_policy_keyboard_interrupt_rolls_back_and_poison_exporter(tmp_path):
    exporter = RuntimeStateExporter(FakeEnv(), tmp_path)

    with exporter:
        exporter.capture_reset_snapshot()
        exporter._trace_file = FaultyTraceFile(
            exporter._trace_file, "keyboard_interrupt"
        )
        with pytest.raises(KeyboardInterrupt, match="interrupted write"):
            exporter.record_contact_step(1)
        with pytest.raises(RuntimeError, match="failed"):
            exporter.record_contact_step(1)

    trace = [json.loads(line) for line in exporter.trace_path.read_text().splitlines()]
    assert [record["step"] for record in trace] == [0]
