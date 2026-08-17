"""Read and export ELF3 runtime state without importing Isaac Gym types."""

import ctypes
import fcntl
import json
import math
import numbers
import os
from pathlib import Path


ENV_ID = 0
SCHEMA_VERSION = 1
SNAPSHOT_NAME = "runtime_snapshot.json"
TRACE_NAME = "contact_trace.jsonl"
AT_EMPTY_PATH = 0x1000

_LIBC = ctypes.CDLL(None, use_errno=True)
_LINKAT = _LIBC.linkat
_LINKAT.argtypes = [
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_int,
]
_LINKAT.restype = ctypes.c_int


def _finite_float(value, field_name):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("%s must contain numeric values" % field_name) from error
    if not math.isfinite(result):
        raise ValueError("%s must contain finite values" % field_name)
    return result


def _vector(value, field_name, length):
    values = [_finite_float(component, field_name) for component in value]
    if len(values) != length:
        raise ValueError("%s must have length %d" % (field_name, length))
    return values


def _vec3(value, field_name):
    return [
        _finite_float(value.x, field_name),
        _finite_float(value.y, field_name),
        _finite_float(value.z, field_name),
    ]


def _shape(tensor, field_name, expected):
    shape = tuple(tensor.shape)
    if shape != expected:
        raise ValueError("%s must have shape %s, got %s" % (field_name, expected, shape))


def _nonnegative_int(value, field_name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("%s must be a non-negative integer" % field_name)
    return value


def _strict_bool(value, field_name):
    if isinstance(value, bool):
        return value
    numeric_value = _finite_float(value, field_name)
    if numeric_value not in (0.0, 1.0):
        raise ValueError("%s must contain boolean or 0/1 values" % field_name)
    return bool(numeric_value)


def _state_fields(values, field_name):
    values = _vector(values, field_name, 13)
    return {
        "position_world_m": values[0:3],
        "orientation_world_xyzw": values[3:7],
        "linear_velocity_world_m_s": values[7:10],
        "angular_velocity_world_rad_s": values[10:13],
    }


def _runtime_layout(env):
    num_envs = env.num_envs
    if (
        isinstance(num_envs, bool)
        or not isinstance(num_envs, numbers.Integral)
        or num_envs <= 0
    ):
        raise ValueError("num_envs must be a positive integer")
    num_envs = int(num_envs)

    frozen_fields = {}
    for field_name in ("envs", "actor_handles", "body_names", "dof_names"):
        try:
            frozen_fields[field_name] = tuple(getattr(env, field_name))
        except TypeError as error:
            raise ValueError("%s must be a finite sequence" % field_name) from error

    envs = frozen_fields["envs"]
    actor_handles = frozen_fields["actor_handles"]
    body_names = frozen_fields["body_names"]
    dof_names = frozen_fields["dof_names"]

    for field_name, values in (("envs", envs), ("actor_handles", actor_handles)):
        if len(values) < num_envs:
            raise ValueError("%s must contain at least num_envs entries" % field_name)

    for field_name, names in (("body_names", body_names), ("dof_names", dof_names)):
        if any(not isinstance(name, str) for name in names):
            raise ValueError("%s must contain strings" % field_name)
        if len(set(names)) != len(names):
            raise ValueError("%s must contain unique names" % field_name)

    return num_envs, envs, actor_handles, body_names, dof_names


def read_rigid_body_properties(env):
    """Return env 0 rigid-body properties and the corresponding total mass."""
    _, envs, actor_handles, body_names, _ = _runtime_layout(env)
    properties = env.gym.get_actor_rigid_body_properties(
        envs[ENV_ID], actor_handles[ENV_ID]
    )
    if len(body_names) != len(properties):
        raise ValueError("body_names length must match rigid-body property count")

    bodies = []
    total_mass = 0.0
    for name, property_value in zip(body_names, properties):
        mass = _finite_float(property_value.mass, "mass_kg")
        # Mat33.x/y/z are columns in Isaac Gym/PhysX; emit conventional rows.
        inertia_columns = [
            _vec3(property_value.inertia.x, "inertia_link_kg_m2"),
            _vec3(property_value.inertia.y, "inertia_link_kg_m2"),
            _vec3(property_value.inertia.z, "inertia_link_kg_m2"),
        ]
        bodies.append(
            {
                "name": name,
                "mass_kg": mass,
                "com_link_m": _vec3(property_value.com, "com_link_m"),
                "inertia_link_kg_m2": [
                    [inertia_columns[column][row] for column in range(3)]
                    for row in range(3)
                ],
            }
        )
        total_mass += mass
    return bodies, _finite_float(total_mass, "total_mass_kg")


def read_reset_state(env):
    """Return env 0 root, DOF, and rigid-body state at reset time."""
    num_envs, _, _, body_names, dof_names = _runtime_layout(env)
    num_dofs = len(dof_names)
    num_bodies = len(body_names)
    _shape(env.root_states, "root_states", (num_envs, 13))
    _shape(env.dof_pos, "dof_pos", (num_envs, num_dofs))
    _shape(env.dof_vel, "dof_vel", (num_envs, num_dofs))
    _shape(env.rigid_body_states, "rigid_body_states", (num_envs, num_bodies, 13))

    root_state = env.root_states[ENV_ID].detach().cpu().tolist()
    dof_pos = env.dof_pos[ENV_ID].detach().cpu().tolist()
    dof_vel = env.dof_vel[ENV_ID].detach().cpu().tolist()
    rigid_body_states = env.rigid_body_states[ENV_ID].detach().cpu().tolist()

    dofs = [
        {
            "name": name,
            "position_rad": _finite_float(dof_pos[index], "dof_pos"),
            "velocity_rad_s": _finite_float(dof_vel[index], "dof_vel"),
        }
        for index, name in enumerate(dof_names)
    ]
    rigid_bodies = []
    for index, name in enumerate(body_names):
        body = _state_fields(rigid_body_states[index], "rigid_body_states")
        body["name"] = name
        rigid_bodies.append(body)

    return {
        "base": _state_fields(root_state, "root_states"),
        "dofs": dofs,
        "rigid_bodies": rigid_bodies,
    }


def read_contact_state(env, *, step, phase, contact_threshold_n=1.0):
    """Return one env 0 contact record for a post-reset or policy step."""
    step = _nonnegative_int(step, "step")
    if phase not in ("post_reset", "policy_step"):
        raise ValueError("phase must be post_reset or policy_step")
    threshold = _finite_float(contact_threshold_n, "contact_threshold_n")
    if threshold <= 0.0:
        raise ValueError("contact_threshold_n must be positive")
    dt = _finite_float(env.dt, "dt")
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    num_envs, _, _, body_names, _ = _runtime_layout(env)
    num_bodies = len(body_names)
    feet_indices_shape = tuple(env.feet_indices.shape)
    if len(feet_indices_shape) != 1:
        raise ValueError("feet_indices must be one-dimensional")
    num_feet = feet_indices_shape[0]
    _shape(env.contact_forces, "contact_forces", (num_envs, num_bodies, 3))
    _shape(env.contact_filt, "contact_filt", (num_envs, num_feet))
    _shape(env.reset_buf, "reset_buf", (num_envs,))

    force_tensor = env.contact_forces[ENV_ID].detach()
    magnitude_tensor = force_tensor.norm(dim=-1)
    contact_tensor = magnitude_tensor > threshold

    force_values = force_tensor.cpu().tolist()
    magnitude_values = magnitude_tensor.detach().cpu().tolist()
    contact_values = contact_tensor.detach().cpu().tolist()
    foot_filter_values = env.contact_filt[ENV_ID].detach().cpu().tolist()
    reset_value = env.reset_buf[ENV_ID].detach().cpu().tolist()
    foot_indices = env.feet_indices.detach().cpu().tolist()

    validated_indices = []
    for index in foot_indices:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("feet_indices must contain integer body indices")
        index_value = index
        if index_value < 0 or index_value >= num_bodies:
            raise ValueError("feet_indices must refer to body indices")
        if index_value in validated_indices:
            raise ValueError("feet_indices must be unique")
        validated_indices.append(index_value)
    validated_foot_filter_values = [
        _strict_bool(value, "contact_filt") for value in foot_filter_values
    ]

    bodies = []
    for index, name in enumerate(body_names):
        bodies.append(
            {
                "name": name,
                "net_force_world_n": _vector(force_values[index], "contact_forces", 3),
                "magnitude_n": _finite_float(magnitude_values[index], "contact_forces"),
                "in_contact": bool(contact_values[index]),
            }
        )

    reset_occurred = _strict_bool(reset_value, "reset_buf")
    time_s = _finite_float(step * dt, "time_s")
    feet_contact_filt = {
        body_names[body_index]: validated_foot_filter_values[index]
        for index, body_index in enumerate(validated_indices)
    }
    return {
        "step": step,
        "time_s": time_s,
        "phase": phase,
        "reset_occurred": reset_occurred,
        "bodies": bodies,
        "feet_contact_filt": feet_contact_filt,
    }


def _target_exists(directory_fd, target_name):
    try:
        os.stat(target_name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _open_unnamed_file(directory_fd, output_context):
    flags = getattr(os, "O_TMPFILE", None)
    if flags is None:
        raise OSError(
            "O_TMPFILE is unavailable for runtime export directory %s"
            % output_context
        )
    try:
        return os.open(
            ".",
            flags | os.O_RDWR,
            0o600,
            dir_fd=directory_fd,
        )
    except OSError as error:
        raise OSError(
            error.errno,
            "cannot create unnamed runtime export staging file in %s: %s"
            % (output_context, error),
        ) from error


def _link_fd_exclusive(source_fd, directory_fd, target_name):
    result = _LINKAT(
        source_fd,
        ctypes.c_char_p(b""),
        directory_fd,
        ctypes.c_char_p(os.fsencode(target_name)),
        AT_EMPTY_PATH,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), target_name)


def _release_locked_directory(descriptor):
    unlock_error = None
    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    except BaseException as error:
        unlock_error = error
    try:
        os.close(descriptor)
    except BaseException:
        if unlock_error is None:
            raise
    if unlock_error is not None:
        raise unlock_error


class RuntimeStateExporter:
    """Export one ELF3 reset snapshot and its sequential contact trace."""

    def __init__(self, env, output_dir, *, task="elf3", contact_threshold_n=1.0):
        if task != "elf3":
            raise ValueError("task must be elf3")
        threshold = _finite_float(contact_threshold_n, "contact_threshold_n")
        if threshold <= 0.0:
            raise ValueError("contact_threshold_n must be positive")
        control_dt_s = _finite_float(env.dt, "dt")
        if control_dt_s <= 0.0:
            raise ValueError("dt must be positive")

        self.env = env
        self.task = task
        self.contact_threshold_n = threshold
        self.control_dt_s = control_dt_s
        self.output_dir = Path(output_dir)
        self.snapshot_path = self.output_dir / SNAPSHOT_NAME
        self.trace_path = self.output_dir / TRACE_NAME
        self._entered = False
        self._captured = False
        self._last_step = None
        self._trace_file = None
        self._failed = False
        self._lock_fd = None

    def __enter__(self):
        if self._failed:
            raise RuntimeError("exporter has failed")
        if self._entered or self._lock_fd is not None:
            raise RuntimeError("exporter is already active")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        directory_fd = None
        trace_fd = None
        local_trace_file = None
        try:
            directory_fd = self._acquire_directory_lock()
            for target_name in (SNAPSHOT_NAME, TRACE_NAME):
                if _target_exists(directory_fd, target_name):
                    raise FileExistsError(
                        "output file already exists: %s" % target_name
                    )
            trace_fd = _open_unnamed_file(directory_fd, self.output_dir)
            local_trace_file = os.fdopen(trace_fd, "w+", encoding="utf-8")
            trace_fd = None

            self._lock_fd = directory_fd
            directory_fd = None
            self._trace_file = local_trace_file
            local_trace_file = None
            self._entered = True
            return self
        except BaseException:
            if local_trace_file is not None:
                try:
                    local_trace_file.close()
                except BaseException:
                    pass
            if trace_fd is not None:
                try:
                    os.close(trace_fd)
                except BaseException:
                    pass
            if directory_fd is not None:
                try:
                    _release_locked_directory(directory_fd)
                except BaseException:
                    pass
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            try:
                self.close()
            except BaseException:
                pass
        else:
            self.close()
        return False

    def _require_entered(self):
        if self._failed:
            raise RuntimeError("exporter has failed")
        if not self._entered or self._trace_file is None or self._trace_file.closed:
            raise RuntimeError("exporter must be used inside its context")

    def _acquire_directory_lock(self):
        descriptor = os.open(
            str(self.output_dir), os.O_RDONLY | os.O_DIRECTORY
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            try:
                os.close(descriptor)
            except BaseException:
                pass
            raise RuntimeError("output directory is locked") from error
        except BaseException:
            try:
                os.close(descriptor)
            except BaseException:
                pass
            raise
        return descriptor

    def _release_directory_lock(self):
        descriptor = self._lock_fd
        if descriptor is None:
            return
        unlock_error = None
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        except BaseException as error:
            unlock_error = error
        try:
            os.close(descriptor)
        except BaseException:
            if unlock_error is not None:
                raise unlock_error
            raise
        self._lock_fd = None
        if unlock_error is not None:
            raise unlock_error

    def _close_trace(self):
        try:
            if self._trace_file is not None and not self._trace_file.closed:
                self._trace_file.close()
        finally:
            self._entered = False

    def _write_trace_record(self, record):
        self._trace_file.write(
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        self._trace_file.flush()

    def _cleanup_capture_failure(self):
        self._failed = True
        try:
            self._close_trace()
        except BaseException:
            pass
        try:
            self._release_directory_lock()
        except BaseException:
            pass

    def _open_snapshot_file(self):
        descriptor = _open_unnamed_file(self._lock_fd, self.output_dir)
        try:
            return os.fdopen(descriptor, "w+", encoding="utf-8")
        except BaseException:
            try:
                os.close(descriptor)
            except BaseException:
                pass
            raise

    @staticmethod
    def _write_snapshot_file(snapshot_file, snapshot):
        json.dump(snapshot, snapshot_file, sort_keys=True, indent=2, allow_nan=False)
        snapshot_file.write("\n")
        snapshot_file.flush()
        os.fsync(snapshot_file.fileno())

    def capture_reset_snapshot(self):
        self._require_entered()
        if self._captured:
            raise RuntimeError("reset snapshot can only be captured once")

        snapshot_file = None
        try:
            rigid_body_properties, total_mass_kg = read_rigid_body_properties(self.env)
            reset_state = read_reset_state(self.env)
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
                "rigid_body_properties": rigid_body_properties,
                "total_mass_kg": total_mass_kg,
                "reset_state": reset_state,
                "first_contact": first_contact,
            }
            snapshot_file = self._open_snapshot_file()
            self._write_snapshot_file(snapshot_file, snapshot)
            self._write_trace_record(first_contact)
            _link_fd_exclusive(
                snapshot_file.fileno(), self._lock_fd, SNAPSHOT_NAME
            )
            _link_fd_exclusive(
                self._trace_file.fileno(), self._lock_fd, TRACE_NAME
            )
            snapshot_file.close()
            snapshot_file = None
        except BaseException:
            if snapshot_file is not None:
                try:
                    snapshot_file.close()
                except BaseException:
                    pass
            self._cleanup_capture_failure()
            raise

        self._captured = True
        self._last_step = 0
        return snapshot

    def _rollback_trace(self, offset):
        self._trace_file.seek(offset)
        self._trace_file.truncate()
        self._trace_file.flush()

    def record_contact_step(self, step):
        self._require_entered()
        if not self._captured:
            raise RuntimeError("capture_reset_snapshot must be called before recording")
        expected_step = self._last_step + 1
        if step != expected_step:
            raise ValueError("expected step %d" % expected_step)
        record = read_contact_state(
            self.env,
            step=step,
            phase="policy_step",
            contact_threshold_n=self.contact_threshold_n,
        )
        offset = None
        try:
            offset = self._trace_file.tell()
            self._write_trace_record(record)
        except BaseException:
            if offset is not None:
                try:
                    self._rollback_trace(offset)
                except BaseException:
                    pass
            self._failed = True
            try:
                self.close()
            except BaseException:
                pass
            raise
        self._last_step = step
        return record

    def close(self):
        close_error = None
        try:
            self._close_trace()
        except BaseException as error:
            close_error = error
        try:
            self._release_directory_lock()
        except BaseException:
            if close_error is None:
                raise
        if close_error is not None:
            raise close_error
