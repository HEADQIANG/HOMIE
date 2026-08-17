"""Read ELF3 runtime state without importing Isaac Gym types."""

import math


ENV_ID = 0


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


def read_rigid_body_properties(env):
    """Return env 0 rigid-body properties and the corresponding total mass."""
    properties = env.gym.get_actor_rigid_body_properties(
        env.envs[ENV_ID], env.actor_handles[ENV_ID]
    )
    if len(env.body_names) != len(properties):
        raise ValueError("body_names length must match rigid-body property count")

    bodies = []
    total_mass = 0.0
    for name, property_value in zip(env.body_names, properties):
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
    num_envs = int(env.num_envs)
    num_dofs = len(env.dof_names)
    num_bodies = len(env.body_names)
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
        for index, name in enumerate(env.dof_names)
    ]
    rigid_bodies = []
    for index, name in enumerate(env.body_names):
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

    num_envs = int(env.num_envs)
    num_bodies = len(env.body_names)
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
    for index, name in enumerate(env.body_names):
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
        env.body_names[body_index]: validated_foot_filter_values[index]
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
