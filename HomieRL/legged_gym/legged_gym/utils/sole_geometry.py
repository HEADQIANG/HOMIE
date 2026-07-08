import torch


def make_sole_offsets(length, width, center_offset, device=None, dtype=torch.float):
    center = torch.tensor(center_offset, device=device, dtype=dtype)
    half_length = 0.5 * length
    half_width = 0.5 * width
    corners = torch.tensor(
        [
            [half_length, half_width, 0.0],
            [half_length, -half_width, 0.0],
            [-half_length, half_width, 0.0],
            [-half_length, -half_width, 0.0],
        ],
        device=device,
        dtype=dtype,
    )
    return corners + center


def quat_rotate_xyzw(quat, vec):
    q_xyz = quat[..., :3]
    q_w = quat[..., 3:4]
    t = 2.0 * torch.cross(q_xyz, vec, dim=-1)
    return vec + q_w * t + torch.cross(q_xyz, t, dim=-1)


def sole_points_from_link_pose(link_pos, link_quat, sole_offsets):
    batch_size = link_pos.shape[0]
    expanded_quat = link_quat.unsqueeze(1).expand(-1, sole_offsets.shape[0], -1)
    expanded_offsets = sole_offsets.unsqueeze(0).expand(batch_size, -1, -1)
    rotated_offsets = quat_rotate_xyzw(expanded_quat, expanded_offsets)
    return link_pos.unsqueeze(1) + rotated_offsets
