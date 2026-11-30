from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from ..scene_cfg import STAND_POS_XY, TABLE_CENTER_XY, TABLE_SIZE

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_NUM_CANDIDATES = 16


def reset_root_around_goal(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    radius_range: tuple[float, float],
    keep_out_margin: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_x: float | None = None,
    behind_prob: float = 0.0,
):
    """Place the robot at a random distance/direction from the stand point, with a random heading.

    Points inside the table footprint grown by ``keep_out_margin`` are rejected and re-drawn.
    If ``max_x`` is given, points with x > max_x (env frame, e.g. behind a wall) are rejected too.
    With probability ``behind_prob`` an env only accepts points level with or behind the table's near edge
    (x >= near edge: beside or behind the table), so that more episodes start on the "wrong" side.
    ``radius_range`` is changed during training by the start-radius curriculum.
    """
    robot = env.scene[asset_cfg.name]
    n = len(env_ids)
    device = env.device

    # draw candidates around the stand point (env frame)
    r = torch.empty(n, _NUM_CANDIDATES, device=device).uniform_(*radius_range)
    a = torch.empty(n, _NUM_CANDIDATES, device=device).uniform_(-math.pi, math.pi)
    x = STAND_POS_XY[0] + r * torch.cos(a)
    y = STAND_POS_XY[1] + r * torch.sin(a)
    half_x = TABLE_SIZE[0] / 2 + keep_out_margin
    half_y = TABLE_SIZE[1] / 2 + keep_out_margin
    valid = ((x - TABLE_CENTER_XY[0]).abs() > half_x) | ((y - TABLE_CENTER_XY[1]).abs() > half_y)
    if max_x is not None:
        valid &= x < max_x
    if behind_prob > 0.0:
        behind = torch.rand(n, 1, device=device) < behind_prob
        valid &= ~behind | (x >= TABLE_CENTER_XY[0] - TABLE_SIZE[0] / 2)

    # first valid candidate; fallback (all invalid, very rare): straight behind the stand point
    first = torch.argmax(valid.int(), dim=1)
    rows = torch.arange(n, device=device)
    px, py = x[rows, first], y[rows, first]
    none_valid = ~valid.any(dim=1)
    px = torch.where(none_valid, STAND_POS_XY[0] - r[:, 0], px)
    py = torch.where(none_valid, torch.full_like(py, STAND_POS_XY[1]), py)

    yaw = torch.empty(n, device=device).uniform_(-math.pi, math.pi)
    zeros = torch.zeros_like(yaw)

    root_pose = robot.data.default_root_pose.torch[env_ids].clone()
    root_pose[:, 0] = px
    root_pose[:, 1] = py
    root_pose[:, :3] += env.scene.env_origins[env_ids]
    root_pose[:, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)  # (x, y, z, w)
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(n, 6, device=device), env_ids=env_ids
    )


def hold_default_joint_targets(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """Set the PD targets of all joints to their default angles.

    Joints not driven by an action term keep whatever target is in the buffer (zero at start), so arms/torso
    would be pulled to 0 rad instead of the default pose. The action term overwrites the leg targets every step.
    """
    robot = env.scene[asset_cfg.name]
    # all joints, as in the official reset_joints_to_default event; leg targets are overwritten by the action
    target = robot.data.default_joint_pos.torch[env_ids].clone()
    robot.set_joint_position_target_index(target=target, env_ids=env_ids)
