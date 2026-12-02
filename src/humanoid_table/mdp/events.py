from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from ..scene_cfg import PILLAR_HEIGHT, PILLAR_NAMES, STAND_POS_XY, TABLE_CENTER_XY, TABLE_SIZE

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
    return px, py  # env-frame start xy (used by reset_root_and_pillars; the event manager ignores it)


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


def place_pillars(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    robot_xy: torch.Tensor,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    table_clear: float,
    stand_clear: float,
    robot_clear: float,
    pillar_clear: float,
    on_path_prob: float = 0.0,
    on_path_frac: tuple[float, float] = (0.3, 0.7),
    on_path_lateral: float = 0.2,
):
    """Move the pillars (PILLAR_NAMES) to random env-frame spots, one after the other.

    A spot is valid if its center is > ``table_clear`` from the table rectangle, > ``stand_clear`` from the stand
    point, > ``robot_clear`` from ``robot_xy`` (env frame, (n, 2)) and > ``pillar_clear`` from the pillars already
    placed. If no candidate is valid (rare), the pillar is parked at the far edge of the area (x_range[0], +-y).

    With probability ``on_path_prob`` the first pillar is put on the straight line start -> stand point instead
    (fraction ``on_path_frac`` of the way, +-``on_path_lateral`` m sideways). That spot must pass the same checks;
    if it does not, the random candidates are used as usual.
    """
    n = len(env_ids)
    device = env.device
    placed = []
    for k, name in enumerate(PILLAR_NAMES):
        x = torch.empty(n, _NUM_PILLAR_CANDIDATES, device=device).uniform_(*x_range)
        y = torch.empty(n, _NUM_PILLAR_CANDIDATES, device=device).uniform_(*y_range)
        du = ((x - TABLE_CENTER_XY[0]).abs() - TABLE_SIZE[0] / 2).clamp(min=0.0)
        dv = ((y - TABLE_CENTER_XY[1]).abs() - TABLE_SIZE[1] / 2).clamp(min=0.0)
        valid = torch.sqrt(du * du + dv * dv) > table_clear
        valid &= torch.hypot(x - STAND_POS_XY[0], y - STAND_POS_XY[1]) > stand_clear
        valid &= torch.hypot(x - robot_xy[:, 0:1], y - robot_xy[:, 1:2]) > robot_clear
        if k == 0 and on_path_prob > 0.0:
            # candidate 0 -> a spot on the straight line start -> stand point (only for the chosen envs)
            sx, sy = robot_xy[:, 0], robot_xy[:, 1]
            ex, ey = STAND_POS_XY[0] - sx, STAND_POS_XY[1] - sy
            length = torch.hypot(ex, ey).clamp(min=1e-6)
            f = torch.empty(n, device=device).uniform_(*on_path_frac)
            lat = torch.empty(n, device=device).uniform_(-on_path_lateral, on_path_lateral)
            cx = sx + f * ex - lat * ey / length
            cy = sy + f * ey + lat * ex / length
            use = torch.rand(n, device=device) < on_path_prob
            x[:, 0] = torch.where(use, cx, x[:, 0])
            y[:, 0] = torch.where(use, cy, y[:, 0])
            du = ((x - TABLE_CENTER_XY[0]).abs() - TABLE_SIZE[0] / 2).clamp(min=0.0)
            dv = ((y - TABLE_CENTER_XY[1]).abs() - TABLE_SIZE[1] / 2).clamp(min=0.0)
            valid = torch.sqrt(du * du + dv * dv) > table_clear
            valid &= torch.hypot(x - STAND_POS_XY[0], y - STAND_POS_XY[1]) > stand_clear
            valid &= torch.hypot(x - robot_xy[:, 0:1], y - robot_xy[:, 1:2]) > robot_clear
        for q in placed:
            valid &= torch.hypot(x - q[:, 0:1], y - q[:, 1:2]) > pillar_clear
        first = torch.argmax(valid.int(), dim=1)
        rows = torch.arange(n, device=device)
        px, py = x[rows, first], y[rows, first]
        none_valid = ~valid.any(dim=1)
        px = torch.where(none_valid, torch.full_like(px, x_range[0]), px)
        py = torch.where(none_valid, torch.full_like(py, y_range[1] if k % 2 == 0 else y_range[0]), py)
        placed.append(torch.stack([px, py], dim=1))

        obj = env.scene[name]
        pose = torch.zeros(n, 7, device=device)
        pose[:, 0] = px
        pose[:, 1] = py
        pose[:, 2] = PILLAR_HEIGHT / 2
        pose[:, :3] += env.scene.env_origins[env_ids]
        pose[:, 6] = 1.0  # identity quaternion (x, y, z, w)
        obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device), env_ids=env_ids)


_NUM_PILLAR_CANDIDATES = 64


def reset_root_and_pillars(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    radius_range: tuple[float, float],
    keep_out_margin: float,
    pillar_params: dict,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_x: float | None = None,
    behind_prob: float = 0.0,
):
    """``reset_root_around_goal``, then ``place_pillars`` around the new start (same params as before, so the
    start-radius curriculum keeps working on ``radius_range``)."""
    px, py = reset_root_around_goal(env, env_ids, radius_range, keep_out_margin, asset_cfg, max_x, behind_prob)
    place_pillars(env, env_ids, torch.stack([px, py], dim=1), **pillar_params)
