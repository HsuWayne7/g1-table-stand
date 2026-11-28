"""Around-the-table path: "first walk up to the table, then move along its edge to the stand point".

Used only by rewards (training-time ground truth); the policy itself never sees any of this.

Geometry (env frame, top view). The "ring" is the set of points exactly ``RING_MARGIN`` from the table rectangle
(a rounded rectangle). The stand point (0.75, 0) lies on the ring, at the middle of the table's front side.

* Front region (robot x <= stand x): plain straight line to the stand point (same as the old rewards).
* Elsewhere: path length = |distance to the ring| + arc length along the ring to the stand point (shorter way round).
  The desired walking direction blends "toward the table" (far from the ring) with "along the ring toward the
  stand point" (on the ring). The desired heading is "face the table", so the cube stays in the camera view.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from ..scene_cfg import STAND_POS_XY, TABLE_CENTER_XY, TABLE_SIZE

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

HALF_X = TABLE_SIZE[0] / 2  # 0.4
HALF_Y = TABLE_SIZE[1] / 2  # 0.6
RING_MARGIN = TABLE_CENTER_XY[0] - HALF_X - STAND_POS_XY[0]  # 0.35: the stand point is on the ring
PULL_GAIN = 3.0  # how strongly the desired direction pulls back onto the ring


def table_path_geometry(rel_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Path quantities for robot positions relative to the table center (N, 2).

    Returns:
        path_dist (N,): remaining path length to the stand point.
        move_dir (N, 2): unit desired walking direction (world-aligned xy).
        face_yaw (N,): desired heading (rad).
        front (N,): bool, True in the front region (straight-line mode).
    """
    u, v = rel_xy[:, 0], rel_xy[:, 1]
    sgn_v = torch.where(v >= 0, 1.0, -1.0)
    av = v.abs()  # mirror to v >= 0 (the path is symmetric about the table's center line)

    # nearest point Q on the table rectangle (outside the table) and outward normal n
    qu = u.clamp(-HALF_X, HALF_X)
    qv = av.clamp(max=HALF_Y)
    du, dv = u - qu, av - qv
    r = torch.sqrt(du * du + dv * dv)
    # robot inside the table footprint (should not happen, contact ends the episode): push out to the nearest side
    inside = r < 1e-6
    gap_front, gap_back, gap_side = u + HALF_X, HALF_X - u, HALF_Y - av
    side_n = torch.stack(
        [
            torch.where(gap_front < gap_back, -1.0, 1.0) * (torch.minimum(gap_front, gap_back) < gap_side),
            (gap_side <= torch.minimum(gap_front, gap_back)).float(),
        ],
        dim=1,
    )
    n = torch.where(inside.unsqueeze(1), side_n, torch.stack([du, dv], dim=1) / r.clamp(min=1e-6).unsqueeze(1))
    nu, nv = n[:, 0], n[:, 1]

    # arc length s along the ring from the stand point (front center), mirrored side
    quarter = RING_MARGIN * math.pi / 2
    on_front = (u <= -HALF_X) & (av <= HALF_Y)
    front_corner = (u < -HALF_X) & (av > HALF_Y)
    on_side = (u.abs() <= HALF_X) & (av >= HALF_Y)
    back_corner = (u > HALF_X) & (av > HALF_Y)
    s = torch.where(on_front, qv, torch.zeros_like(u))
    s = torch.where(front_corner, HALF_Y + RING_MARGIN * torch.atan2(nv, -nu), s)
    s = torch.where(on_side, HALF_Y + quarter + (qu + HALF_X), s)
    s = torch.where(back_corner, HALF_Y + quarter + 2 * HALF_X + RING_MARGIN * torch.atan2(nu, nv), s)
    on_back = ~(on_front | front_corner | on_side | back_corner)  # u >= HALF_X, |v| <= HALF_Y (or inside)
    s = torch.where(on_back, HALF_Y + 2 * quarter + 2 * HALF_X + (HALF_Y - qv), s)

    ring_err = r - RING_MARGIN  # > 0 outside the ring, < 0 between the ring and the table
    ring_path = ring_err.abs() + s

    # desired direction on the ring: tangent toward decreasing s, plus a pull back onto the ring
    tu, tv = -nv, nu
    du_des = tu - PULL_GAIN * ring_err * nu
    dv_des = tv - PULL_GAIN * ring_err * nv
    ring_dir = torch.stack([du_des, dv_des * sgn_v], dim=1)  # un-mirror
    ring_dir = ring_dir / torch.linalg.norm(ring_dir, dim=1, keepdim=True).clamp(min=1e-6)
    ring_yaw = torch.atan2(-nv * sgn_v, -nu)  # face the table (inward normal)

    # front region: straight line to the stand point
    stand_u = STAND_POS_XY[0] - TABLE_CENTER_XY[0]
    stand_v = STAND_POS_XY[1] - TABLE_CENTER_XY[1]
    to_goal = torch.stack([stand_u - u, stand_v - v], dim=1)
    straight = torch.linalg.norm(to_goal, dim=1)
    straight_dir = to_goal / straight.clamp(min=1e-6).unsqueeze(1)
    straight_yaw = torch.atan2(to_goal[:, 1], to_goal[:, 0])

    # along the table's front side the ring is a straight segment ending at the stand point: walk straight to it
    ring_dir = torch.where(on_front.unsqueeze(1), straight_dir, ring_dir)

    front = u <= stand_u
    path_dist = torch.where(front, straight, ring_path)
    move_dir = torch.where(front.unsqueeze(1), straight_dir, ring_dir)
    face_yaw = torch.where(front, straight_yaw, ring_yaw)
    return path_dist, move_dir, face_yaw, front


def table_path(env: ManagerBasedRLEnv, command_name: str):
    """``table_path_geometry`` for the robots of ``env`` (positions taken relative to each env's table)."""
    robot = env.command_manager.get_term(command_name).robot
    origin = env.scene.env_origins[:, :2]
    center = torch.tensor(TABLE_CENTER_XY, device=env.device)
    rel = robot.data.root_pos_w.torch[:, :2] - origin - center
    return table_path_geometry(rel)
