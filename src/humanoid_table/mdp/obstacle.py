"""ball29g: solid clutter, the upper policy sees the LiDAR (ball + obstacles) and learns to walk around things.

One LiDAR scan per 10 Hz step (``WalkerLidarNavAction.scan``), shared by the search rule and the observations:
  * ball: small floating object + densest cluster (as ball29f) -> found, bearing, horizontal distance
  * obstacles: every other hit 0.1 .. 1.8 m above the floor, points near the detected ball left out; the
    nearest horizontal distance in ``sectors`` equal directions around the robot (LiDAR yaw frame, sector 0 =
    behind, counter-clockwise), capped at ``max_range``
In the real robot the LiDAR also sees the robot's own arms: crop those points (a box around the body) first.

Rewards: ``clutter_proximity`` (root too close to an object footprint or wall, from the stored footprints) and
``clutter_contact``: clutter prims pushed by the robot, from a contact sensor on the clutter (the plain
contact sensor on the robot also sees its self-collisions).
"""

from __future__ import annotations

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from .clutter import clutter_clearance
from .walker_action import WalkerCommandAction
from .lidar_search import WalkerLidarSearchAction, WalkerLidarSearchActionCfg, _densest_cluster, _floating, _t


def lidar_scan(env, sensor_name: str, grid, dropout: float = 0.2, range_noise: float = 0.02, min_points: int = 2,
               sectors: int = 16, max_range: float = 3.0, z_range=(0.1, 1.8), ball_clear: float = 0.3) -> dict:
    s = env.scene.sensors[sensor_name]
    hits = _t(s.data.ray_hits_w)  # (N, R, 3), inf = no hit
    pos = _t(s.data.pos_w)
    quat = _t(s.data.quat_w)
    rel = hits - pos.unsqueeze(1)
    hit = torch.isfinite(hits).all(dim=-1)
    rel = torch.where(hit.unsqueeze(-1), rel, torch.zeros_like(rel))
    if range_noise > 0:
        r = rel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        rel = rel * (1.0 + torch.randn_like(r) * range_noise / r)
    drop = torch.rand(hit.shape, device=hit.device) < dropout if dropout > 0 else torch.zeros_like(hit)
    ok = hit & ~drop
    z = pos[:, 2:3] + rel[..., 2]  # height above the floor (z = 0 here)
    ball = _densest_cluster(rel, _floating(rel, hit, drop, z, *grid))
    n = ball.sum(dim=1)
    found = n >= min_points
    mean = torch.where(ball.unsqueeze(-1), rel, torch.zeros_like(rel)).sum(dim=1) / n.clamp(min=1).unsqueeze(1)
    yaw_q = math_utils.yaw_quat(quat)
    m = math_utils.quat_apply_inverse(yaw_q, mean)
    bearing = torch.atan2(m[:, 1], m[:, 0])
    dist = m[:, :2].norm(dim=1)
    # obstacles: the rest, minus anything close to the detected ball
    near_ball = found.unsqueeze(1) & ((rel - mean.unsqueeze(1)).norm(dim=-1) < ball_clear)
    obs = ok & (z > z_range[0]) & (z < z_range[1]) & ~ball & ~near_ball
    ry = math_utils.quat_apply_inverse(yaw_q.unsqueeze(1).expand(-1, rel.shape[1], -1), rel)
    h = ry[..., :2].norm(dim=-1)
    az = torch.atan2(ry[..., 1], ry[..., 0])
    idx = ((az + math.pi) / (2 * math.pi) * sectors).long().clamp(0, sectors - 1)
    h = torch.where(obs, h.clamp(max=max_range), torch.full_like(h, max_range))
    sect = torch.full((h.shape[0], sectors), max_range, device=h.device)
    sect = sect.scatter_reduce(1, idx, h, reduce="amin")
    return {"found": found, "bearing": bearing, "dist": dist, "n": n, "sectors": sect, "max_range": max_range}


class WalkerLidarNavAction(WalkerLidarSearchAction):
    """WalkerLidarSearchAction whose rule and the policy's LiDAR observations share one scan per step."""

    cfg: WalkerLidarNavActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._scan = None
        self._scan_step = -1

    def scan(self) -> dict:
        step = int(self._env.common_step_counter)
        if self._scan is None or step != self._scan_step:
            c = self.cfg
            self._scan = lidar_scan(self._env, c.sensor_name, self._grid(), dropout=c.dropout,
                                    range_noise=c.range_noise, min_points=c.min_points, sectors=c.sectors,
                                    max_range=c.max_range)
            self._scan_step = step
        return self._scan

    def process_actions(self, actions: torch.Tensor):
        if self._rule is None:
            super().process_actions(actions)  # builds the rule (first call uses its own scan)
            self._rule.detect = lambda: (self.scan()["found"], self.scan()["bearing"], self.scan()["dist"],
                                         self.scan()["n"])
            return
        super().process_actions(actions)


class WalkerLidarObsAction(WalkerLidarNavAction):
    """No search rule: the walker gets the policy's command as is; ``scan()`` only feeds the observations."""

    def process_actions(self, actions: torch.Tensor):
        WalkerCommandAction.process_actions(self, actions)


@configclass
class WalkerLidarObsActionCfg(WalkerLidarSearchActionCfg):
    class_type: type = WalkerLidarObsAction
    detector: str = "floating"
    sectors: int = 16
    max_range: float = 3.0


@configclass
class WalkerLidarNavActionCfg(WalkerLidarSearchActionCfg):
    class_type: type = WalkerLidarNavAction
    detector: str = "floating"
    sectors: int = 16
    max_range: float = 3.0


# ------------------------------------------------------------------ observations
def lidar_ball_obs(env, action_name: str = "walk") -> torch.Tensor:
    """(N, 4): found, sin / cos of the bearing, distance / 5 (all 0 when not found)."""
    s = env.action_manager.get_term(action_name).scan()
    f = s["found"].float()
    out = torch.stack([f, torch.sin(s["bearing"]) * f, torch.cos(s["bearing"]) * f,
                       (s["dist"] / 5.0).clamp(0, 1) * f], dim=1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def lidar_obstacles(env, action_name: str = "walk") -> torch.Tensor:
    """(N, sectors): nearest obstacle per direction / max_range (1 = nothing within max_range)."""
    s = env.action_manager.get_term(action_name).scan()
    return torch.nan_to_num(s["sectors"] / s["max_range"], nan=1.0, posinf=1.0, neginf=0.0)


# ------------------------------------------------------------------ rewards
def clutter_proximity(env, min_dist: float = 0.4) -> torch.Tensor:
    """0..1: how far the robot root is inside ``min_dist`` of the nearest object footprint or wall."""
    root = env.scene["robot"].data.root_pos_w
    root = _t(root)[:, :2]
    d = clutter_clearance(env, root)
    return ((min_dist - d) / min_dist).clamp(0.0, 1.0)


def clutter_contact_cfg() -> ContactSensorCfg:
    """Contact sensor on every clutter prim. Only the robot can touch them (kinematic: no contact with the
    ground or each other), so a force on a clutter prim = the robot touched it. (Filtering a sensor on the
    robot to the clutter does not work: PhysX filters only a sensor on a single body.)"""
    return ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Clutter_.*", history_length=0)


def clutter_touch(env, sensor_name: str = "clutter_contact", threshold: float = 1.0) -> torch.Tensor:
    """(N, K) bool: clutter prim pushed with more than ``threshold`` N (by the robot)."""
    f = _t(env.scene.sensors[sensor_name].data.net_forces_w)  # (N, K, 3)
    return f.norm(dim=-1) > threshold


def clutter_contact(env, sensor_name: str = "clutter_contact", threshold: float = 1.0) -> torch.Tensor:
    """Number of clutter prims the robot is touching."""
    return clutter_touch(env, sensor_name, threshold).float().sum(dim=1)
