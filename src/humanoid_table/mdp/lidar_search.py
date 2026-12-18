"""Find the ball with the head LiDAR (Livox MID-360 on the G1), and the search rule that uses it (ball29d).

LiDAR model (approximate, not the real non-repetitive scan):
  * on ``mid360_link`` (URDF: torso_link + (0.0002835, 0.00003, 0.40618), pitch 0.0401 rad)
  * 360 deg around, vertical range from the cfg (MID-360 data sheet: about -7..+52 deg; the URDF mounts it
    upright, the real G1 may mount it upside down -> try both), 10 Hz
  * a regular grid of rays (channels x horizontal_res) + random dropout, small range noise
  * only the ground and the ball are in the ray-cast scene (in the real world: walls, people, the robot's own body)

Ball detection (works on the point cloud alone, so it can run on the real robot):
  hit points more than ``min_height`` above the ground are ball points (the arena is empty); if at least
  ``min_points`` of them: bearing = direction of their mean in the LiDAR yaw frame, distance = its range.

Search rule (``LidarSearchRule``), replaces the true-position rule of ``search_rule.py``:
  * ball seen by the LiDAR and outside the camera's view (|bearing| > ``start_deg``): turn in place toward it
    (shortest way) until |bearing| < ``stop_deg``, then hand back to the upper policy
  * ball not seen by the LiDAR for ``memory_s``: turn right in place (as before)
  * never while waiting after a touch
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils  # noqa: F401
import isaaclab.utils.math as math_utils
from isaaclab.sensors import MultiMeshRayCasterCfg, patterns
from isaaclab.utils.configclass import configclass

from .walker_action import WalkerCommandAction, WalkerCommandActionCfg

MID360_OFFSET_POS = (0.0002835, 0.00003, 0.40618)  # from torso_link (URDF mid360_joint)
MID360_PITCH = 0.04014257279586953


def mid360_cfg(torso_prim: str, vfov=(-7.0, 52.0), channels: int = 40, horizontal_res: float = 1.0,
               upside_down: bool = False) -> MultiMeshRayCasterCfg:
    """A MID-360-like LiDAR on the torso. ``upside_down``: rotate 180 deg about x (FOV then -52..+7 deg)."""
    hp = MID360_PITCH / 2
    q_pitch = (0.0, math.sin(hp), 0.0, math.cos(hp))  # (x, y, z, w)
    if upside_down:
        q_roll = (1.0, 0.0, 0.0, 0.0)  # 180 deg about x
        q = math_utils.quat_mul(torch.tensor([q_pitch]), torch.tensor([q_roll]))[0].tolist()
    else:
        q = list(q_pitch)
    return MultiMeshRayCasterCfg(
        prim_path=torso_prim,
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=MID360_OFFSET_POS, rot=tuple(q)),
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=channels, vertical_fov_range=vfov, horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=horizontal_res,
        ),
        max_distance=40.0,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/ground", track_mesh_transforms=False),
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Ball", track_mesh_transforms=True),
        ],
        debug_vis=False,
    )


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def lidar_ball(env, sensor_name: str = "lidar", min_height: float = 0.3, min_points: int = 2,
               dropout: float = 0.2, range_noise: float = 0.02):
    """Ball from the LiDAR points: (found (N,) bool, bearing (N,) rad in the LiDAR yaw frame, left > 0,
    distance (N,) m horizontal, n_points (N,))."""
    s = env.scene.sensors[sensor_name]
    hits = _t(s.data.ray_hits_w)  # (N, R, 3), inf = no hit
    pos = _t(s.data.pos_w)  # (N, 3)
    quat = _t(s.data.quat_w)
    rel = hits - pos.unsqueeze(1)
    ok = torch.isfinite(hits).all(dim=-1)
    if range_noise > 0:
        r = rel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        rel = rel * (1.0 + torch.randn_like(r) * range_noise / r)
    if dropout > 0:
        ok &= torch.rand(ok.shape, device=ok.device) >= dropout
    # height above the ground: the ground plane is z = 0 in this scene (real robot: from the estimated floor)
    z = pos[:, 2:3] + rel[..., 2]
    ball = ok & (z > min_height)
    n = ball.sum(dim=1)
    rel = torch.where(ball.unsqueeze(-1), rel, torch.zeros_like(rel))
    mean = rel.sum(dim=1) / n.clamp(min=1).unsqueeze(1)
    yaw_q = math_utils.yaw_quat(quat)
    m = math_utils.quat_apply_inverse(yaw_q, mean)
    bearing = torch.atan2(m[:, 1], m[:, 0])
    dist = m[:, :2].norm(dim=1)
    return n >= min_points, bearing, dist, n


class LidarSearchRule:
    def __init__(self, env, mid, half, wz: float = 1.0, start_deg: float = 43.5, stop_deg: float = 15.0,
                 memory_s: float = 1.0, sensor_name: str = "lidar", command_name: str = "ball", **det):
        self.env, self.sensor_name, self.command_name, self.det = env, sensor_name, command_name, det
        n, dev = env.num_envs, env.device
        self.left = ((torch.tensor([0.0, 0.0, abs(wz)], device=dev) - mid) / half).clamp(-1.0, 1.0)
        self.right = ((torch.tensor([0.0, 0.0, -abs(wz)], device=dev) - mid) / half).clamp(-1.0, 1.0)
        self.start, self.stop = math.radians(start_deg), math.radians(stop_deg)
        self.memory_steps = max(int(round(memory_s / env.step_dt)), 0)
        self.since_seen = torch.full((n,), 10**6, dtype=torch.long, device=dev)
        self.turn_dir = torch.zeros(n, device=dev)  # +1 left, -1 right, 0 policy
        self.found = torch.zeros(n, dtype=torch.bool, device=dev)
        self.bearing = torch.zeros(n, device=dev)

    @property
    def active(self) -> torch.Tensor:
        return self.turn_dir != 0

    def reset(self, ids):
        self.since_seen[ids] = 10**6
        self.turn_dir[ids] = 0.0

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        ball = self.env.command_manager.get_term(self.command_name)
        found, bearing, _, _ = lidar_ball(self.env, self.sensor_name, **self.det)
        self.found, self.bearing = found, bearing
        self.since_seen = torch.where(found, torch.zeros_like(self.since_seen), self.since_seen + 1)
        turning = self.turn_dir != 0
        # seen: start turning toward it when it is out of the camera's view; stop when it is near the middle
        side = torch.where(bearing >= 0, 1.0, -1.0)
        start_seen = found & (bearing.abs() > self.start)
        keep_seen = found & turning & (bearing.abs() > self.stop)
        d = torch.where(start_seen & ~turning, side, torch.where(keep_seen, side, torch.zeros_like(side)))
        # not seen for memory_s: turn right (keep the old direction if already turning)
        lost = self.since_seen > self.memory_steps
        d = torch.where(lost, torch.where(turning, self.turn_dir, torch.full_like(side, -1.0)), d)
        # a few frames without points (sparse LiDAR): keep doing what we did
        d = torch.where(~found & ~lost, self.turn_dir, d)
        self.turn_dir = torch.where(ball.waiting | ball.all_done, torch.zeros_like(d), d)
        out = actions.clone()
        out[self.turn_dir > 0] = self.left
        out[self.turn_dir < 0] = self.right
        return out


class WalkerLidarSearchAction(WalkerCommandAction):
    """WalkerCommandAction + LidarSearchRule. raw_actions = the command actually sent (observe it)."""

    cfg: WalkerLidarSearchActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._rule = None
        self.rule_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        c = self.cfg
        if self._rule is None:
            self._rule = LidarSearchRule(
                self._env, self._mid, self._half, wz=c.search_wz, start_deg=c.start_deg, stop_deg=c.stop_deg,
                memory_s=c.memory_s, sensor_name=c.sensor_name, command_name=c.command_name,
                min_height=c.min_height, min_points=c.min_points, dropout=c.dropout, range_noise=c.range_noise,
            )
        out = self._rule(actions)
        self.rule_active[:] = self._rule.active
        super().process_actions(out)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if self._rule is not None:
            ids = slice(None) if env_ids is None else env_ids
            self._rule.reset(ids)
            self.rule_active[ids] = False


@configclass
class WalkerLidarSearchActionCfg(WalkerCommandActionCfg):
    class_type: type = WalkerLidarSearchAction
    search_wz: float = 1.0
    start_deg: float = 43.5  # camera half view (87 deg)
    stop_deg: float = 15.0  # ~ middle 30 % of the image width
    memory_s: float = 1.0
    sensor_name: str = "lidar"
    command_name: str = "ball"
    min_height: float = 0.3
    min_points: int = 2
    dropout: float = 0.2
    range_noise: float = 0.02
