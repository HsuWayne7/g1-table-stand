"""Simulated onboard perception of the table (head depth camera, D435-like) + leg/IMU odometry.

The policy must not see the true goal. Instead it sees what a table detector on the head camera would give:

* The table is *detected* only when its center is inside the camera's horizontal field of view and range.
  (Vertical FOV is NOT checked: we assume the camera is pitched down enough to see the table top up close.)
* A detection has noise (grows with distance), a fixed latency, and random drop-outs.
* Detections are stored in an odometry frame. Between detections the estimate is carried by odometry
  (integrated base velocity + gyro yaw rate with per-episode scale error, bias and white noise), so it drifts.
* The goal (stand point in front of the table) is derived from the estimated table pose.

Output per env (6): [dx, dy, dyaw of the estimated stand pose in the body yaw frame,
                     visible_now, seen_ever, min(time_since_seen, 5 s) / 5]. dx, dy, dyaw = 0 until first seen.

One shared state object lives on the env (``env._table_perception``), updated once per env step
(guarded by ``env.common_step_counter``, because observations can be computed more than once per step).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi

from ..scene_cfg import STAND_POS_XY, STAND_YAW, TABLE_CENTER_XY

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# stand pose expressed in the table frame (table yaw = 0 in the scene)
_STAND_IN_TABLE = (STAND_POS_XY[0] - TABLE_CENTER_XY[0], STAND_POS_XY[1] - TABLE_CENTER_XY[1])
_STAND_YAW_IN_TABLE = STAND_YAW


def _rot(yaw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c, s = torch.cos(yaw), torch.sin(yaw)
    return c * x - s * y, s * x + c * y


class TablePerception:
    def __init__(self, env: ManagerBasedRLEnv, cfg: dict):
        self.env = env
        self.cfg = cfg
        n, dev = env.num_envs, env.device
        self.n, self.dev = n, dev
        self.robot = env.scene["robot"]
        self.table = env.scene["table"]
        self.cam_body = self.robot.find_bodies(cfg["camera_body"])[0][0]
        k = cfg["latency_steps"]
        # odometry pose (x, y, yaw) in the odom frame (= body pose at reset)
        self.odom = torch.zeros(n, 3, device=dev)
        self.odom_scale = torch.zeros(n, device=dev)
        self.odom_bias = torch.zeros(n, device=dev)
        # latency buffer of detections, already in the odom frame: [k+1, n, 3] and validity
        self.hist = torch.zeros(k + 1, n, 3, device=dev)
        self.hist_ok = torch.zeros(k + 1, n, dtype=torch.bool, device=dev)
        # current table estimate in the odom frame
        self.est = torch.zeros(n, 3, device=dev)
        self.seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.visible = torch.zeros(n, dtype=torch.bool, device=dev)
        self.t_since = torch.zeros(n, device=dev)
        self.t_episode = torch.zeros(n, device=dev)
        self.first_seen_t = torch.full((n,), float("nan"), device=dev)
        self.out = torch.zeros(n, 6, device=dev)
        self.last_counter = -1
        self.reset(torch.arange(n, device=dev))

    # ------------------------------------------------------------------
    def reset(self, env_ids: torch.Tensor):
        c = self.cfg
        m = len(env_ids)
        self.odom[env_ids] = 0.0
        self.odom_scale[env_ids] = (torch.rand(m, device=self.dev) * 2 - 1) * c["odom_scale_err"]
        self.odom_bias[env_ids] = (torch.rand(m, device=self.dev) * 2 - 1) * c["odom_yaw_bias"]
        self.hist[:, env_ids] = 0.0
        self.hist_ok[:, env_ids] = False
        self.est[env_ids] = 0.0
        self.seen[env_ids] = False
        self.visible[env_ids] = False
        self.t_since[env_ids] = c["max_since_s"]
        self.t_episode[env_ids] = 0.0
        self.first_seen_t[env_ids] = float("nan")
        self.out[env_ids] = 0.0
        self.out[env_ids, 5] = 1.0

    # ------------------------------------------------------------------
    def _true_table_in_body(self):
        """True table pose relative to the base (pelvis), in the base yaw frame, and camera visibility."""
        c = self.cfg
        base_pos = self.robot.data.root_pos_w.torch
        base_yaw = self.robot.data.heading_w.torch
        tab_pos = self.table.data.root_pos_w.torch
        tab_yaw = euler_xyz_from_quat(self.table.data.root_quat_w.torch)[2]
        # visibility from the camera body (horizontal FOV + range)
        cam_pos = self.robot.data.body_link_pos_w.torch[:, self.cam_body]
        cam_yaw = euler_xyz_from_quat(self.robot.data.body_link_quat_w.torch[:, self.cam_body])[2]
        cx, cy = _rot(-cam_yaw, tab_pos[:, 0] - cam_pos[:, 0], tab_pos[:, 1] - cam_pos[:, 1])
        dist = torch.sqrt(cx**2 + cy**2)
        bearing = torch.atan2(cy, cx)
        in_view = (bearing.abs() < math.radians(c["hfov_deg"] / 2)) & (dist > c["range_m"][0]) & (dist < c["range_m"][1])
        # pose relative to the base
        bx, by = _rot(-base_yaw, tab_pos[:, 0] - base_pos[:, 0], tab_pos[:, 1] - base_pos[:, 1])
        byaw = wrap_to_pi(tab_yaw - base_yaw)
        return bx, by, byaw, dist, in_view

    def update(self):
        if self.env.common_step_counter == self.last_counter:
            return
        self.last_counter = self.env.common_step_counter
        c, dt, n = self.cfg, self.env.step_dt, self.n

        # 1) odometry: integrate noisy body velocity and yaw rate
        v = self.robot.data.root_lin_vel_b.torch[:, :2] * (1.0 + self.odom_scale.unsqueeze(1))
        v = v + torch.randn(n, 2, device=self.dev) * c["odom_vel_noise"]
        wz = self.robot.data.root_ang_vel_b.torch[:, 2] + self.odom_bias + torch.randn(n, device=self.dev) * c["odom_yaw_noise"]
        self.odom[:, 2] = wrap_to_pi(self.odom[:, 2] + wz * dt)
        dx_o, dy_o = _rot(self.odom[:, 2], v[:, 0] * dt, v[:, 1] * dt)
        self.odom[:, 0] += dx_o
        self.odom[:, 1] += dy_o

        # 2) detection now (noisy), converted to the odom frame with the current odom pose
        bx, by, byaw, dist, in_view = self._true_table_in_body()
        detected = in_view & (torch.rand(n, device=self.dev) > c["dropout"])
        sig = c["pos_noise"][0] + c["pos_noise"][1] * dist
        bx = bx + torch.randn(n, device=self.dev) * sig
        by = by + torch.randn(n, device=self.dev) * sig
        byaw = byaw + torch.randn(n, device=self.dev) * math.radians(c["yaw_noise_deg"])
        ox, oy = _rot(self.odom[:, 2], bx, by)
        meas = torch.stack([self.odom[:, 0] + ox, self.odom[:, 1] + oy, wrap_to_pi(self.odom[:, 2] + byaw)], dim=1)
        self.hist = torch.roll(self.hist, 1, dims=0)
        self.hist_ok = torch.roll(self.hist_ok, 1, dims=0)
        self.hist[0] = meas
        self.hist_ok[0] = detected

        # 3) the detection that arrives now is the one made latency_steps ago
        arrived = self.hist_ok[-1]
        self.est[arrived] = self.hist[-1][arrived]
        self.t_episode += dt
        newly = arrived & ~self.seen
        self.first_seen_t[newly] = self.t_episode[newly]
        self.seen |= arrived
        self.visible = arrived
        self.t_since = torch.where(arrived, torch.zeros_like(self.t_since), (self.t_since + dt).clamp(max=c["max_since_s"]))

        # 4) stand pose from the estimated table pose, expressed in the current (odom) body frame
        sx, sy = _rot(self.est[:, 2], torch.full((n,), _STAND_IN_TABLE[0], device=self.dev),
                      torch.full((n,), _STAND_IN_TABLE[1], device=self.dev))
        gx, gy = self.est[:, 0] + sx - self.odom[:, 0], self.est[:, 1] + sy - self.odom[:, 1]
        gx, gy = _rot(-self.odom[:, 2], gx, gy)
        gyaw = wrap_to_pi(self.est[:, 2] + _STAND_YAW_IN_TABLE - self.odom[:, 2])
        seen_f = self.seen.float()
        self.out = torch.stack(
            [gx * seen_f, gy * seen_f, gyaw * seen_f, self.visible.float(), seen_f, self.t_since / c["max_since_s"]],
            dim=1,
        )


def _get(env: ManagerBasedRLEnv, cfg: dict | None = None) -> TablePerception | None:
    p = getattr(env, "_table_perception", None)
    if p is None and cfg is not None:
        p = TablePerception(env, cfg)
        env._table_perception = p
    return p


def perceived_goal(env: ManagerBasedRLEnv, perception_cfg: dict) -> torch.Tensor:
    """Observation: perceived stand pose + visibility flags, shape (N, 6). See module docstring."""
    p = _get(env, perception_cfg)
    p.update()
    return p.out


def reset_perception(env: ManagerBasedRLEnv, env_ids: torch.Tensor):
    """Reset event: clear odometry and table estimate of the reset envs."""
    p = _get(env)
    if p is not None:
        p.reset(env_ids)
