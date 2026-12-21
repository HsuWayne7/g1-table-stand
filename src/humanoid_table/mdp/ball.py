"""Ball-touch task: find a floating ball with the head depth camera, touch it with the body, stop and stand.

The ball is a kinematic sphere without collision (only the depth camera sees it). A "touch" is decided by
distance: the robot body is approximated by a few proxy spheres (palms, elbows, belly, chest, head); the touch gap
is the smallest surface-to-surface distance from a proxy sphere to the ball (negative = overlapping).

One ball is "done" when the robot touches it (gap < ``touch_margin``, not deeper than ``max_penetration``) and stands
still (|v_xy| < ``still_lin``, |yaw rate| < ``still_ang``) for ``hold_s`` seconds. The ball then jumps to a new random
spot around the robot. After ``num_balls`` balls the episode ends (termination ``all_balls_done``).

Everything is kept in the command term ``BallCommand`` (name ``ball`` in the env cfg). Order inside one env step
(ManagerBasedRLEnv.step): terminations -> rewards -> resets -> commands. So a ball finished in the command update of
step t is seen by the terminations / rewards of step t+1 (flag ``success_step``), then cleared.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg, RewardTermCfg

# (body name, offset in the body frame (m), proxy sphere radius (m)).
# Measured at the default pose (root/pelvis z 0.748): palms (0.21, +-0.16, 0.82), elbow_roll (0.09, +-0.16, 0.83),
# shoulders z 1.01, imu z 0.90. torso_link's frame sits at the pelvis, so chest / belly / head are offsets from it.
TOUCH_PROXIES = [
    ("left_palm_link", (0.0, 0.0, 0.0), 0.04),
    ("right_palm_link", (0.0, 0.0, 0.0), 0.04),
    ("left_elbow_roll_link", (0.0, 0.0, 0.0), 0.04),
    ("right_elbow_roll_link", (0.0, 0.0, 0.0), 0.04),
    ("torso_link", (0.03, 0.0, 0.08), 0.10),  # belly, z ~0.83
    ("torso_link", (0.03, 0.0, 0.25), 0.11),  # chest, z ~1.00, front surface x ~0.14
    ("torso_link", (0.0, 0.0, 0.43), 0.09),  # head, z ~1.18
]


class BallCommand(CommandTerm):
    """Ball position, touch / hold state and the count of finished balls. ``command`` = ball in the robot yaw
    frame (x, y, z relative to the root), for the critic only."""

    cfg: BallCommandCfg

    def __init__(self, cfg: BallCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.ball = env.scene[cfg.ball_name]
        n, dev = self.num_envs, self.device
        self.ball_pos_w = torch.zeros(n, 3, device=dev)
        self.hold_time = torch.zeros(n, device=dev)
        self.balls_done = torch.zeros(n, dtype=torch.long, device=dev)
        self.success_step = torch.zeros(n, dtype=torch.bool, device=dev)
        self.all_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ball_start_t = torch.zeros(n, device=dev)  # episode time when the current ball appeared
        self.ball_time_sum = torch.zeros(n, device=dev)  # summed time of the finished balls
        self.wait_end_step = torch.zeros(n, dtype=torch.bool, device=dev)  # the 1 s wait ended (still alive)
        self.wait_left = torch.zeros(n, device=dev)
        self.wait_score_sum = torch.zeros(n, device=dev)  # graded wait: summed stillness during the wait
        self.wait_score_n = torch.zeros(n, device=dev)
        self.wait_score = torch.zeros(n, device=dev)  # mean stillness (0..1) of the wait that just ended  # > 0: ball touched and hidden, next ball after the wait
        self.ball_serial = torch.zeros(n, dtype=torch.long, device=dev)  # +1 every time a ball is placed
        self.line_start = torch.zeros(n, 2, device=dev)  # robot root xy when the current ball appeared
        self.gait_phase = torch.zeros(n, device=dev)  # gait clock 0..1 (gait_period > 0); held at 0 while waiting
        # curriculum-controlled
        self.dist_range = tuple(cfg.dist_range)
        self.half_angle = math.radians(cfg.half_angle_deg)
        # proxies
        proxies = cfg.touch_proxies if cfg.touch_proxies is not None else TOUCH_PROXIES
        names = [p[0] for p in proxies]
        uniq = sorted(set(names), key=names.index)
        ids, _ = self.robot.find_bodies(uniq, preserve_order=True)
        self._proxy_body = torch.tensor([ids[uniq.index(nm)] for nm in names], device=dev)
        self._proxy_off = torch.tensor([p[1] for p in proxies], device=dev)
        self._proxy_r = torch.tensor([p[2] for p in proxies], device=dev)
        self.metrics["touch_gap"] = torch.zeros(n, device=dev)
        # gait / stop statistics per episode (logged as Metrics/ball/*; no effect on training)
        self._feet_sensor = None
        if cfg.gait_metrics:
            self._feet_sensor = env.scene.sensors[cfg.contact_sensor_name]
            self._feet_ids, _ = self._feet_sensor.find_bodies(list(cfg.feet_body_names), preserve_order=True)
            self._g_moving = torch.zeros(n, device=dev)
            self._g_left = torch.zeros(n, device=dev)
            self._g_right = torch.zeros(n, device=dev)
            self._g_flight = torch.zeros(n, device=dev)
            self._g_wait_steps = torch.zeros(n, device=dev)
            self._g_wait_speed = torch.zeros(n, device=dev)
            self._g_seek_steps = torch.zeros(n, device=dev)
            self._g_approach = torch.zeros(n, device=dev)
            for k in ("left_contact", "right_contact", "flight", "wait_speed", "approach_speed"):
                self.metrics[k] = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        return f"BallCommand: {self.cfg.num_balls} balls, r {self.cfg.ball_radius} m"

    # ------------------------------------------------------------------ geometry
    @property
    def command(self) -> torch.Tensor:
        vec_w = self.ball_pos_w - self.robot.data.root_pos_w.torch
        return quat_apply_inverse(yaw_quat(self.robot.data.root_link_quat_w.torch), vec_w)

    def proxy_points_w(self) -> torch.Tensor:
        """(N, P, 3) world positions of the proxy sphere centers."""
        pos = self.robot.data.body_link_pos_w.torch[:, self._proxy_body]
        quat = self.robot.data.body_link_quat_w.torch[:, self._proxy_body]
        off = self._proxy_off.unsqueeze(0).expand(pos.shape[0], -1, -1)
        return pos + quat_apply(quat.reshape(-1, 4), off.reshape(-1, 3)).reshape(pos.shape)

    def touch_gap(self) -> torch.Tensor:
        """(N,) smallest surface distance proxy sphere <-> ball (m), negative when overlapping."""
        d = torch.linalg.norm(self.proxy_points_w() - self.ball_pos_w.unsqueeze(1), dim=-1)
        return (d - self._proxy_r - self.cfg.ball_radius).min(dim=1).values

    def ball_xy_dist(self) -> torch.Tensor:
        return torch.linalg.norm(self.ball_pos_w[:, :2] - self.robot.data.root_pos_w.torch[:, :2], dim=1)

    def approach_speed(self) -> torch.Tensor:
        """(N,) base velocity toward the ball, horizontal (m/s); negative when moving away."""
        d = self.ball_pos_w[:, :2] - self.robot.data.root_pos_w.torch[:, :2]
        u = d / torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-6)
        return (self.robot.data.root_lin_vel_w.torch[:, :2] * u).sum(dim=1)

    @property
    def waiting(self) -> torch.Tensor:
        """(N,) bool: the last ball was touched and is hidden; the next one appears after ``wait_s``."""
        return self.wait_left > 0

    def hide_ball(self, env_ids: torch.Tensor):
        """Move the ball below the ground (the camera sees the ground first); ``ball_pos_w`` keeps the old spot."""
        n = len(env_ids)
        pose = torch.zeros(n, 7, device=self.device)
        pose[:, :3] = self.ball_pos_w[env_ids]
        pose[:, 2] -= 20.0
        pose[:, 6] = 1.0
        self.ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    def episode_time(self) -> torch.Tensor:
        return self._env.episode_length_buf.float() * self._env.step_dt

    # ------------------------------------------------------------------ placement
    def place_ball(self, env_ids: torch.Tensor):
        """New random ball for ``env_ids`` around the robot's current position and heading."""
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device
        k = 64
        root = self.robot.data.root_pos_w.torch[env_ids, :2]
        heading = self.robot.data.heading_w.torch[env_ids]
        origin = self._env.scene.env_origins[env_ids, :2]
        lo = max(self.dist_range[0], self.cfg.min_dist)
        hi = max(self.dist_range[1], lo)
        r = torch.empty(n, k, device=dev).uniform_(lo, hi)
        a = heading.unsqueeze(1) + torch.empty(n, k, device=dev).uniform_(-self.half_angle, self.half_angle)
        x = root[:, 0:1] + r * torch.cos(a)
        y = root[:, 1:2] + r * torch.sin(a)
        valid = torch.hypot(x - origin[:, 0:1], y - origin[:, 1:2]) < self.cfg.area_radius
        if self.cfg.clutter_clearance > 0:
            from .clutter import clutter_clearance

            valid &= clutter_clearance(self._env, torch.stack([x, y], dim=-1), env_ids) > self.cfg.clutter_clearance
        first = torch.argmax(valid.int(), dim=1)
        rows = torch.arange(n, device=dev)
        bx, by = x[rows, first], y[rows, first]
        # fallback (robot near the area edge, no candidate inside): toward the env origin, min_dist + 0.5 away
        none = ~valid.any(dim=1)
        if none.any():
            to_o = origin[none] - root[none]
            u = to_o / torch.linalg.norm(to_o, dim=1, keepdim=True).clamp(min=1e-6)
            fb = root[none] + u * (self.cfg.min_dist + 0.5)
            bx[none], by[none] = fb[:, 0], fb[:, 1]
        bz = torch.empty(n, device=dev).uniform_(*self.cfg.height_range)
        self.ball_pos_w[env_ids] = torch.stack([bx, by, bz], dim=1)
        self.line_start[env_ids] = root
        pose = torch.zeros(n, 7, device=dev)
        pose[:, :3] = self.ball_pos_w[env_ids]
        pose[:, 6] = 1.0  # identity quaternion (x, y, z, w)
        self.ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.ball.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.ball_start_t[env_ids] = self.episode_time()[env_ids]
        self.hold_time[env_ids] = 0.0
        self.wait_left[env_ids] = 0.0
        self.ball_serial[env_ids] += 1

    # ------------------------------------------------------------------ CommandTerm hooks
    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        # episode summary of the envs being reset (state is still the end-of-episode state here)
        done = self.balls_done[env_ids].float()
        log = self._env.extras.setdefault("log", {})
        log["Metrics/balls_done"] = done.mean().item()
        log["Metrics/all_balls_rate"] = self.all_done[env_ids].float().mean().item()
        total = done.sum().item()
        if total > 0:
            log["Metrics/time_per_ball"] = self.ball_time_sum[env_ids].sum().item() / total
        return super().reset(env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device)
        self.balls_done[env_ids] = 0
        self.success_step[env_ids] = False
        self.all_done[env_ids] = False
        self.ball_time_sum[env_ids] = 0.0
        if self._feet_sensor is not None:
            for buf in (self._g_moving, self._g_left, self._g_right, self._g_flight, self._g_wait_steps, self._g_wait_speed,
                        self._g_seek_steps, self._g_approach):
                buf[env_ids] = 0.0
        self.gait_phase[env_ids] = 0.0
        self.place_ball(env_ids)
        self.ball_start_t[env_ids] = 0.0

    def _update_metrics(self):
        self.metrics["touch_gap"] = self.touch_gap()
        if self._feet_sensor is None:
            return
        contact = self._feet_sensor.data.current_contact_time.torch[:, self._feet_ids] > 0.0
        speed = self.robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1)
        moving = (speed > 0.3) & ~self.waiting
        mf = moving.float()
        self._g_moving += mf
        self._g_left += mf * contact[:, 0]
        self._g_right += mf * contact[:, 1]
        self._g_flight += mf * (~contact[:, 0] & ~contact[:, 1])
        wf = self.waiting.float()
        self._g_wait_steps += wf
        self._g_wait_speed += wf * speed
        m = self._g_moving.clamp(min=1.0)
        self.metrics["left_contact"] = self._g_left / m
        self.metrics["right_contact"] = self._g_right / m
        self.metrics["flight"] = self._g_flight / m
        self.metrics["wait_speed"] = self._g_wait_speed / self._g_wait_steps.clamp(min=1.0)
        seek = (~self.waiting & ~self.all_done).float()
        self._g_seek_steps += seek
        self._g_approach += seek * self.approach_speed()
        self.metrics["approach_speed"] = self._g_approach / self._g_seek_steps.clamp(min=1.0)

    def _update_command(self):
        self.success_step[:] = False
        self.wait_end_step[:] = False
        # wait after a touch (wait_s > 0): count down, then the next ball (or all_done after the last one)
        waiting = self.waiting
        v = self.robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1)
        w = self.robot.data.root_ang_vel_w.torch[:, 2].abs()
        if waiting.any():
            if self.cfg.wait_still_required:
                # the wait counts down only while standing still; any motion restarts it
                still = (v < self.cfg.wait_still_lin) & (w < self.cfg.wait_still_ang)
                self.wait_left = torch.where(
                    waiting & still,
                    self.wait_left - self._env.step_dt,
                    torch.where(waiting, torch.full_like(self.wait_left, self.cfg.wait_s), self.wait_left),
                )
            else:
                self.wait_left[waiting] -= self._env.step_dt
            if self.cfg.wait_score_std > 0:
                still = torch.exp(-(v / self.cfg.wait_score_std) ** 2 - (w / self.cfg.wait_score_std_ang) ** 2)
                self.wait_score_sum += still * waiting
                self.wait_score_n += waiting.float()
            end = waiting & (self.wait_left <= 1e-6)
            if end.any():
                ids = end.nonzero().flatten()
                self.wait_left[ids] = 0.0
                self.wait_end_step[ids] = True
                self.wait_score[ids] = self.wait_score_sum[ids] / self.wait_score_n[ids].clamp(min=1.0)
                self.wait_score_sum[ids] = 0.0
                self.wait_score_n[ids] = 0.0
                last = self.balls_done[ids] >= self.cfg.num_balls
                self.all_done[ids[last]] = True
                self.place_ball(ids[~last])
        gap = self.touch_gap()
        if self.cfg.max_tilt > 0:
            upright = self.robot.data.projected_gravity_b.torch[:, :2].norm(dim=1) < math.sin(self.cfg.max_tilt)
        else:
            upright = torch.ones_like(waiting)
        ok = (
            upright
            &
            (gap < self.cfg.touch_margin)
            & (gap > -self.cfg.max_penetration)
            & (v < self.cfg.still_lin)
            & (w < self.cfg.still_ang)
            & ~self.all_done
            & ~waiting
        )
        self.hold_time = torch.where(ok, self.hold_time + self._env.step_dt, torch.zeros_like(self.hold_time))
        fin = ok & (self.hold_time >= self.cfg.hold_s)
        if fin.any():
            ids = fin.nonzero().flatten()
            self.ball_time_sum[ids] += self.episode_time()[ids] - self.ball_start_t[ids]
            self.balls_done[ids] += 1
            self.success_step[ids] = True
            self.hold_time[ids] = 0.0
            if self.cfg.wait_s > 0:
                self.wait_left[ids] = self.cfg.wait_s
                self.wait_score_sum[ids] = 0.0
                self.wait_score_n[ids] = 0.0
                self.hide_ball(ids)
            else:
                last = self.balls_done[ids] >= self.cfg.num_balls
                self.all_done[ids[last]] = True
                self.place_ball(ids[~last])
        # gait clock: runs while a ball is to be found, held at 0 during the wait (restarts at 0 with the next ball)
        if self.cfg.gait_period > 0:
            stop = self.waiting | self.all_done
            self.gait_phase = torch.where(
                stop, torch.zeros_like(self.gait_phase), (self.gait_phase + self._env.step_dt / self.cfg.gait_period) % 1.0
            )

    def gait_clock_active(self) -> torch.Tensor:
        return ~(self.waiting | self.all_done) if self.cfg.gait_period > 0 else torch.zeros_like(self.all_done)

    def gait_stance(self) -> torch.Tensor:
        """(N, 2) bool: left / right foot should be on the ground now (right foot half a period behind)."""
        legs = torch.stack([self.gait_phase, (self.gait_phase + 0.5) % 1.0], dim=1)
        return legs < self.cfg.gait_stance_frac


@configclass
class BallCommandCfg(CommandTermCfg):
    class_type: type = BallCommand

    asset_name: str = "robot"
    ball_name: str = "ball"
    ball_radius: float = 0.10
    num_balls: int = 5
    dist_range: tuple[float, float] = (1.0, 5.0)
    """Horizontal distance robot root -> ball center at spawn (changed by the curriculum)."""
    half_angle_deg: float = 180.0
    """Ball direction relative to the robot heading is within +-half_angle (changed by the curriculum)."""
    height_range: tuple[float, float] = (0.8, 1.1)
    """Ball center height above the ground."""
    area_radius: float = 4.0
    """Ball centers stay within this distance of the env origin (robots do not walk into other envs)."""
    clutter_clearance: float = 0.0
    """> 0 (m): ball center at least this far (horizontally) from every clutter footprint (mdp/clutter.py)."""
    min_dist: float = 1.0
    """Never closer than this to the robot root (also when the curriculum or the area limit shrinks the range)."""
    touch_margin: float = 0.03
    max_penetration: float = 0.05
    still_lin: float = 0.15
    still_ang: float = 0.5
    hold_s: float = 0.5
    """Stand still this long while touching. 0 = the touch itself finishes the ball."""
    wait_s: float = 0.0
    """> 0: after a touch the ball is hidden for wait_s seconds, then the next ball appears (or the episode ends)."""
    wait_still_required: bool = False
    """True: the wait only counts down while standing still (wait_still_lin / wait_still_ang); motion restarts it."""
    wait_still_lin: float = 0.3
    wait_still_ang: float = 0.5
    wait_score_std: float = 0.0
    """> 0: during the wait, stillness exp(-(v/std)^2 - (yaw_rate/std_ang)^2) is averaged into ``wait_score``."""
    wait_score_std_ang: float = 1.0
    max_tilt: float = 0.0
    """> 0 (rad): a touch only counts while the pelvis tilt is below this."""
    gait_metrics: bool = False
    """Log per-episode foot contact / flight fractions while moving and the mean speed while waiting."""
    contact_sensor_name: str = "contact_forces"
    feet_body_names: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
    gait_period: float = 0.0
    """> 0 (s): gait clock period (left + right step); the clock stops during the wait. 0 = no clock."""
    gait_stance_frac: float = 0.55
    """Fraction of the period each foot should be on the ground (> 0.5: short double support, no flight)."""
    touch_proxies: list | None = None
    """(body, offset, radius) proxy spheres; None = TOUCH_PROXIES (G1 23-DoF minimal bodies)."""


def _ball(env: ManagerBasedRLEnv, command_name: str) -> BallCommand:
    return env.command_manager.get_term(command_name)


# ====================================================================== observations (critic, privileged)
def ball_state(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """(N, 6): ball in the robot yaw frame (x, y, z), touch gap, hold progress, finished-ball fraction."""
    t = _ball(env, command_name)
    return torch.cat(
        [
            t.command,
            t.touch_gap().unsqueeze(1),
            (
                t.wait_left / t.cfg.wait_s
                if t.cfg.wait_s > 0
                else (t.hold_time / t.cfg.hold_s if t.cfg.hold_s > 0 else torch.zeros_like(t.hold_time))
            ).unsqueeze(1),  # no wait and no hold (ball29c): 0, not 0 / 0
            (t.balls_done.float() / t.cfg.num_balls).unsqueeze(1),
        ],
        dim=1,
    )


# ====================================================================== terminations
def all_balls_done(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _ball(env, command_name).all_done


# ====================================================================== rewards (task)
def ball_success(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1 on the step after a ball was finished."""
    return _ball(env, command_name).success_step.float()


def ball_success_after_wait(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1 on the step after the wait that follows a touch ended (the robot did not fall during the wait)."""
    return _ball(env, command_name).wait_end_step.float()


def ball_success_graded(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """On the step after the wait ended: the mean stillness (0..1) during that wait. Less motion = more."""
    t = _ball(env, command_name)
    return t.wait_end_step.float() * t.wait_score


def all_done_time_bonus(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Remaining episode time (s) on the step after the last ball was finished: earlier = more."""
    t = _ball(env, command_name)
    remaining = env.max_episode_length_s - t.episode_time()
    return t.all_done.float() * t.success_step.float() * remaining


def ball_velocity_tracking(
    env: ManagerBasedRLEnv, max_speed: float, slow_gain: float, std: float, command_name: str
) -> torch.Tensor:
    """exp(-|v_xy - v_des|^2 / std^2), v_des = unit(ball_xy - root_xy) * min(max_speed, slow_gain * max(gap, 0)).

    Full speed far away, slows down linearly within max_speed / slow_gain of the ball surface, 0 when touching.
    """
    t = _ball(env, command_name)
    vec = t.ball_pos_w[:, :2] - t.robot.data.root_pos_w.torch[:, :2]
    u = vec / torch.linalg.norm(vec, dim=1, keepdim=True).clamp(min=1e-6)
    speed = (slow_gain * t.touch_gap().clamp(min=0.0)).clamp(max=max_speed)
    v_des = u * speed.unsqueeze(1)
    v = t.robot.data.root_lin_vel_w.torch[:, :2]
    return torch.exp(-torch.sum(torch.square(v - v_des), dim=1) / std**2)


class ball_progress(ManagerTermBase):
    """(gap_prev - gap) / dt clipped to [-max_speed, max_speed]; 0 on the first step of each new ball."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, device=env.device)
        self._prev_serial = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._prev_serial[env_ids] = -1

    def __call__(self, env: ManagerBasedRLEnv, max_speed: float, command_name: str) -> torch.Tensor:
        t = _ball(env, command_name)
        gap = t.touch_gap().clamp(min=0.0)
        valid = (self._prev_serial == t.ball_serial) & ~t.waiting
        speed = ((self._prev - gap) / env.step_dt).clamp(-max_speed, max_speed)
        self._prev = gap.clone()
        self._prev_serial = torch.where(t.waiting, -1, t.ball_serial)
        return torch.where(valid & ~t.all_done, speed, torch.zeros_like(speed))


def ball_heading_tracking(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """exp(-yaw_err^2 / std^2), yaw_err = direction to the ball - robot heading (camera looks where the ball is)."""
    t = _ball(env, command_name)
    vec = t.ball_pos_w[:, :2] - t.robot.data.root_pos_w.torch[:, :2]
    err = wrap_to_pi(torch.atan2(vec[:, 1], vec[:, 0]) - t.robot.data.heading_w.torch)
    return torch.exp(-torch.square(err) / std**2)


# ====================================================================== ball29h2: walk the straight line to the ball
def _line(t: BallCommand):
    """Signed lateral offset (m, left > 0) of the root from the line start -> ball, and the heading error (rad)."""
    root = t.robot.data.root_pos_w.torch[:, :2]
    a = t.line_start
    b = t.ball_pos_w[:, :2]
    u = b - a
    u = u / torch.linalg.norm(u, dim=1, keepdim=True).clamp(min=1e-6)
    d = root - a
    lat = u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]
    vec = b - root
    err = wrap_to_pi(torch.atan2(vec[:, 1], vec[:, 0]) - t.robot.data.heading_w.torch)
    return lat, err


def ball_line_obs(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Critic (N, 3): lateral offset from the straight line (clamped +-2 m), sin / cos of the heading error."""
    lat, err = _line(_ball(env, command_name))
    return torch.stack([lat.clamp(-2.0, 2.0), torch.sin(err), torch.cos(err)], dim=1)


def ball_line_deviation(env: ManagerBasedRLEnv, max_dev: float, command_name: str) -> torch.Tensor:
    """|lateral offset| from the straight line start -> ball (m, capped), while a ball is to be found."""
    t = _ball(env, command_name)
    lat, _ = _line(t)
    return lat.abs().clamp(max=max_dev) * (~t.waiting & ~t.all_done).float()


def ball_straight_walk(
    env: ManagerBasedRLEnv, max_speed: float, line_std: float, heading_std: float, command_name: str
) -> torch.Tensor:
    """Speed toward the ball (0..1 of max_speed) x on the line x facing the ball: only paid while moving."""
    t = _ball(env, command_name)
    lat, err = _line(t)
    v = (t.approach_speed() / max_speed).clamp(0.0, 1.0)
    return v * torch.exp(-torch.square(lat / line_std)) * torch.exp(-torch.square(err / heading_std)) * (
        ~t.waiting & ~t.all_done
    ).float()


def ball_near_tanh(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """Coarse approach reward: 1 - tanh(max(gap, 0) / std). 0 while waiting for the next ball."""
    t = _ball(env, command_name)
    return (1.0 - torch.tanh(t.touch_gap().clamp(min=0.0) / std)) * ~t.waiting


def ball_distance_linear(env: ManagerBasedRLEnv, zero_dist: float, min_value: float, command_name: str) -> torch.Tensor:
    """Closer = more, farther = less (ball9): clamp(1 - gap / zero_dist, min_value, 1), gap = distance to the ball
    surface (m). Positive inside zero_dist, negative beyond, floored at min_value. 0 while waiting / all done."""
    t = _ball(env, command_name)
    r = (1.0 - t.touch_gap().clamp(min=0.0) / zero_dist).clamp(min=min_value, max=1.0)
    return r * ~(t.waiting | t.all_done)


def ball_touch_fine(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """Fine approach reward 1 / (1 + (max(gap, 0) / std)^2): 1 when touching, 0.8 at 0.5*std."""
    t = _ball(env, command_name)
    gap = t.touch_gap().clamp(min=0.0)
    return 1.0 / (1.0 + (gap / std) ** 2) * ~t.waiting


def ball_penetration(env: ManagerBasedRLEnv, free_depth: float, command_name: str) -> torch.Tensor:
    """max(0, -gap - free_depth): how far a proxy sphere is inside the ball beyond ``free_depth`` (m)."""
    return (-_ball(env, command_name).touch_gap() - free_depth).clamp(min=0.0)


def _near(env: ManagerBasedRLEnv, near_gap: float, command_name: str) -> torch.Tensor:
    return (_ball(env, command_name).touch_gap() < near_gap).float()


def stand_still_near_ball(
    env: ManagerBasedRLEnv, near_gap: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """|v_xy|^2 + yaw_rate^2 when the touch gap is below ``near_gap`` (negative weight)."""
    robot = env.scene[asset_cfg.name]
    lin = torch.sum(robot.data.root_lin_vel_b.torch[:, :2] ** 2, dim=1)
    ang = robot.data.root_ang_vel_b.torch[:, 2] ** 2
    return (lin + ang) * _near(env, near_gap, command_name)


def feet_stance_near_ball(
    env: ManagerBasedRLEnv, near_gap: float, stance_width: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Feet side by side when at the ball: |dx_LR| + |width - stance_width| (L1, pelvis yaw frame).
    ``asset_cfg.body_names``: left foot first, then right foot."""
    robot = env.scene[asset_cfg.name]
    p = robot.data.body_link_pos_w.torch[:, asset_cfg.body_ids] - robot.data.root_pos_w.torch[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w.torch)
    p_l = quat_apply_inverse(q, p[:, 0])
    p_r = quat_apply_inverse(q, p[:, 1])
    return ((p_l[:, 0] - p_r[:, 0]).abs() + (p_l[:, 1] - p_r[:, 1] - stance_width).abs()) * _near(
        env, near_gap, command_name
    )


def joint_deviation_near_ball(
    env: ManagerBasedRLEnv, near_gap: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Sum |q - q_default| when at the ball (negative weight): stand in the default posture."""
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = robot.data.joint_pos.torch[:, ids] - robot.data.default_joint_pos.torch[:, ids]
    return torch.sum(dev.abs(), dim=1) * _near(env, near_gap, command_name)


def feet_air_time_far_ball(
    env: ManagerBasedRLEnv, far_gap: float, threshold: float, command_name: str, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Official biped air-time reward (same as ``feet_air_time_far``), only while the gap is above ``far_gap``."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    return reward * (_ball(env, command_name).touch_gap() > far_gap)


def lateral_walk_far_ball(
    env: ManagerBasedRLEnv, far_gap: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """|sideways speed| (pelvis yaw frame) while far from the ball: walk facing forward (camera sees the way)."""
    robot = env.scene[asset_cfg.name]
    v_b = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_lin_vel_w.torch)
    return v_b[:, 1].abs() * (_ball(env, command_name).touch_gap() > far_gap)


# ====================================================================== ball3: touch = done, stop during the wait
def wait_stand_still(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """exp(-(|v_xy|^2 + yaw_rate^2) / std^2) while waiting for the next ball (after a touch), else 0."""
    robot = env.scene[asset_cfg.name]
    lin = torch.sum(robot.data.root_lin_vel_b.torch[:, :2] ** 2, dim=1)
    ang = robot.data.root_ang_vel_b.torch[:, 2] ** 2
    return torch.exp(-(lin + ang) / std**2) * _ball(env, command_name).waiting


def feet_air_time_seek(
    env: ManagerBasedRLEnv, threshold: float, command_name: str, sensor_cfg: SceneEntityCfg, min_speed: float = 0.0
) -> torch.Tensor:
    """Official biped air-time reward while a ball is to be found (not during the wait). No distance gate.
    ``min_speed`` > 0: only while the base moves faster than this (no reward for marching in place)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold) * ~_ball(env, command_name).waiting
    if min_speed > 0:
        t = _ball(env, command_name)
        reward = reward * (t.robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1) > min_speed)
    return reward


class feet_offset_ema(ManagerTermBase):
    """Anti-lunge: |EMA of (x_left - x_right)| in the pelvis yaw frame (m), EMA time constant ``tau`` s.

    Alternating steps average out to ~0; one foot always ahead (lunge / shuffle) gives a large value.
    ``asset_cfg.body_names``: left foot first, then right foot.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._ema = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._ema[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, tau: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        robot = env.scene[asset_cfg.name]
        p = robot.data.body_link_pos_w.torch[:, asset_cfg.body_ids] - robot.data.root_pos_w.torch[:, None, :]
        q = yaw_quat(robot.data.root_link_quat_w.torch)
        dx = quat_apply_inverse(q, p[:, 0])[:, 0] - quat_apply_inverse(q, p[:, 1])[:, 0]
        a = min(env.step_dt / tau, 1.0)
        self._ema = (1.0 - a) * self._ema + a * dx
        return self._ema.abs()


# ====================================================================== ball5: gait loophole penalties
def foot_air_too_long(env: ManagerBasedRLEnv, max_air: float, cap: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum over feet of clamp(air_time - max_air, 0, cap) (s): every foot must land regularly (no one-leg hop)."""
    air = env.scene.sensors[sensor_cfg.name].data.current_air_time.torch[:, sensor_cfg.body_ids]
    return (air - max_air).clamp(min=0.0, max=cap).sum(dim=1)


def flight_phase(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """1 when no foot touches the ground (jumping / running)."""
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    return (~contact.any(dim=1)).float()


def speed_over_limit(
    env: ManagerBasedRLEnv, limit: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """max(0, |v_xy| - limit) (m/s)."""
    v = env.scene[asset_cfg.name].data.root_lin_vel_w.torch[:, :2].norm(dim=1)
    return (v - limit).clamp(min=0.0)


def feet_too_close(env: ManagerBasedRLEnv, min_width: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """max(0, min_width - lateral foot distance) (m, pelvis yaw frame; left foot first): no crossing feet."""
    robot = env.scene[asset_cfg.name]
    p = robot.data.body_link_pos_w.torch[:, asset_cfg.body_ids] - robot.data.root_pos_w.torch[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w.torch)
    width = quat_apply_inverse(q, p[:, 0])[:, 1] - quat_apply_inverse(q, p[:, 1])[:, 1]
    return (min_width - width).clamp(min=0.0)


# ====================================================================== ball7: gait clock (as Unitree's G1 legged_gym)
def gait_clock(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Policy input (N, 2): sin / cos of 2 pi * gait phase while the clock runs; (0, 0) during the wait (= stand)."""
    t = _ball(env, command_name)
    a = 2.0 * math.pi * t.gait_phase
    return torch.stack([torch.sin(a), torch.cos(a)], dim=1) * t.gait_clock_active().unsqueeze(1)


def gait_phase_contact(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, approach_full: float = 0.0
) -> torch.Tensor:
    """Number of feet (0..2) whose contact matches the clock (on the ground in stance, in the air in swing);
    0 while the clock is stopped. ``sensor_cfg.body_names``: left foot first.
    ``approach_full`` > 0: times clamp(speed toward the ball / approach_full, 0, 1): nothing for stepping in place,
    backing off or circling; full at approach_full m/s toward the ball (ball8)."""
    t = _ball(env, command_name)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    match = (contact == t.gait_stance()).float().sum(dim=1) * t.gait_clock_active()
    if approach_full > 0:
        match = match * (t.approach_speed() / approach_full).clamp(min=0.0, max=1.0)
    return match


def gait_swing_height(
    env: ManagerBasedRLEnv, height: float, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Sum over feet in the air of (foot z - height)^2 (m^2) while the clock runs: lift the swing foot, no drag."""
    t = _ball(env, command_name)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    z = env.scene[asset_cfg.name].data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2]
    return (((z - height) ** 2) * ~contact).sum(dim=1) * t.gait_clock_active()


# ====================================================================== curriculum
class BallCurriculum(ManagerTermBase):
    """Widen the ball spawn area in levels when enough balls are finished.

    ``levels``: list of (max distance (m), half angle (deg)); the min distance stays at the cfg value. Every
    ``num_envs`` finished episodes the finished-ball fraction (balls_done / num_balls, averaged) is checked; above
    ``promote_rate`` the next level is used. ``target_balls`` (optional) replaces num_balls in that fraction
    (for endless-ball training). Runs before the resets, so the ball state is the end-of-episode state.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._level = int(cfg.params.get("start_level", 0))
        self._count = 0
        self._sum = 0.0
        self._last = 0.0
        self._applied = False

    def _apply(self, t: BallCommand, levels):
        d, a = levels[self._level]
        t.dist_range = (t.cfg.dist_range[0], d)
        t.half_angle = math.radians(a)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        command_name: str,
        levels: list,
        promote_rate: float,
        target_balls: int | None = None,
        start_level: int = 0,
    ) -> dict[str, float]:
        t = _ball(env, command_name)
        if not self._applied:
            self._apply(t, levels)
            self._applied = True
        if len(env_ids) > 0:
            target = target_balls or t.cfg.num_balls
            self._sum += (t.balls_done[env_ids].float() / target).clamp(max=1.0).sum().item()
            self._count += len(env_ids)
        if self._count >= env.num_envs:
            self._last = self._sum / self._count
            if self._last > promote_rate and self._level < len(levels) - 1:
                self._level += 1
                self._apply(t, levels)
            self._count = 0
            self._sum = 0.0
        d, a = levels[self._level]
        return {"level": float(self._level), "max_dist": d, "half_angle_deg": a, "ball_fraction": self._last}
