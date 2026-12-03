"""Reward terms. d = xy distance from the robot root to the stand point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from isaaclab.utils.math import quat_apply, quat_apply_inverse, wrap_to_pi, yaw_quat

from .goal import goal_errors
from .path import table_path
from ..scene_cfg import TABLE_CENTER_XY, TABLE_SIZE

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def position_tanh(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """Dense approach reward: 1 - tanh(d / std)."""
    _, dist, _ = goal_errors(env, command_name)
    return 1.0 - torch.tanh(dist / std)


class position_progress(ManagerTermBase):
    """Approach-speed reward: (d_prev - d) / dt, clipped to [-max_speed, max_speed].

    Positive when the robot moves toward the stand point, negative when it moves away.
    The first step after a reset gives 0 (there is no previous distance yet).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_dist = torch.zeros(env.num_envs, device=env.device)
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._valid[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv, max_speed: float, command_name: str) -> torch.Tensor:
        _, dist, _ = goal_errors(env, command_name)
        speed = ((self._prev_dist - dist) / env.step_dt).clamp(-max_speed, max_speed)
        reward = torch.where(self._valid, speed, torch.zeros_like(speed))
        self._prev_dist = dist.clone()
        self._valid[:] = True
        return reward


def position_final_window(env: ManagerBasedRLEnv, std: float, window_s: float, command_name: str) -> torch.Tensor:
    """Precision reward 1 / (1 + (d/std)^2), given only in the last ``window_s`` seconds of the episode."""
    _, dist, _ = goal_errors(env, command_name)
    remaining = env.max_episode_length_s - env.episode_length_buf * env.step_dt
    return (remaining <= window_s).float() / (1.0 + (dist / std) ** 2)


def heading_error_near(env: ManagerBasedRLEnv, near_dist: float, command_name: str) -> torch.Tensor:
    """|heading error| when closer than ``near_dist`` (use a negative weight)."""
    _, dist, heading_err = goal_errors(env, command_name)
    return heading_err.abs() * (dist < near_dist)


def stand_still_near(
    env: ManagerBasedRLEnv, near_dist: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Squared base xy speed plus yaw rate when closer than ``near_dist`` (use a negative weight)."""
    _, dist, _ = goal_errors(env, command_name)
    robot = env.scene[asset_cfg.name]
    lin = torch.sum(robot.data.root_lin_vel_b.torch[:, :2] ** 2, dim=1)
    ang = robot.data.root_ang_vel_b.torch[:, 2] ** 2
    return (lin + ang) * (dist < near_dist)


def joint_deviation_near(
    env: ManagerBasedRLEnv, near_dist: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum |q - q_default| over the selected joints when closer than ``near_dist`` (use a negative weight)."""
    _, dist, _ = goal_errors(env, command_name)
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = robot.data.joint_pos.torch[:, ids] - robot.data.default_joint_pos.torch[:, ids]
    return torch.sum(dev.abs(), dim=1) * (dist < near_dist)


def feet_air_time_far(
    env: ManagerBasedRLEnv, far_dist: float, threshold: float, command_name: str, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Official biped air-time reward, but only while farther than ``far_dist`` (no stepping in place at the goal).

    Same logic as ``feet_air_time_positive_biped`` in isaaclab_tasks locomotion/velocity/mdp/rewards.py.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    _, dist, _ = goal_errors(env, command_name)
    return reward * (dist > far_dist)


def goal_velocity_tracking(
    env: ManagerBasedRLEnv, max_speed: float, std: float, command_name: str
) -> torch.Tensor:
    """exp(-|v_xy - v_des|^2 / std^2), v_des = unit(goal - robot) * min(max_speed, d).

    Like the velocity-tracking reward of the official walking task, but the command always points at the goal
    and shrinks to zero as the robot arrives (slow down near the goal, stand still on it).
    """
    term = env.command_manager.get_term(command_name)
    robot = term.robot
    vec = term.pos_command_w[:, :2] - robot.data.root_pos_w.torch[:, :2]
    dist = torch.linalg.norm(vec, dim=1, keepdim=True)
    v_des = vec / dist.clamp(min=1e-6) * dist.clamp(max=max_speed)
    v = robot.data.root_lin_vel_w.torch[:, :2]
    return torch.exp(-torch.sum(torch.square(v - v_des), dim=1) / std**2)


def heading_tracking(env: ManagerBasedRLEnv, near_dist: float, std: float, command_name: str) -> torch.Tensor:
    """exp(-yaw_err^2 / std^2). Far (d > near_dist): face the goal point. Near: face the goal heading (the table)."""
    term = env.command_manager.get_term(command_name)
    robot = term.robot
    vec = term.pos_command_w[:, :2] - robot.data.root_pos_w.torch[:, :2]
    dist = torch.linalg.norm(vec, dim=1)
    yaw_des = torch.where(dist > near_dist, torch.atan2(vec[:, 1], vec[:, 0]), term.heading_command_w)
    err = wrap_to_pi(yaw_des - robot.data.heading_w.torch)
    return torch.exp(-torch.square(err) / std**2)


def body_upright_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Squared xy part of gravity in the body frame of ``asset_cfg.body_names`` (0 when the body is upright).

    Like the official flat_orientation_l2, but for a chosen body (here the torso) instead of the root (pelvis).
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids[0]]
    gravity_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(quat.shape[0], 3)
    gravity_b = quat_apply_inverse(quat, gravity_w)
    return torch.sum(torch.square(gravity_b[:, :2]), dim=1)


def feet_yaw_align_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum over feet of (foot yaw - pelvis yaw)^2. 0 when every toe points the same way as the body.

    Punishes toe-in (pigeon-toed) and toe-out. Foot yaw is the heading of the foot body's x-axis.
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids]  # (N, F, 4)
    x_axis = torch.zeros(quat.shape[:-1] + (3,), device=env.device)
    x_axis[..., 0] = 1.0
    fwd = quat_apply(quat.reshape(-1, 4), x_axis.reshape(-1, 3)).reshape(x_axis.shape)
    foot_yaw = torch.atan2(fwd[..., 1], fwd[..., 0])
    err = wrap_to_pi(foot_yaw - asset.data.heading_w.torch.unsqueeze(1))
    return torch.sum(torch.square(err), dim=1)


def joint_deviation_final_window(
    env: ManagerBasedRLEnv, window_s: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum |q - q_default| over the selected joints, only in the last ``window_s`` seconds of the episode.

    Time-gated instead of distance-gated, so it does not create a "wall" at some distance from the goal.
    """
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dev = robot.data.joint_pos.torch[:, ids] - robot.data.default_joint_pos.torch[:, ids]
    remaining = env.max_episode_length_s - env.episode_length_buf * env.step_dt
    return torch.sum(dev.abs(), dim=1) * (remaining <= window_s)


def feet_stance_near(
    env: ManagerBasedRLEnv,
    near_dist: float,
    stance_width: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Near the goal, feet side by side: (dx_LR)^2 + (width - stance_width)^2 in the pelvis yaw frame.

    ``asset_cfg.body_names`` must list the left foot first, then the right foot. Only when closer than
    ``near_dist`` (walking needs the feet to be apart front/back).
    """
    _, dist, _ = goal_errors(env, command_name)
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    p = robot.data.body_link_pos_w.torch[:, ids] - robot.data.root_pos_w.torch[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w.torch)
    p_l = quat_apply_inverse(q, p[:, 0])
    p_r = quat_apply_inverse(q, p[:, 1])
    dx = p_l[:, 0] - p_r[:, 0]
    width = p_l[:, 1] - p_r[:, 1]
    return (torch.square(dx) + torch.square(width - stance_width)) * (dist < near_dist)


# ---------------------------------------------------------------------------------------------------------------
# Around-the-table path versions (see path.py): walk up to the table first, then along its edge to the stand point.
# Same formulas as position_tanh / position_progress / goal_velocity_tracking / heading_tracking, but with the
# path length / path direction / "face the table" heading instead of the straight line to the stand point.
# ---------------------------------------------------------------------------------------------------------------


def path_position_tanh(env: ManagerBasedRLEnv, std: float, command_name: str) -> torch.Tensor:
    """1 - tanh(path_dist / std)."""
    path_dist, _, _, _ = table_path(env, command_name)
    return 1.0 - torch.tanh(path_dist / std)


class path_position_progress(ManagerTermBase):
    """(path_prev - path) / dt, clipped to [-max_speed, max_speed]. 0 on the first step after a reset."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, device=env.device)
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._valid[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv, max_speed: float, command_name: str) -> torch.Tensor:
        path_dist, _, _, _ = table_path(env, command_name)
        speed = ((self._prev - path_dist) / env.step_dt).clamp(-max_speed, max_speed)
        reward = torch.where(self._valid, speed, torch.zeros_like(speed))
        self._prev = path_dist.clone()
        self._valid[:] = True
        return reward


def _pillar_relax(env: ManagerBasedRLEnv, robot, pillar_names, pillar_radius: float, relax_dist: float, relax_scale: float):
    """Factor relax_scale where the root is within relax_dist of a pillar surface, else 1 (1 everywhere if no pillars)."""
    if not pillar_names or relax_dist <= 0.0:
        return 1.0
    root_xy = robot.data.root_pos_w.torch[:, :2]
    d = torch.stack(
        [torch.linalg.norm(root_xy - env.scene[n].data.root_pos_w.torch[:, :2], dim=1) for n in pillar_names], 1
    ).min(dim=1).values - pillar_radius
    return torch.where(d < relax_dist, relax_scale, 1.0)


def path_velocity_tracking(
    env: ManagerBasedRLEnv,
    max_speed: float,
    std: float,
    command_name: str,
    pillar_names: list[str] | None = None,
    pillar_radius: float = 0.0,
    relax_dist: float = 0.0,
    relax_scale: float = 1.0,
) -> torch.Tensor:
    """exp(-|v_xy - v_des|^2 / std^2), v_des = path direction * min(max_speed, path_dist).

    Optional: multiplied by ``relax_scale`` within ``relax_dist`` of a pillar surface (the path ignores pillars, so
    walking around one should not cost the full path reward). Default: no change.
    """
    path_dist, move_dir, _, _ = table_path(env, command_name)
    robot = env.command_manager.get_term(command_name).robot
    v_des = move_dir * path_dist.clamp(max=max_speed).unsqueeze(1)
    v = robot.data.root_lin_vel_w.torch[:, :2]
    rew = torch.exp(-torch.sum(torch.square(v - v_des), dim=1) / std**2)
    return rew * _pillar_relax(env, robot, pillar_names, pillar_radius, relax_dist, relax_scale)


def path_heading_tracking(
    env: ManagerBasedRLEnv,
    near_dist: float,
    std: float,
    command_name: str,
    pillar_names: list[str] | None = None,
    pillar_radius: float = 0.0,
    relax_dist: float = 0.0,
    relax_scale: float = 1.0,
) -> torch.Tensor:
    """exp(-yaw_err^2 / std^2).

    Front region: like heading_tracking (face the stand point when far, the goal heading when near).
    Elsewhere: face the table (so the cube stays in view while side-stepping along the edge).
    """
    _, _, face_yaw, front = table_path(env, command_name)
    term = env.command_manager.get_term(command_name)
    _, dist, _ = goal_errors(env, command_name)
    yaw_des = torch.where(front & (dist <= near_dist), term.heading_command_w, face_yaw)
    err = wrap_to_pi(yaw_des - term.robot.data.heading_w.torch)
    rew = torch.exp(-torch.square(err) / std**2)
    return rew * _pillar_relax(env, term.robot, pillar_names, pillar_radius, relax_dist, relax_scale)


def feet_stance_final(
    env: ManagerBasedRLEnv,
    window_s: float,
    near_dist: float,
    stance_width: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Feet side by side at the end: |dx_LR| + |width - stance_width| in the pelvis yaw frame.

    L1 instead of the squared error of ``feet_stance_near``, so a 5-10 cm offset is still punished clearly.
    Only in the last ``window_s`` seconds of the episode and closer than ``near_dist`` to the stand point.
    ``asset_cfg.body_names`` must list the left foot first, then the right foot.
    """
    _, dist, _ = goal_errors(env, command_name)
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    p = robot.data.body_link_pos_w.torch[:, ids] - robot.data.root_pos_w.torch[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w.torch)
    p_l = quat_apply_inverse(q, p[:, 0])
    p_r = quat_apply_inverse(q, p[:, 1])
    dx = p_l[:, 0] - p_r[:, 0]
    width = p_l[:, 1] - p_r[:, 1]
    remaining = env.max_episode_length_s - env.episode_length_buf * env.step_dt
    return (dx.abs() + (width - stance_width).abs()) * ((remaining <= window_s) & (dist < near_dist))


def feet_dx_final(
    env: ManagerBasedRLEnv,
    window_s: float,
    near_dist: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """|dx_LR| (front/back offset of the feet, pelvis yaw frame) only, same gating as ``feet_stance_final``.

    Separate from the width term so the policy cannot trade a narrower stance for a smaller front/back offset.
    ``asset_cfg.body_names`` must list the left foot first, then the right foot.
    """
    _, dist, _ = goal_errors(env, command_name)
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.body_ids
    p = robot.data.body_link_pos_w.torch[:, ids] - robot.data.root_pos_w.torch[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w.torch)
    dx = quat_apply_inverse(q, p[:, 0])[:, 0] - quat_apply_inverse(q, p[:, 1])[:, 0]
    remaining = env.max_episode_length_s - env.episode_length_buf * env.step_dt
    return dx.abs() * ((remaining <= window_s) & (dist < near_dist))


def pillar_proximity(
    env: ManagerBasedRLEnv,
    clear_dist: float,
    pillar_radius: float,
    pillar_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Too close to a pillar: sum over pillars of max(0, clear_dist - d), d = xy distance root -> pillar surface.

    Gives a signal before the robot touches a pillar (contact only ends the episode). 0 when every pillar is
    farther than ``clear_dist``.
    """
    robot = env.scene[asset_cfg.name]
    root_xy = robot.data.root_pos_w.torch[:, :2]
    pen = torch.zeros(env.num_envs, device=env.device)
    for name in pillar_names:
        p_xy = env.scene[name].data.root_pos_w.torch[:, :2]
        d = torch.linalg.norm(root_xy - p_xy, dim=1) - pillar_radius
        pen += (clear_dist - d).clamp(min=0.0)
    return pen


def pillar_approach(
    env: ManagerBasedRLEnv,
    near_dist: float,
    pillar_radius: float,
    pillar_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Walking toward a close pillar: sum over pillars within ``near_dist`` (surface) of max(0, v_xy . unit(pillar - root)).

    Only the speed component toward the pillar counts, so side-stepping or backing away is free.
    """
    robot = env.scene[asset_cfg.name]
    root_xy = robot.data.root_pos_w.torch[:, :2]
    v = robot.data.root_lin_vel_w.torch[:, :2]
    pen = torch.zeros(env.num_envs, device=env.device)
    for name in pillar_names:
        to_p = env.scene[name].data.root_pos_w.torch[:, :2] - root_xy
        dist = torch.linalg.norm(to_p, dim=1)
        v_toward = (v * to_p).sum(dim=1) / dist.clamp(min=1e-6)
        pen += v_toward.clamp(min=0.0) * (dist - pillar_radius < near_dist)
    return pen


def lateral_walk_far(env: ManagerBasedRLEnv, far_dist: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Sideways walking far from the table: |v_y| in the pelvis yaw frame (m/s) when the root is more than
    ``far_dist`` from the table edge (env frame). Near the table side-stepping along the edge stays free.

    Keeps the head camera pointed where the robot walks, so obstacles on the way are in view.
    """
    robot = env.scene[asset_cfg.name]
    rel = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    du = ((rel[:, 0] - TABLE_CENTER_XY[0]).abs() - TABLE_SIZE[0] / 2).clamp(min=0.0)
    dv = ((rel[:, 1] - TABLE_CENTER_XY[1]).abs() - TABLE_SIZE[1] / 2).clamp(min=0.0)
    far = torch.sqrt(du * du + dv * dv) > far_dist
    v_b = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_lin_vel_w.torch)
    return v_b[:, 1].abs() * far
