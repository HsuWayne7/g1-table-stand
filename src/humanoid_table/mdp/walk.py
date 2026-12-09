"""Stage 1 of the two-layer ball task: a blind walking skill that follows velocity commands (vx, vy, wz).

Gait clock as Unitree's G1 legged_gym (as ball7): period ``gait_period``, left foot should be on the ground in phase
[0, stance_frac), right foot half a period later. The clock runs only while the command asks for motion; with a
(near) zero command it stops at 0, its input becomes (0, 0) and the robot should stand still.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .walk_command import GaitVelocityCommand


@configclass
class GaitVelocityCommandCfg(UniformVelocityCommandCfg):
    # a string: the class is imported only when the env is built (importing velocity_command loads USD / Kit,
    # which crashes train.py when it happens before the app starts)
    class_type: type | str = "humanoid_table.mdp.walk_command:GaitVelocityCommand"
    gait_period: float = 0.8
    stance_frac: float = 0.55
    move_lin_threshold: float = 0.1
    """|v_xy| command above this (m/s) = walk (clock runs)."""
    move_ang_threshold: float = 0.2
    """|yaw rate| command above this (rad/s) = walk (turn in place with steps)."""
    rel_turn_envs: float = 0.0
    """Share of resampled commands that turn in place: vx = vy = 0, |wz| uniform in [move_ang_threshold, max]."""
    max_lin_rate: float = 0.0
    """If > 0: the command moves toward the sampled target at most this fast (m/s per s); 0 = jumps at once."""
    max_ang_rate: float = 0.0
    """If > 0: the same for the yaw rate (rad/s per s)."""
    balance_first: bool = False
    """If True, a zero command does not stop the gait at once: the robot counts as walking (gait clock and gait
    rewards on, stand rewards off) until its measured speed is below settle_lin / settle_ang; it then stands until
    the command asks for motion again or it is pushed above 2 x those speeds."""
    settle_lin: float = 0.2
    """Measured |v_xy| (m/s) below which a robot with a zero command may start standing."""
    settle_ang: float = 0.3
    """Measured |yaw rate| (rad/s) below which a robot with a zero command may start standing."""
    settle_window: float = 0.0
    """balance_first: judge the speeds above on their mean over this many seconds (0 = instantaneous). Stepping in
    place sways the pelvis above 0.2 m/s at times, so instantaneous speed never settled (walk6)."""


def _cmd(env: ManagerBasedRLEnv, command_name: str) -> GaitVelocityCommand:
    return env.command_manager.get_term(command_name)


def walk_gait_clock(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """(N, 2) sin / cos of 2 pi * phase while walking; (0, 0) when the command is (near) zero = stand."""
    t = _cmd(env, command_name)
    a = 2.0 * math.pi * t.gait_phase
    return torch.stack([torch.sin(a), torch.cos(a)], dim=1) * t.moving().unsqueeze(1)


def walk_gait_contact(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, only_when_commanded: bool = False
) -> torch.Tensor:
    """Number of feet (0..2) whose contact matches the clock, only while walking. Left foot first in sensor_cfg.
    only_when_commanded: also require that the command asks for motion, so stepping after a zero command (balance
    first) earns nothing and standing is the only way to earn more (walk6b kept stepping to avoid stand mode)."""
    t = _cmd(env, command_name)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    on = t.moving() & t.cmd_moving() if only_when_commanded else t.moving()
    return (contact == t.gait_stance()).float().sum(dim=1) * on


def walk_swing_height(
    env: ManagerBasedRLEnv, height: float, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Sum over feet in the air of (foot z - height)^2 while walking: lift the swing foot."""
    t = _cmd(env, command_name)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    z = env.scene[asset_cfg.name].data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2]
    return (((z - height) ** 2) * ~contact).sum(dim=1) * t.moving()


def stand_feet_contact(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """1 when the command is (near) zero and both feet are on the ground."""
    t = _cmd(env, command_name)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    return contact.all(dim=1).float() * ~t.moving()


def stand_still_motion(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """|v_xy|^2 + yaw_rate^2 when the command is (near) zero: no drifting while standing."""
    t = _cmd(env, command_name)
    r = env.scene[asset_cfg.name]
    m = torch.sum(r.data.root_lin_vel_b.torch[:, :2] ** 2, dim=1) + r.data.root_ang_vel_b.torch[:, 2] ** 2
    return m * ~t.moving()


def stand_joint_deviation(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum |q - q_default| of the given joints when the command is (near) zero: stand in the default pose."""
    t = _cmd(env, command_name)
    r = env.scene[asset_cfg.name]
    d = (r.data.joint_pos.torch[:, asset_cfg.joint_ids] - r.data.default_joint_pos.torch[:, asset_cfg.joint_ids]).abs()
    return d.sum(dim=1) * ~t.moving()


# ====================================================================== walk2: Unitree's G1 velocity recipe
def walk_energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Sum |torque x joint velocity| (W), as Unitree's ``energy`` reward."""
    r = env.scene[asset_cfg.name]
    return (r.data.applied_torque.torch * r.data.joint_vel.torch).abs().sum(dim=1)


def foot_clearance(
    env: ManagerBasedRLEnv, target_height: float, std: float, tanh_mult: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Unitree's foot_clearance_reward: exp(-sum((z - target)^2 * tanh(tanh_mult * |v_foot_xy|)) / std)."""
    r = env.scene[asset_cfg.name]
    err = (r.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - target_height) ** 2
    vel = torch.tanh(tanh_mult * torch.norm(r.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2))
    return torch.exp(-torch.sum(err * vel, dim=1) / std)


def vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids,
    command_name: str,
    lin_term: str,
    ang_term: str,
    lin_x_limit: tuple[float, float],
    lin_y_limit: tuple[float, float],
    ang_limit: tuple[float, float],
    step: float = 0.1,
    promote: float = 0.8,
) -> torch.Tensor:
    """Command range curriculum as Unitree's lin_vel_cmd_levels (+ the same for yaw rate): once per episode length,
    if the mean episode tracking reward of the reset envs is above ``promote`` x its weight, widen the ranges by
    ``step`` on both sides, up to the limits. Returns the current max forward command."""
    rng = _cmd(env, command_name).cfg.ranges
    if env.common_step_counter % env.max_episode_length == 0 and len(env_ids) > 0:
        rm = env.reward_manager
        for term, keys, limits in (
            (lin_term, ("lin_vel_x", "lin_vel_y"), (lin_x_limit, lin_y_limit)),
            (ang_term, ("ang_vel_z",), (ang_limit,)),
        ):
            mean = torch.mean(rm._episode_sums[term][env_ids]) / env.max_episode_length_s
            if mean > promote * rm.get_term_cfg(term).weight:
                for k, lim in zip(keys, limits):
                    lo, hi = getattr(rng, k)
                    setattr(rng, k, (max(lo - step, lim[0]), min(hi + step, lim[1])))
    return torch.tensor(rng.lin_vel_x[1], device=env.device)


# ====================================================================== walk5: yaw curriculum per second alive
def yaw_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids,
    command_name: str,
    ang_term: str,
    ang_limit: tuple[float, float],
    step: float = 0.1,
    promote: float = 0.8,
    min_alive_s: float = 2.0,
) -> torch.Tensor:
    """Widen the yaw-rate command range by ``step`` (up to ``ang_limit``) once per episode length, when the reset
    envs earned on average more than ``promote`` x weight of the yaw tracking reward per second ALIVE (walk2's
    per-episode sum / 20 s was cut by falls and never promoted). Envs alive less than ``min_alive_s`` are ignored.
    Returns the current max yaw-rate command."""
    rng = _cmd(env, command_name).cfg.ranges
    if env.common_step_counter % env.max_episode_length == 0 and len(env_ids) > 0:
        rm = env.reward_manager
        alive_s = env.episode_length_buf[env_ids].float() * env.step_dt
        ok = alive_s >= min_alive_s
        if ok.any():
            per_s = (rm._episode_sums[ang_term][env_ids][ok] / alive_s[ok]).mean()
            if per_s > promote * rm.get_term_cfg(ang_term).weight:
                lo, hi = rng.ang_vel_z
                rng.ang_vel_z = (max(lo - step, ang_limit[0]), min(hi + step, ang_limit[1]))
    return torch.tensor(rng.ang_vel_z[1], device=env.device)


# ====================================================================== walk29: Unitree's own reward / curriculum
def unitree_feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name: str | None = None,
) -> torch.Tensor:
    """Unitree's feet_gait (unitree_rl_lab tasks/locomotion/mdp/rewards.py): global phase from the episode time; per
    foot +1 when (phase < threshold) == in contact; only while |command| > 0.1. The policy does not see the phase."""
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    reward = torch.zeros(env.num_envs, device=env.device)
    for i, off in enumerate(offset):
        stance = ((global_phase + off) % 1.0)[:, 0] < threshold
        reward += (~(stance ^ contact[:, i])).float()
    if command_name is not None:
        cmd = env.command_manager.get_command(command_name)
        reward *= torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) > 0.1
    return reward


def unitree_lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids,
    reward_term_name: str = "track_lin_vel_xy",
    command_name: str = "base_velocity",
    lin_x_limit: tuple[float, float] = (-0.5, 1.0),
    lin_y_limit: tuple[float, float] = (-0.3, 0.3),
) -> torch.Tensor:
    """Unitree's lin_vel_cmd_levels: once per episode length, if the mean episode tracking reward of the reset envs
    is above 0.8 x its weight, widen lin_vel_x and lin_vel_y by 0.1 on both sides, up to the limits."""
    rng = env.command_manager.get_term(command_name).cfg.ranges
    rm = env.reward_manager
    reward = torch.mean(rm._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s
    if env.common_step_counter % env.max_episode_length == 0:
        if reward > rm.get_term_cfg(reward_term_name).weight * 0.8:
            for k, lim in (("lin_vel_x", lin_x_limit), ("lin_vel_y", lin_y_limit)):
                lo, hi = getattr(rng, k)
                setattr(rng, k, (max(lo - 0.1, lim[0]), min(hi + 0.1, lim[1])))
    return torch.tensor(rng.lin_vel_x[1], device=env.device)


@configclass
class TurnVelocityCommandCfg(UniformVelocityCommandCfg):
    """Unitree's uniform velocity command plus a share of turn-in-place commands (walk29c). The command stays 3 values,
    so the policy observations do not change."""

    class_type: type | str = "humanoid_table.mdp.walk_command:TurnVelocityCommand"
    rel_turn_envs: float = 0.2
    """Share of resampled commands that turn in place: vx = vy = 0, |wz| uniform in [min_turn, ang_vel_z max]."""
    min_turn: float = 0.2
