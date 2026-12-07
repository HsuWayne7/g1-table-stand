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


def _cmd(env: ManagerBasedRLEnv, command_name: str) -> GaitVelocityCommand:
    return env.command_manager.get_term(command_name)


def walk_gait_clock(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """(N, 2) sin / cos of 2 pi * phase while walking; (0, 0) when the command is (near) zero = stand."""
    t = _cmd(env, command_name)
    a = 2.0 * math.pi * t.gait_phase
    return torch.stack([torch.sin(a), torch.cos(a)], dim=1) * t.moving().unsqueeze(1)


def walk_gait_contact(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Number of feet (0..2) whose contact matches the clock, only while walking. Left foot first in sensor_cfg."""
    t = _cmd(env, command_name)
    contact = env.scene.sensors[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    return (contact == t.gait_stance()).float().sum(dim=1) * t.moving()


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
