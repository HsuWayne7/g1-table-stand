"""Goal errors computed fresh from the robot state (the command term's own buffers lag one step)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def goal_errors(env: ManagerBasedRLEnv, command_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (goal xy in robot yaw frame (N, 2), xy distance (N,), heading error in [-pi, pi] (N,))."""
    term = env.command_manager.get_term(command_name)
    robot = term.robot
    vec_w = term.pos_command_w - robot.data.root_pos_w.torch[:, :3]
    vec_w[:, 2] = 0.0
    pos_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w.torch), vec_w)[:, :2]
    dist = torch.linalg.norm(vec_w[:, :2], dim=1)
    heading_err = wrap_to_pi(term.heading_command_w - robot.data.heading_w.torch)
    return pos_b, dist, heading_err
