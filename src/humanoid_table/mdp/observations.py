from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .goal import goal_errors

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def goal_pose_rel(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Stand point in the robot's yaw frame and heading error: (dx, dy, dyaw). Shape (N, 3)."""
    pos_b, _, heading_err = goal_errors(env, command_name)
    return torch.cat([pos_b, heading_err.unsqueeze(1)], dim=1)


def feet_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """World-frame net contact force on each selected foot, flattened. Shape (N, 3 * num_feet). Privileged."""
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].flatten(1)
