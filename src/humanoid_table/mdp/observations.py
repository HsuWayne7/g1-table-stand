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


def depth_image(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    min_depth: float,
    max_depth: float,
    noise_rel: float,
    dropout: float,
) -> torch.Tensor:
    """Depth camera image as (N, 1, H, W) in [0, 1] (= depth / max_depth). D435-like artifacts:

    * Gaussian noise with std ``noise_rel * depth``;
    * pixels closer than ``min_depth`` or with no hit are invalid (0), and a random ``dropout`` fraction of
      pixels is also set to 0 (holes in the depth map).
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    d = sensor.data.output["distance_to_image_plane"]
    d = d.torch if hasattr(d, "torch") else d
    d = d[..., 0].clone()  # (N, H, W)
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    d = d + torch.randn_like(d) * noise_rel * d
    invalid = (d < min_depth) | (torch.rand_like(d) < dropout)
    d = torch.where(invalid, torch.zeros_like(d), d.clamp(max=max_depth))
    return (d / max_depth).unsqueeze(1)
