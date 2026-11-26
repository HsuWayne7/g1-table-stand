from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def table_contact(env: ManagerBasedRLEnv, sensor_names: list[str], threshold: float) -> torch.Tensor:
    """True if any listed robot-table contact sensor reports a force above ``threshold`` (N)."""
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in sensor_names:
        force = env.scene.sensors[name].data.force_matrix_w.torch.norm(dim=-1)  # (N, 1, 1)
        hit |= force.flatten(1).max(dim=1).values > threshold
    return hit
