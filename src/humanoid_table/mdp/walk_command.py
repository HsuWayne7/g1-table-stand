"""GaitVelocityCommand: UniformVelocityCommand + a gait clock (see walk.py). Kept apart from walk.py because
importing velocity_command loads USD / Kit; the cfg refers to this class by string so it is imported only after the
app has started."""

from __future__ import annotations

import torch
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand


class GaitVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand + a gait clock that runs only while the command asks for motion."""

    cfg: GaitVelocityCommandCfg

    def __init__(self, cfg: GaitVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)
        self.metrics["moving_cmd"] = torch.zeros(self.num_envs, device=self.device)

    def moving(self) -> torch.Tensor:
        """(N,) bool: the command asks for motion (clock running)."""
        c = self.vel_command_b
        return (torch.linalg.norm(c[:, :2], dim=1) > self.cfg.move_lin_threshold) | (
            c[:, 2].abs() > self.cfg.move_ang_threshold
        )

    def gait_stance(self) -> torch.Tensor:
        """(N, 2) bool: left / right foot should be on the ground now."""
        legs = torch.stack([self.gait_phase, (self.gait_phase + 0.5) % 1.0], dim=1)
        return legs < self.cfg.stance_frac

    def _update_command(self):
        super()._update_command()
        mv = self.moving()
        self.gait_phase = torch.where(
            mv, (self.gait_phase + self._env.step_dt / self.cfg.gait_period) % 1.0, torch.zeros_like(self.gait_phase)
        )

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["moving_cmd"] = self.moving().float()
