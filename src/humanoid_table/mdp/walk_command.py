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
        self.target_b = torch.zeros(self.num_envs, 3, device=self.device)
        """Sampled command; with max_lin_rate / max_ang_rate > 0 the command moves toward it gradually."""
        self.stand_mode = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        """balance_first: True once a robot with a zero command has slowed down (stand rewards on, clock off)."""
        self.metrics["stand_mode"] = torch.zeros(self.num_envs, device=self.device)
        self._win = max(1, int(round(self.cfg.settle_window / env.step_dt)))
        self._vel_hist = torch.zeros(self.num_envs, self._win, 3, device=self.device)
        self._vel_i = 0

    def _slew(self) -> bool:
        return self.cfg.max_lin_rate > 0.0 or self.cfg.max_ang_rate > 0.0

    def reset(self, env_ids=None):
        self.stand_mode[slice(None) if env_ids is None else env_ids] = True  # a new episode starts at rest
        self._vel_hist[slice(None) if env_ids is None else env_ids] = 0.0
        if self._slew():  # a new episode starts at rest: the command ramps up from zero
            self.vel_command_b[slice(None) if env_ids is None else env_ids] = 0.0
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        current = self.vel_command_b[env_ids].clone()
        super()._resample_command(env_ids)
        if self.cfg.rel_turn_envs > 0.0:
            n = len(env_ids)
            turn = torch.rand(n, device=self.device) < self.cfg.rel_turn_envs
            hi = max(abs(self.cfg.ranges.ang_vel_z[0]), abs(self.cfg.ranges.ang_vel_z[1]))
            lo = min(self.cfg.move_ang_threshold, hi)
            mag = lo + (hi - lo) * torch.rand(n, device=self.device)
            sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            cmd = self.vel_command_b[env_ids]
            cmd[turn, 0] = 0.0
            cmd[turn, 1] = 0.0
            cmd[turn, 2] = (mag * sign)[turn]
            self.vel_command_b[env_ids] = cmd
            self.is_standing_env[env_ids] = self.is_standing_env[env_ids] & ~turn
        self.target_b[env_ids] = self.vel_command_b[env_ids]
        if self._slew():
            self.vel_command_b[env_ids] = current

    def moving(self) -> torch.Tensor:
        """(N,) bool: walking (clock running, gait rewards on, stand rewards off). Normally: the command asks for
        motion. With balance_first: not yet in stand mode (see _update_stand_mode)."""
        if self.cfg.balance_first:
            return ~self.stand_mode
        return self.cmd_moving()

    def cmd_moving(self) -> torch.Tensor:
        """(N,) bool: the command asks for motion."""
        c = self.vel_command_b
        return (torch.linalg.norm(c[:, :2], dim=1) > self.cfg.move_lin_threshold) | (
            c[:, 2].abs() > self.cfg.move_ang_threshold
        )

    def gait_stance(self) -> torch.Tensor:
        """(N, 2) bool: left / right foot should be on the ground now."""
        legs = torch.stack([self.gait_phase, (self.gait_phase + 0.5) % 1.0], dim=1)
        return legs < self.cfg.stance_frac

    def _update_stand_mode(self):
        now = torch.cat([self.robot.data.root_lin_vel_b.torch[:, :2], self.robot.data.root_ang_vel_b.torch[:, 2:3]], 1)
        self._vel_hist[:, self._vel_i] = now
        self._vel_i = (self._vel_i + 1) % self._win
        mean = self._vel_hist.mean(dim=1)  # window mean (instantaneous when the window is one step)
        v = torch.linalg.norm(mean[:, :2], dim=1)
        w = mean[:, 2].abs()
        slow = (v < self.cfg.settle_lin) & (w < self.cfg.settle_ang)
        fast = (v > 2.0 * self.cfg.settle_lin) | (w > 2.0 * self.cfg.settle_ang)
        cmd_mv = self.cmd_moving()
        self.stand_mode = ~cmd_mv & (slow | (self.stand_mode & ~fast))

    def _update_command(self):
        self._update_command_inner()
        if self.cfg.balance_first:
            self._update_stand_mode()
        mv = self.moving()
        self.gait_phase = torch.where(
            mv, (self.gait_phase + self._env.step_dt / self.cfg.gait_period) % 1.0, torch.zeros_like(self.gait_phase)
        )

    def _update_command_inner(self):
        if self._slew():
            tgt = self.target_b.clone()
            tgt[self.is_standing_env] = 0.0
            dt = self._env.step_dt
            for sl, rate in ((slice(0, 2), self.cfg.max_lin_rate), (slice(2, 3), self.cfg.max_ang_rate)):
                d = tgt[:, sl] - self.vel_command_b[:, sl]
                if rate > 0.0:
                    d = d.clamp(-rate * dt, rate * dt)
                self.vel_command_b[:, sl] += d
        else:
            super()._update_command()

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["moving_cmd"] = self.cmd_moving().float()
        self.metrics["stand_mode"] = self.stand_mode.float()


class TurnVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand + a share of turn-in-place commands (see TurnVelocityCommandCfg)."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        turn = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.rel_turn_envs]
        if len(turn) == 0:
            return
        hi = self.cfg.ranges.ang_vel_z[1]
        mag = torch.empty(len(turn), device=self.device).uniform_(self.cfg.min_turn, hi)
        sign = torch.where(torch.rand(len(turn), device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[turn, 0] = 0.0
        self.vel_command_b[turn, 1] = 0.0
        self.vel_command_b[turn, 2] = mag * sign
        self.is_standing_env[turn] = False
