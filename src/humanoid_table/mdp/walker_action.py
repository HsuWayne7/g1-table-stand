"""Two-layer control: the upper policy's action is a velocity command (vx, vy, wz) for a frozen walking policy.

``WalkerCommandAction`` holds the exported (TorchScript) walk29 policy. Every ``walker_decimation`` physics steps
(4 x 5 ms = 50 Hz, as in walk29 training) it rebuilds the walker's observation exactly like
``walk29_env_cfg.Walk29ObservationsCfg.PolicyCfg`` (no noise) and sets the joint position targets
``default + 0.25 * walker_action``. The upper policy runs slower: env decimation = walker_decimation x k.

Walker observation, per term with a 5-step history laid out (history, dim) and oldest first, terms concatenated:
  base_ang_vel * 0.2 (3) | projected_gravity (3) | command (3) | joint_pos - default (29) | joint_vel * 0.05 (29)
  | walker's last raw action (29)                                                                    = 96 x 5 = 480
After a reset the whole history is filled with the first observation (as Isaac Lab's CircularBuffer does).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class WalkerCommandAction(ActionTerm):
    cfg: WalkerCommandActionCfg

    def __init__(self, cfg: WalkerCommandActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.robot = self._asset
        self.walker = torch.jit.load(cfg.policy_path, map_location=dev).eval()
        lo = torch.tensor([cfg.ranges[k][0] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], device=dev)
        hi = torch.tensor([cfg.ranges[k][1] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], device=dev)
        self._mid, self._half = (hi + lo) / 2, (hi - lo) / 2
        self._raw = torch.zeros(n, 3, device=dev)
        self.command = torch.zeros(n, 3, device=dev)
        nj = self.robot.num_joints
        self._nj = nj
        self._walker_act = torch.zeros(n, nj, device=dev)
        self._dims = (3, 3, 3, nj, nj, nj)
        self._hist = [torch.zeros(n, cfg.history, d, device=dev) for d in self._dims]
        self._fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self._k = 0

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self.command

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        self.command[:] = self._mid + self._half * actions.clamp(-1.0, 1.0)
        self._k = 0

    def _walker_obs(self) -> torch.Tensor:
        d = self.robot.data
        terms = (
            d.root_ang_vel_b.torch * 0.2,
            d.projected_gravity_b.torch,
            self.command,
            d.joint_pos.torch - d.default_joint_pos.torch,
            (d.joint_vel.torch - d.default_joint_vel.torch) * 0.05,
            self._walker_act,
        )
        fresh = self._fresh.view(-1, 1, 1)
        for i, x in enumerate(terms):
            h = self._hist[i]
            rolled = torch.roll(h, shifts=-1, dims=1)
            rolled[:, -1] = x
            self._hist[i] = torch.where(fresh, x.unsqueeze(1).expand_as(h), rolled)
        self._fresh[:] = False
        return torch.cat([h.reshape(self.num_envs, -1) for h in self._hist], dim=1)

    def apply_actions(self):
        if self._k % self.cfg.walker_decimation == 0:
            with torch.no_grad():
                self._walker_act = self.walker(self._walker_obs()).clone()
            target = self.robot.data.default_joint_pos.torch + self.cfg.walker_scale * self._walker_act
            self.robot.set_joint_position_target_index(target=target)
        self._k += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.0
        self.command[env_ids] = 0.0
        self._walker_act[env_ids] = 0.0
        self._fresh[env_ids] = True


@configclass
class WalkerCommandActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = WalkerCommandAction
    asset_name: str = "robot"
    policy_path: str = ""
    """Exported TorchScript walking policy (walk29 */exported/policy.pt)."""
    ranges: dict = None
    """{"lin_vel_x": (lo, hi), "lin_vel_y": (lo, hi), "ang_vel_z": (lo, hi)}: action -1..1 maps linearly to lo..hi."""
    walker_decimation: int = 4
    walker_scale: float = 0.25
    history: int = 5
