from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .goal import goal_errors

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg


class StartRadiusCurriculum(ManagerTermBase):
    """Grow the start distance (and tighten the precision reward) when the robot reaches the goal often enough.

    Every ``num_envs`` finished episodes, the success rate is checked. An episode counts as a success if it ran
    until time-out (no fall / table hit) and ended within ``success_dist`` of the stand point. If the rate is above
    ``promote_rate``, the max start radius grows by ``radius_step`` (up to ``radius_max``). The precision reward's
    ``std`` is interpolated from ``std_start`` to ``std_end`` as the radius grows.

    Runs before the reset events, so the robot state here is still the end-of-episode state.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._radius_min, self._radius = p["radius_start"]
        self._count = 0
        self._successes = 0
        self._last_rate = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        event_term: str,
        reward_term: str,
        command_name: str,
        radius_start: tuple[float, float],
        radius_step: float,
        radius_max: float,
        success_dist: float,
        promote_rate: float,
        std_start: float,
        std_end: float,
    ) -> dict[str, float]:
        if len(env_ids) > 0:
            _, dist, _ = goal_errors(env, command_name)
            ok = env.termination_manager.time_outs[env_ids] & (dist[env_ids] < success_dist)
            self._successes += int(ok.sum().item())
            self._count += len(env_ids)

        if self._count >= env.num_envs:
            self._last_rate = self._successes / self._count
            if self._last_rate > promote_rate and self._radius < radius_max:
                self._radius = min(self._radius + radius_step, radius_max)
                ev = env.event_manager.get_term_cfg(event_term)
                ev.params["radius_range"] = (self._radius_min, self._radius)
                env.event_manager.set_term_cfg(event_term, ev)

                frac = (self._radius - radius_start[1]) / max(radius_max - radius_start[1], 1e-6)
                rw = env.reward_manager.get_term_cfg(reward_term)
                rw.params["std"] = std_start + frac * (std_end - std_start)
                env.reward_manager.set_term_cfg(reward_term, rw)
            self._count = 0
            self._successes = 0

        return {"max_start_radius": self._radius, "success_rate": self._last_rate}
