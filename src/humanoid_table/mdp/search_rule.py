"""Hand-written search rule for the two-layer ball task (stage 2).

If the ball is not in the camera view (and was not seen in the last ``memory_s`` seconds), replace the upper
policy's command by "turn right in place" until the ball is near the middle of the image (``stop_center``). While waiting after a touch
(ball hidden) the policy's command is kept.

"In view" is checked with the true ball position (sim only): the ball center projects inside the depth image
and is between ``min_depth`` and ``max_depth`` in front of the camera. On the real robot a ball detector on the
depth image would replace ``ball_in_view``.
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils


def ball_in_view(env, camera_name: str = "depth_camera", command_name: str = "ball",
                 min_depth: float = 0.3, max_depth: float = 6.0, center: float = 1.0) -> torch.Tensor:
    """(N,) bool: the ball center projects inside the camera image (horizontally within the middle ``center``
    fraction of the image width)."""
    cam = env.scene.sensors[camera_name]
    ball = env.command_manager.get_term(command_name)
    pos = cam.data.pos_w
    quat = cam.data.quat_w_world
    pos = pos.torch if hasattr(pos, "torch") else pos
    quat = quat.torch if hasattr(quat, "torch") else quat
    p = math_utils.quat_apply_inverse(quat, ball.ball_pos_w - pos)  # world convention: x forward, y left, z up
    K = cam.data.intrinsic_matrices
    K = K.torch if hasattr(K, "torch") else K
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    x = p[:, 0].clamp(min=1e-3)
    u = cx - fx * p[:, 1] / x
    v = cy - fy * p[:, 2] / x
    h, w = cam.image_shape
    inside_u = (u - w / 2).abs() < center * w / 2
    return (p[:, 0] > min_depth) & (p[:, 0] < max_depth) & inside_u & (v >= 0) & (v < h)


class SearchTurnRule:
    """Wraps the upper policy's action: turn right in place while the ball is out of view."""

    def __init__(self, env, wz: float = -1.0, memory_s: float = 1.0, stop_center: float = 0.3,
                 boost_vx: float | None = None, boost_dist: float = 1.5,
                 camera_name: str = "depth_camera",
                 command_name: str = "ball", action_name: str = "walk", mid_half=None):
        self.env = env
        self.camera_name, self.command_name = camera_name, command_name
        if mid_half is None:
            term = env.action_manager.get_term(action_name)
            mid_half = (term._mid, term._half)
        mid, half = mid_half
        cmd = torch.tensor([0.0, 0.0, wz], device=env.device)
        self.turn_action = ((cmd - mid) / half).clamp(-1.0, 1.0)  # action that gives (0, 0, wz)
        self.stop_center = stop_center  # stop turning when the ball is in the middle this fraction of the width
        # optional speed rule: ball near the middle and farther than boost_dist (m, ground) -> forward speed boost_vx
        self.boost_vx, self.boost_dist = boost_vx, boost_dist
        if boost_vx is not None:
            self.boost_a = float(((boost_vx - mid[0]) / half[0]).clamp(-1.0, 1.0))
        self.boosting = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.memory_steps = max(int(round(memory_s / env.step_dt)), 0)
        self.since_seen = torch.full((env.num_envs,), 10**6, dtype=torch.long, device=env.device)
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.prev_serial = env.command_manager.get_term(command_name).ball_serial.clone()

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        ball = self.env.command_manager.get_term(self.command_name)
        seen = ball_in_view(self.env, self.camera_name, self.command_name)
        self.since_seen = torch.where(seen, torch.zeros_like(self.since_seen), self.since_seen + 1)
        # a new ball that is not in view: start turning at once (the 1 s memory is only for a ball seen before)
        new = ball.ball_serial != self.prev_serial
        self.since_seen[new & ~seen] = 10**6
        self.prev_serial = ball.ball_serial.clone()
        # fresh episodes (just reset) start as "not seen recently" unless the ball is in view
        self.since_seen[self.env.episode_length_buf == 0] = torch.where(
            seen, 0, 10**6)[self.env.episode_length_buf == 0]
        centered = ball_in_view(self.env, self.camera_name, self.command_name, center=self.stop_center)
        # start turning when the ball was out of view for memory_s; keep turning until it is near the middle
        start = self.since_seen > self.memory_steps
        self.active = (start | (self.active & ~centered)) & ~ball.waiting
        out = actions.clone()
        out[self.active] = self.turn_action
        if self.boost_vx is not None:
            self.boosting = ~self.active & ~ball.waiting & centered & (ball.ball_xy_dist() > self.boost_dist)
            out[self.boosting, 0] = self.boost_a
        return out


# ---------------------------------------------------------------------------------------------------------------
# The same rule inside the env (training and play): the upper policy's command is replaced while searching.
# ---------------------------------------------------------------------------------------------------------------
from isaaclab.utils.configclass import configclass  # noqa: E402

from .walker_action import WalkerCommandAction, WalkerCommandActionCfg  # noqa: E402


class WalkerSearchAction(WalkerCommandAction):
    """WalkerCommandAction + search rule: ball out of view -> turn in place at ``search_wz`` until it is near the
    middle of the image. ``raw_actions`` is the action actually used (the rule's while searching), so observe it with
    ``mdp.last_action(action_name="walk")``; ``rule_active`` marks the envs whose command was replaced this step."""

    cfg: WalkerSearchActionCfg

    def __init__(self, cfg: WalkerSearchActionCfg, env):
        super().__init__(cfg, env)
        self._rule = None
        self.rule_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        if self._rule is None:
            c = self.cfg
            self._rule = SearchTurnRule(self._env, wz=c.search_wz, memory_s=c.memory_s, stop_center=c.stop_center,
                                        camera_name=c.camera_name, command_name=c.command_name,
                                        mid_half=(self._mid, self._half))
        out = self._rule(actions)
        self.rule_active[:] = self._rule.active
        super().process_actions(out)  # raw_actions = the command actually sent (rule or policy)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if self._rule is not None:
            ids = slice(None) if env_ids is None else env_ids
            self._rule.since_seen[ids] = 10**6
            self._rule.active[ids] = False
            self.rule_active[ids] = False


@configclass
class WalkerSearchActionCfg(WalkerCommandActionCfg):
    class_type: type = WalkerSearchAction
    search_wz: float = -1.0
    """Turn rate while searching (rad/s, negative = right)."""
    stop_center: float = 0.3
    memory_s: float = 1.0
    camera_name: str = "depth_camera"
    command_name: str = "ball"


def ball_seeking(env, command_name: str = "ball") -> torch.Tensor:
    """1 while a ball is out there to be touched (not waiting after a touch, not all done): a time penalty."""
    t = env.command_manager.get_term(command_name)
    return (~t.waiting & ~t.all_done).float()
