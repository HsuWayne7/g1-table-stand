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
                 camera_name: str = "depth_camera",
                 command_name: str = "ball", action_name: str = "walk"):
        self.env = env
        self.camera_name, self.command_name = camera_name, command_name
        term = env.action_manager.get_term(action_name)
        mid, half = term._mid, term._half
        cmd = torch.tensor([0.0, 0.0, wz], device=env.device)
        self.turn_action = ((cmd - mid) / half).clamp(-1.0, 1.0)  # action that gives (0, 0, wz)
        self.stop_center = stop_center  # stop turning when the ball is in the middle this fraction of the width
        self.memory_steps = max(int(round(memory_s / env.step_dt)), 0)
        self.since_seen = torch.full((env.num_envs,), 10**6, dtype=torch.long, device=env.device)
        self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        ball = self.env.command_manager.get_term(self.command_name)
        seen = ball_in_view(self.env, self.camera_name, self.command_name)
        self.since_seen = torch.where(seen, torch.zeros_like(self.since_seen), self.since_seen + 1)
        # fresh episodes (just reset) start as "not seen recently" unless the ball is in view
        self.since_seen[self.env.episode_length_buf == 0] = torch.where(
            seen, 0, 10**6)[self.env.episode_length_buf == 0]
        centered = ball_in_view(self.env, self.camera_name, self.command_name, center=self.stop_center)
        # start turning when the ball was out of view for memory_s; keep turning until it is near the middle
        start = self.since_seen > self.memory_steps
        self.active = (start | (self.active & ~centered)) & ~ball.waiting
        out = actions.clone()
        out[self.active] = self.turn_action
        return out
