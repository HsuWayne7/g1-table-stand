"""Evaluate the G1 23-DoF walking skill with fixed velocity commands.

For each command: all envs get it for ``--hold`` s (the first ``--skip`` s are not measured), then the next one.
Reports per command: measured vx / vy / yaw rate (body frame) vs command, left / right foot contact %, flight %,
falls (episode ended early).

    ./isaaclab.sh -p .../scripts/eval_walk.py --headless --policy .../exported/policy.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--hold", type=float, default=6.0)
parser.add_argument("--skip", type=float, default=2.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from humanoid_table import walk_env_cfg as C  # noqa: E402

COMMANDS = [
    ("stand", (0.0, 0.0, 0.0)),
    ("fwd 0.5", (0.5, 0.0, 0.0)),
    ("fwd 1.0", (1.0, 0.0, 0.0)),
    ("fwd 1.5", (1.5, 0.0, 0.0)),
    ("back 0.5", (-0.5, 0.0, 0.0)),
    ("left 0.3", (0.0, 0.3, 0.0)),
    ("right 0.3", (0.0, -0.3, 0.0)),
    ("turn +1", (0.0, 0.0, 1.0)),
    ("turn -1", (0.0, 0.0, -1.0)),
    ("fwd 1.0 + turn 0.5", (1.0, 0.0, 0.5)),
    ("stand again", (0.0, 0.0, 0.0)),
]

cfg = C.G1WalkEnvCfg_PLAY()
cfg.scene.num_envs = args.num_envs
cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
cfg.commands.base_velocity.debug_vis = False
cfg.episode_length_s = 1.0e4
env = ManagerBasedRLEnv(cfg)
cmd = env.command_manager.get_term("base_velocity")
rob = env.scene["robot"]
sensor = env.scene.sensors["contact_forces"]
feet = sensor.find_bodies(C.FEET_LR, preserve_order=True)[0]
pol = torch.jit.load(args.policy, map_location=env.device).eval()
obs, _ = env.reset()
dt = env.step_dt
print(f"==== EVAL WALK {args.policy}\nenvs {args.num_envs}, {args.hold:.0f} s per command, first {args.skip:.0f} s skipped")
print(f"{'command':20s} {'vx':>12s} {'vy':>12s} {'wz':>12s} {'L foot':>7s} {'R foot':>7s} {'flight':>7s} {'falls':>6s}")
with torch.inference_mode():
    for name, c in COMMANDS:
        cmd.is_standing_env[:] = False
        s = torch.zeros(6, device=env.device)
        n = 0
        falls = 0
        for k in range(int(args.hold / dt)):
            cmd.vel_command_b[:] = torch.tensor(c, device=env.device)
            obs, _, term, trunc, _ = env.step(pol(obs["policy"]))
            falls += int(term.sum())
            if k * dt < args.skip:
                continue
            v = rob.data.root_lin_vel_b.torch
            w = rob.data.root_ang_vel_b.torch[:, 2]
            ct = sensor.data.current_contact_time.torch[:, feet] > 0
            s += torch.stack([v[:, 0].mean(), v[:, 1].mean(), w.mean(), ct[:, 0].float().mean(),
                              ct[:, 1].float().mean(), (~ct.any(1)).float().mean()])
            n += 1
        m = (s / max(n, 1)).tolist()
        print(f"{name:20s} {m[0]:+5.2f} ({c[0]:+.1f}) {m[1]:+5.2f} ({c[1]:+.1f}) {m[2]:+5.2f} ({c[2]:+.1f}) "
              f"{100*m[3]:6.0f}% {100*m[4]:6.0f}% {100*m[5]:6.0f}% {falls:6d}")
print("====")
env.close()
app.close()
