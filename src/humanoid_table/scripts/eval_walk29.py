"""Fixed-command test of a 29-DoF walking policy: 64 robots, each command held 6 s (first 2 s not measured).

Prints the measured vx / vy / wz (body frame), the share of time with both feet / one foot on the ground, and falls.

Usage (from /home/wayne/IsaacLab, with OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/home/wayne/humannoid_ws/src):
    ./isaaclab.sh -p /home/wayne/humannoid_ws/src/humanoid_table/scripts/eval_walk29.py --headless \
        --cfg G1Walk29dEnvCfg_PLAY --policy logs/rsl_rl/g1_29_walk/<run>/exported/policy.pt
"""

import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--policy", required=True)
p.add_argument("--cfg", default="G1Walk29EnvCfg_PLAY")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from humanoid_table import walk29_env_cfg as C  # noqa: E402

N = 64
cfg = getattr(C, a.cfg)()
cfg.scene.num_envs = N
cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
cfg.commands.base_velocity.debug_vis = False
cfg.episode_length_s = 1e4
env = ManagerBasedRLEnv(cfg)
cmd = env.command_manager.get_term("base_velocity")
rob = env.scene["robot"]
s = env.scene.sensors["contact_forces"]
feet = [s.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
pol = torch.jit.load(a.policy, map_location=env.device).eval()
SEQ = [
    ("stand", (0, 0, 0)), ("fwd 0.5", (0.5, 0, 0)), ("stop", (0, 0, 0)), ("fwd 1.0", (1.0, 0, 0)), ("stop", (0, 0, 0)),
    ("fwd 1.5", (1.5, 0, 0)), ("stop", (0, 0, 0)), ("back 0.5", (-0.5, 0, 0)), ("stop", (0, 0, 0)),
    ("left 0.3", (0, 0.3, 0)), ("right 0.3", (0, -0.3, 0)), ("stop", (0, 0, 0)),
    ("turn +0.2", (0, 0, 0.2)), ("turn +0.5", (0, 0, 0.5)), ("turn +1.0", (0, 0, 1.0)), ("stop", (0, 0, 0)),
    ("turn -0.5", (0, 0, -0.5)), ("turn -1.0", (0, 0, -1.0)), ("stop", (0, 0, 0)),
    ("fwd 1.0 + turn 0.2", (1.0, 0, 0.2)), ("fwd 1.0 + turn 0.5", (1.0, 0, 0.5)), ("stop", (0, 0, 0)),
]
obs, _ = env.reset()
dt = env.step_dt
print(f"EV {'command':20s} {'vx':>6s} {'vy':>6s} {'wz':>6s}  bothfeet  onefoot  falls(first 2s/all)")
with torch.inference_mode():
    for name, c in SEQ:
        acc = torch.zeros(5, device=env.device)
        n = f2 = fa = 0
        for k in range(int(6 / dt)):
            cmd.is_standing_env[:] = False
            cmd.vel_command_b[:] = torch.tensor(c, device=env.device, dtype=torch.float)
            obs, _, term, _, _ = env.step(pol(obs["policy"]))
            fa += int(term.sum())
            f2 += int(term.sum()) if k * dt < 2 else 0
            if k * dt >= 2:
                ct = s.data.current_contact_time.torch[:, feet] > 0
                acc += torch.stack([
                    rob.data.root_lin_vel_b.torch[:, 0].mean(), rob.data.root_lin_vel_b.torch[:, 1].mean(),
                    rob.data.root_ang_vel_b.torch[:, 2].mean(), ct.all(1).float().mean(), (ct.sum(1) == 1).float().mean(),
                ])
                n += 1
        m = (acc / n).tolist()
        print(f"EV {name:20s} {m[0]:+6.2f} {m[1]:+6.2f} {m[2]:+6.2f}   {m[3]*100:5.0f}%   {m[4]*100:5.0f}%   {f2}/{fa}")
env.close()
app.close()
