"""Evaluate a depth (DepthCube / DepthCubePath) policy from fixed starts: does it end at the front or the back?

Start positions (env frame): 3 directions x 3 distances from the nearest table edge x 4 headings, ``--reps`` each.
  front: (1.1 - d, j)   side: (1.5 + j, +-(0.6 + d))   back: (1.9 + d, j)      j ~ U(-0.3, 0.3)
One episode per env (default 20 s, no noise, no push). Outcome of the first episode of each env:
  ok      : time out and < 0.5 m from the stand point
  back    : ended behind the table (x > 1.9 m)
  side    : ended beside the table (|y| > 0.6 m, 1.1 <= x <= 1.9)
  front   : ended in front of the table but >= 0.5 m from the stand point
  table / fell : terminated by table contact / falling
For timed-out episodes it also prints the remaining around-the-table path length and whether the robot was still
walking (> 0.2 m/s) at the end (= ran out of time) or standing still (= chose to stop there).

Usage (from /home/wayne/IsaacLab, venv active):
  PYTHONPATH=/home/wayne/hunanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES ./isaaclab.sh -p \
      /home/wayne/hunanoid_ws/src/humanoid_table/scripts/eval_depth_side.py --headless --policy .../exported/policy.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True, help="Exported JIT policy.pt of a CNN (depth) policy")
parser.add_argument("--reps", type=int, default=10, help="Episodes per (direction, distance, heading)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cube_cm", type=int, default=5, choices=[5, 10, 20], help="Cube size of the eval scene")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv

from humanoid_table.mdp.goal import goal_errors
from humanoid_table.mdp.path import table_path
from humanoid_table import table_stand_depth_env_cfg as depth_cfgs

DIRS = ["front", "side", "back"]
DISTS = [1.5, 2.5, 3.5]
HEADINGS = [0.0, 90.0, 180.0, 270.0]
OUTCOMES = ["ok", "back", "side", "front", "table", "fell"]

configs = [(di, d, h) for di in DIRS for d in DISTS for h in HEADINGS]
N = len(configs) * args_cli.reps

cfg = getattr(depth_cfgs, f"TableStandDepthCubeBack{args_cli.cube_cm:02d}EnvCfg_PLAY")()  # same as DepthCubePath
cfg.scene.num_envs = N
cfg.seed = args_cli.seed
cfg.commands.pose_command.debug_vis = False
env = ManagerBasedRLEnv(cfg)
dev = env.device
robot = env.scene["robot"]

# ---- fixed start poses
g = torch.Generator().manual_seed(args_cli.seed)
xs, ys, yaws, cfg_idx = [], [], [], []
for r in range(args_cli.reps):
    for k, (di, d, h) in enumerate(configs):
        j = float(torch.rand(1, generator=g)) * 0.6 - 0.3
        if di == "front":
            x, y = 1.1 - d, j
        elif di == "back":
            x, y = 1.9 + d, j
        else:
            x, y = 1.5 + j, (0.6 + d) * (1 if r % 2 == 0 else -1)
        xs.append(x); ys.append(y); yaws.append(math.radians(h)); cfg_idx.append(k)
cfg_idx = torch.tensor(cfg_idx)

obs, _ = env.reset()
ids = torch.arange(N, device=dev)
z0 = robot.data.root_pos_w.torch[:, 2].clone()
pos = torch.stack([torch.tensor(xs, device=dev), torch.tensor(ys, device=dev), torch.zeros(N, device=dev)], 1)
pos = pos + env.scene.env_origins
pos[:, 2] = z0
zero = torch.zeros(N, device=dev)
quat = math_utils.quat_from_euler_xyz(zero, zero, torch.tensor(yaws, device=dev))
robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], 1), env_ids=ids)
robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)
env.scene.write_data_to_sim()
env.sim.forward()
env.scene.update(dt=0.0)
obs = env.observation_manager.compute()

policy = torch.jit.load(args_cli.policy, map_location=dev).eval()
if hasattr(policy, "reset"):
    policy.reset()

done = torch.zeros(N, dtype=torch.bool, device=dev)
final_xy = torch.zeros(N, 2, device=dev)
final_d = torch.zeros(N, device=dev)
final_path = torch.zeros(N, device=dev)
final_speed = torch.zeros(N, device=dev)
reason = ["running"] * N

with torch.inference_mode():
    for step in range(int(cfg.episode_length_s / env.step_dt) + 5):
        _, d, _ = goal_errors(env, "pose_command")
        path_d, _, _, _ = table_path(env, "pose_command")
        live = ~done
        final_xy[live] = (robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2])[live]
        final_d[live] = d[live]
        final_path[live] = path_d[live]
        final_speed[live] = robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1)[live]
        act = policy(obs["student"], [obs["depth"]])
        obs, _, term, trunc, _ = env.step(act)
        new = (term | trunc) & ~done
        for name in ["time_out", "table_contact", "torso_contact", "fell"]:
            hit = env.termination_manager.get_term(name) & new
            for i in hit.nonzero().flatten().tolist():
                if reason[i] == "running":
                    reason[i] = name
        done |= new
        if done.all():
            break

fx, fy = final_xy[:, 0].cpu(), final_xy[:, 1].cpu()
fd, fp, fs = final_d.cpu(), final_path.cpu(), final_speed.cpu()
outcome = []
for i in range(N):
    if reason[i] in ("table_contact", "torso_contact"):
        outcome.append("table")
    elif reason[i] == "fell":
        outcome.append("fell")
    elif fd[i] < 0.5:
        outcome.append("ok")
    elif fx[i] > 1.9:
        outcome.append("back")
    elif fy[i].abs() > 0.6 and fx[i] >= 1.1:
        outcome.append("side")
    else:
        outcome.append("front")

print("\n================ EVAL DEPTH SIDE ================")
print(f"policy: {args_cli.policy}\ncube: {args_cli.cube_cm} cm\nenvs: {N} ({args_cli.reps} per start config), episode {cfg.episode_length_s:.0f} s")
hdr = "start            n   " + "  ".join(f"{o:>5s}" for o in OUTCOMES) + "   | timed-out & not ok: walking / standing, mean path left"
print(hdr)
for di in DIRS:
    for d in DISTS:
        m = torch.tensor([configs[k][0] == di and configs[k][1] == d for k in cfg_idx.tolist()])
        idx = m.nonzero().flatten().tolist()
        n = len(idx)
        cnt = {o: sum(outcome[i] == o for i in idx) for o in OUTCOMES}
        miss = [i for i in idx if reason[i] == "time_out" and outcome[i] != "ok"]
        walking = sum(fs[i] > 0.2 for i in miss)
        standing = len(miss) - walking
        path_left = (sum(fp[i] for i in miss) / len(miss)) if miss else float("nan")
        row = f"{di:5s} {d:.1f} m      {n:3d}   " + "  ".join(f"{cnt[o]/n*100:4.0f}%" for o in OUTCOMES)
        print(row + f"   | {walking:3d} / {standing:3d}, {path_left:.2f} m")
print("\nby start heading (all directions/distances):")
for k, h in enumerate(HEADINGS):
    idx = [i for i in range(N) if configs[cfg_idx[i]][2] == h]
    print(f"  {h:5.0f} deg: " + "  ".join(f"{o} {sum(outcome[i] == o for i in idx)/len(idx)*100:.0f}%" for o in OUTCOMES))
print("\noverall: " + "  ".join(f"{o} {outcome.count(o)/N*100:.0f}%" for o in OUTCOMES))
print("=================================================")

env.close()
simulation_app.close()
