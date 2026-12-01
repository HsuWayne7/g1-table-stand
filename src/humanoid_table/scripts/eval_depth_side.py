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
parser.add_argument("--cfg", default=None, help="Env cfg class name in table_stand_depth_env_cfg (overrides --cube_cm)")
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
OUTCOMES = ["ok", "back", "side", "front", "table", "pillar", "fell"]

configs = [(di, d, h) for di in DIRS for d in DISTS for h in HEADINGS]
N = len(configs) * args_cli.reps

cfg_name = args_cli.cfg or f"TableStandDepthCubeBack{args_cli.cube_cm:02d}EnvCfg_PLAY"
cfg = getattr(depth_cfgs, cfg_name)()  # observations / scene used by the policy
cfg.scene.num_envs = N
cfg.seed = args_cli.seed
cfg.commands.pose_command.debug_vis = False
env = ManagerBasedRLEnv(cfg)
dev = env.device
robot = env.scene["robot"]
feet_ids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
hip_yaw_ids, _ = robot.find_joints(["left_hip_yaw_joint", "right_hip_yaw_joint"], preserve_order=True)


def hip_yaw_dev():
    """(N, 2) left / right hip yaw minus default (rad)."""
    q = robot.data.joint_pos.torch[:, hip_yaw_ids] - robot.data.default_joint_pos.torch[:, hip_yaw_ids]
    return q


def feet_dx_width():
    """Left-minus-right foot offset in the pelvis yaw frame: (dx forward, width sideways). Default pose: 0, 0.236."""
    p = robot.data.body_link_pos_w.torch[:, feet_ids] - robot.data.root_pos_w.torch[:, None, :]
    q = math_utils.yaw_quat(robot.data.root_link_quat_w.torch)
    p_l = math_utils.quat_apply_inverse(q, p[:, 0])
    p_r = math_utils.quat_apply_inverse(q, p[:, 1])
    return p_l[:, 0] - p_r[:, 0], p_l[:, 1] - p_r[:, 1]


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
# pillar tasks: re-place the pillars around the fixed starts (the reset event placed them around random starts)
HAS_PILLARS = "pillar_params" in cfg.events.reset_base.params
if HAS_PILLARS:
    from humanoid_table.mdp.events import place_pillars

    place_pillars(env, ids, pos[:, :2] - env.scene.env_origins[:, :2], **cfg.events.reset_base.params["pillar_params"])
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=0.0)
    pillar_xy = torch.stack(
        [env.scene[n].data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2] for n in ("pillar1", "pillar2")], 1
    )  # (N, 2, 2)
obs = env.observation_manager.compute()

policy = torch.jit.load(args_cli.policy, map_location=dev).eval()
if hasattr(policy, "reset"):
    policy.reset()

done = torch.zeros(N, dtype=torch.bool, device=dev)
final_xy = torch.zeros(N, 2, device=dev)
final_d = torch.zeros(N, device=dev)
final_path = torch.zeros(N, device=dev)
final_speed = torch.zeros(N, device=dev)
final_dx = torch.zeros(N, device=dev)
final_w = torch.zeros(N, device=dev)
final_hip = torch.zeros(N, 2, device=dev)
walk_hip_abs = torch.zeros(N, 2, device=dev)  # sum of |hip yaw| while walking (> 0.2 m/s)
walk_steps = torch.zeros(N, device=dev)
# standing near the stand point (d < 0.3 m, speed < 0.1 m/s): feet offset over the whole standing time
stand_steps = torch.zeros(N, device=dev)
stand_right_ahead = torch.zeros(N, device=dev)  # steps with right foot > 3 cm ahead
stand_dx_sum = torch.zeros(N, device=dev)
arrive_step = torch.full((N,), -1.0, device=dev)
# route around the table: unwrapped angle swept around the table center (+ = counter-clockwise seen from above)
TC = torch.tensor([1.5, 0.0], device=dev)
start_xy = torch.stack([torch.tensor(xs, device=dev), torch.tensor(ys, device=dev)], 1)
prev_ang = torch.atan2(start_xy[:, 1] - TC[1], start_xy[:, 0] - TC[0])
start_ang = prev_ang.clone()
swept = torch.zeros(N, device=dev)
# foot landing: lead of the landing foot over the other foot (pelvis yaw frame), while walking forward
csens = env.scene.sensors["contact_forces"]
c_feet, _ = csens.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
land_lead = {0: [], 1: []}  # 0 = left foot landed, 1 = right foot landed
# table zone (within 0.55 m of the table edge): time / distance from first entering it to the stand point
ring_step = torch.full((N,), -1.0, device=dev)
reach_step = torch.full((N,), -1.0, device=dev)
ring_travel = torch.zeros(N, device=dev)
prev_xy = start_xy.clone()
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
        fdx, fw = feet_dx_width()
        final_dx[live] = fdx[live]
        final_w[live] = fw[live]
        hy = hip_yaw_dev()
        final_hip[live] = hy[live]
        walking_now = live & (robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1) > 0.2)
        walk_hip_abs[walking_now] += hy[walking_now].abs()
        walk_steps[walking_now] += 1
        rel = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2] - TC
        ang = torch.atan2(rel[:, 1], rel[:, 0])
        dang = torch.atan2(torch.sin(ang - prev_ang), torch.cos(ang - prev_ang))
        swept[live] += dang[live]
        prev_ang = ang
        spd = robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1)
        standing_now = live & (d < 0.3) & (spd < 0.1)
        stand_steps[standing_now] += 1
        stand_right_ahead[standing_now & (fdx < -0.03)] += 1
        stand_dx_sum[standing_now] += fdx[standing_now]
        first = standing_now & (arrive_step < 0)
        arrive_step[first] = step
        # foot landing
        fc = csens.compute_first_contact(env.step_dt).torch[:, c_feet].bool()
        vb = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_lin_vel_w.torch)
        fwd = live & (vb[:, 0] > 0.3) & (vb[:, 1].abs() < vb[:, 0])
        for k, sign in ((0, 1.0), (1, -1.0)):
            m = fc[:, k] & fwd
            if m.any():
                land_lead[k] += (sign * fdx[m]).tolist()
        # table zone timing
        u = (rel[:, 0].abs() - 0.4).clamp(min=0.0)
        v = (rel[:, 1].abs() - 0.6).clamp(min=0.0)
        in_zone = live & (torch.sqrt(u * u + v * v) < 0.55)
        ring_step[in_zone & (ring_step < 0)] = step
        xy_now = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
        moving_in = live & (ring_step >= 0) & (reach_step < 0)
        ring_travel[moving_in] += (xy_now - prev_xy).norm(dim=1)[moving_in]
        prev_xy = xy_now
        reach_step[live & (d < 0.3) & (reach_step < 0)] = step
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
        # table or pillar: whichever surface was closer at the last step before the contact ended the episode
        kind = "table"
        if HAS_PILLARS:
            dp = ((pillar_xy[i].cpu() - final_xy[i].cpu()).norm(dim=1) - 0.10).min()
            du = max(abs(float(fx[i]) - 1.5) - 0.4, 0.0)
            dv = max(abs(float(fy[i])) - 0.6, 0.0)
            if dp < math.hypot(du, dv):
                kind = "pillar"
        outcome.append(kind)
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
print(f"policy: {args_cli.policy}\ncfg: {cfg_name}\ncube: {args_cli.cube_cm} cm\nenvs: {N} ({args_cli.reps} per start config), episode {cfg.episode_length_s:.0f} s")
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
ok_idx = [i for i in range(N) if outcome[i] == "ok"]
if ok_idx:
    dx_ok = final_dx.cpu()[ok_idx] * 100
    w_ok = final_w.cpu()[ok_idx] * 100
    print(f"\nfeet at the end (ok episodes, left minus right, pelvis yaw frame; default dx 0 cm, width 23.6 cm):")
    print(f"  dx mean {dx_ok.mean():+.1f} cm (mean |dx| {dx_ok.abs().mean():.1f} cm; right foot ahead >3 cm: "
          f"{(dx_ok < -3).float().mean()*100:.0f}%, left ahead >3 cm: {(dx_ok > 3).float().mean()*100:.0f}%)")
    print(f"  width mean {w_ok.mean():.1f} cm (mean |width - 23.6| {(w_ok - 23.6).abs().mean():.1f} cm)")
    hip_end = final_hip.cpu()[ok_idx] * 180 / math.pi
    print(f"  hip yaw at the end (deg, minus default): left mean {hip_end[:, 0].mean():+.1f} (|.| {hip_end[:, 0].abs().mean():.1f}), "
          f"right mean {hip_end[:, 1].mean():+.1f} (|.| {hip_end[:, 1].abs().mean():.1f})")
sst = stand_steps.cpu()
hs = sst > 0
if hs.any():
    tot = sst[hs].sum()
    print(f"\nwhile standing at the stand point (d < 0.3 m, speed < 0.1 m/s, all steps; {int(hs.sum())} envs):")
    print(f"  dx mean {stand_dx_sum.cpu()[hs].sum() / tot * 100:+.1f} cm; right foot > 3 cm ahead "
          f"{stand_right_ahead.cpu()[hs].sum() / tot * 100:.0f}% of the standing time")
    arr = arrive_step.cpu()[hs] * env.step_dt
    print(f"  first standing at t = {arr.mean():.1f} s on average (episode {cfg.episode_length_s:.0f} s)")
sw = swept.cpu()
sa = start_ang.cpu()
print("\nroute around the table (side / back starts; + = counter-clockwise seen from above, y to the left):")
for di in ["side", "back"]:
    idx = [i for i in range(N) if configs[cfg_idx[i]][0] == di and outcome[i] == "ok"]
    if not idx:
        continue
    ccw = sum(sw[i] > 0 for i in idx)
    # shorter way: start on the +y side -> counter-clockwise, -y side -> clockwise (back: by the sign of y)
    wrong = sum((sw[i] > 0) != (sa[i] > 0) for i in idx)
    clear = [i for i in idx if abs(ys[i]) > 0.1]
    wrong_clear = sum((sw[i] > 0) != (sa[i] > 0) for i in clear)
    print(f"  {di:5s}: {len(idx)} ok episodes, counter-clockwise {ccw/len(idx)*100:.0f}% / clockwise "
          f"{(len(idx)-ccw)/len(idx)*100:.0f}%; went the longer way {wrong/len(idx)*100:.0f}%"
          + (f" (|start y| > 0.1 m: {wrong_clear}/{len(clear)})" if di == "back" else ""))
print("\nfoot landing while walking forward (lead = landing foot ahead of the other foot, pelvis yaw frame):")
for k, name in ((0, "left "), (1, "right")):
    L = torch.tensor(land_lead[k])
    if len(L):
        print(f"  {name} lands: n {len(L)}, lead mean {L.mean()*100:+.1f} cm, median {L.median()*100:+.1f} cm, "
              f"not ahead of the other foot (< 0 cm) {(L < 0).float().mean()*100:.0f}%, < 5 cm {(L < 0.05).float().mean()*100:.0f}%")
print("\ntable zone (< 0.55 m from the table edge) -> stand point (< 0.3 m), ok side/back starts:")
rs, hs2, rt = ring_step.cpu(), reach_step.cpu(), ring_travel.cpu()
for di in ["side", "back"]:
    for way, lab in ((False, "short way"), (True, "long way ")):
        idx = [i for i in range(N) if configs[cfg_idx[i]][0] == di and outcome[i] == "ok" and rs[i] >= 0
               and hs2[i] > rs[i] and ((sw[i] > 0) != (sa[i] > 0)) == way]
        if di == "back":
            idx = [i for i in idx if abs(ys[i]) > 0.1]
        if not idx:
            continue
        t = torch.tensor([(hs2[i] - rs[i]) * env.step_dt for i in idx])
        dist = torch.tensor([rt[i] for i in idx])
        print(f"  {di:5s} {lab}: n {len(idx)}, time {t.mean():.1f} s (max {t.max():.1f}), distance {dist.mean():.2f} m, "
              f"speed {(dist.sum() / t.sum()):.2f} m/s")
ws = walk_steps.cpu()
has = ws > 0
if has.any():
    hip_walk = (walk_hip_abs.cpu()[has] / ws[has].unsqueeze(1)).mean(0) * 180 / math.pi
    print(f"  hip yaw while walking (mean |.|, deg): left {hip_walk[0]:.1f}, right {hip_walk[1]:.1f}")
print("\noverall: " + "  ".join(f"{o} {outcome.count(o)/N*100:.0f}%" for o in OUTCOMES))
print("=================================================")

env.close()
simulation_app.close()
