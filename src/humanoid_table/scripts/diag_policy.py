"""Diagnose a trained table-stand policy: does it move? does it reach? how does it end? arms? torso tilt?

Runs one episode per env (no noise, no push), start radius 0.5-4 m, then prints stats binned by start distance.
Usage (from /home/wayne/IsaacLab, venv active):
  PYTHONPATH=/home/wayne/hunanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES ./isaaclab.sh -p diag_policy.py --policy .../exported/policy.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", default=None, help="Exported JIT policy.pt")
parser.add_argument("--vision", action="store_true", help="Use the vision task (goal from simulated perception).")
parser.add_argument("--perception_check", action="store_true",
                    help="(with --vision) Stand still 0.6 s and check the perceived goal against the true goal.")
parser.add_argument("--default_pose_height", action="store_true",
                    help="Instead of a policy, hold the default pose (zero action) for 0.4 s and print pelvis height.")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, wrap_to_pi

from humanoid_table.mdp import goal as table_mdp
from humanoid_table.table_stand_env_cfg import TableStandEnvCfg_PLAY
from humanoid_table.table_stand_vision_env_cfg import TableStandVisionEnvCfg_PLAY

cfg = TableStandVisionEnvCfg_PLAY() if args_cli.vision else TableStandEnvCfg_PLAY()
cfg.scene.num_envs = args_cli.num_envs
cfg.seed = args_cli.seed
cfg.events.reset_base.params["radius_range"] = (0.5, 4.0)
cfg.commands.pose_command.debug_vis = False
env = ManagerBasedRLEnv(cfg)
dev = env.device
N = env.num_envs

robot = env.scene["robot"]
from isaaclab.utils.math import yaw_quat


def feet_in_pelvis_frame():
    """(dx, width): left-minus-right foot position in the pelvis yaw frame. dx > 0 = left foot ahead."""
    ids = [robot.find_bodies("left_ankle_roll_link")[0][0], robot.find_bodies("right_ankle_roll_link")[0][0]]
    p = robot.data.body_link_pos_w.torch[:, ids] - robot.data.root_pos_w.torch[:, None, :]
    q = yaw_quat(robot.data.root_link_quat_w.torch)
    pl = quat_apply_inverse(q, p[:, 0])
    pr = quat_apply_inverse(q, p[:, 1])
    return pl[:, 0] - pr[:, 0], pl[:, 1] - pr[:, 1]


if args_cli.perception_check:
    obs, _ = env.reset()
    act = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
    p = env._table_perception
    with torch.inference_mode():
        for k in range(30):  # 0.6 s
            obs, *_ = env.step(act)
            if k in (2, 4, 5, 10, 29):
                pos_b, _, h = table_mdp.goal_errors(env, "pose_command")
                out = p.out
                seen = out[:, 4] > 0.5
                err_xy = (out[:, :2] - pos_b).norm(dim=1)
                err_yaw = torch.rad2deg(wrap_to_pi(out[:, 2] - h)).abs()
                g = obs["policy"]
                print(f"step {k+1:2d}: visible {out[:,3].mean()*100:4.0f}%  seen {seen.float().mean()*100:4.0f}%  "
                      f"| seen envs: goal err xy {err_xy[seen].mean() if seen.any() else float('nan'):.3f} m, "
                      f"yaw {err_yaw[seen].mean() if seen.any() else float('nan'):.1f} deg "
                      f"| unseen envs max |goal obs| {out[~seen, :3].abs().max() if (~seen).any() else 0:.3f} "
                      f"| policy obs dim {g.shape[1]}")
    env.close()
    simulation_app.close()
    raise SystemExit
if args_cli.default_pose_height:
    # zero action = leg PD targets at the default pose; robots stand on the ground until they start tipping (~0.9 s)
    env.reset()
    act = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
    zs = []
    with torch.inference_mode():
        for k in range(20):  # 0.4 s
            env.step(act)
            if k >= 10:
                zs.append(robot.data.root_pos_w.torch[:, 2].clone())
    z = torch.stack(zs).mean(0)
    fdx, fw = feet_in_pelvis_frame()
    print(f"\nDEFAULT POSE feet: left-ahead dx {fdx.mean()*100:.1f} cm, width {fw.mean()*100:.1f} cm")
    print(f"\nDEFAULT POSE pelvis height (0.2-0.4 s, zero action): mean {z.mean():.3f} m, min {z.min():.3f}, max {z.max():.3f}")
    env.close()
    simulation_app.close()
    raise SystemExit
policy = torch.jit.load(args_cli.policy, map_location=dev).eval()

robot = env.scene["robot"]
arm_ids = robot.find_joints([".*_shoulder_.*_joint", ".*_elbow_.*_joint"])[0]
arm_ids = torch.tensor(arm_ids, device=dev)
torso_id = robot.find_bodies("torso_link")[0][0]
g_w = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(N, 3)
x_w = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(N, 3)
foot_ids = [robot.find_bodies("left_ankle_roll_link")[0][0], robot.find_bodies("right_ankle_roll_link")[0][0]]
knee_ids = robot.find_joints(".*_knee_joint")[0]
hip_yaw_ids = [robot.find_joints("left_hip_yaw_joint")[0][0], robot.find_joints("right_hip_yaw_joint")[0][0]]


def toe_in_deg():
    """Foot yaw relative to pelvis yaw, sign flipped so that + = toes pointing inward, for (left, right)."""
    root_yaw = robot.data.heading_w.torch
    out = []
    for k, sign in zip(foot_ids, (-1.0, 1.0)):
        fwd = quat_apply(robot.data.body_link_quat_w.torch[:, k], x_w)
        rel = wrap_to_pi(torch.atan2(fwd[:, 1], fwd[:, 0]) - root_yaw)
        out.append(torch.rad2deg(sign * rel))
    return torch.stack(out, dim=1)

obs, _ = env.reset()
_, d0, _ = table_mdp.goal_errors(env, "pose_command")
start_d = d0.clone()
start_xy = robot.data.root_pos_w.torch[:, :2].clone()

done = torch.zeros(N, dtype=torch.bool, device=dev)
final_d = torch.zeros(N, device=dev)
final_head = torch.zeros(N, device=dev)
moved = torch.zeros(N, device=dev)
min_d = start_d.clone()
reason = ["running"] * N
arm_dev = torch.zeros(N, device=dev)
tilt_sum = torch.zeros(N, device=dev)
tilt_n = torch.zeros(N, device=dev)
toe_sum = torch.zeros(N, 2, device=dev)
toe_walk_sum = torch.zeros(N, 2, device=dev)
walk_n = torch.zeros(N, device=dev)
hipyaw_sum = torch.zeros(N, 2, device=dev)
pose_stats = {k: [] for k in ("z_walk", "z_stand", "knee_walk", "knee_stand", "dx_stand", "w_stand")}
toe_at_reset = None
fs_rec = torch.full((N,), float("nan"), device=dev)
term_names = ["time_out", "table_contact", "torso_contact", "fell"]

with torch.inference_mode():
    for step in range(int(cfg.episode_length_s / env.step_dt) + 5):
        # state before the step (last valid state of an episode that ends this step)
        _, d, h = table_mdp.goal_errors(env, "pose_command")
        xy = robot.data.root_pos_w.torch[:, :2]
        live = ~done
        final_d[live] = d[live]
        final_head[live] = h[live].abs()
        moved[live] = (xy - start_xy).norm(dim=1)[live]
        min_d[live] = torch.minimum(min_d, d)[live]
        jp = robot.data.joint_pos.torch[:, arm_ids] - robot.data.default_joint_pos.torch[:, arm_ids]
        arm_dev[live] = torch.maximum(arm_dev, jp.abs().max(dim=1).values)[live]
        g_b = quat_apply_inverse(robot.data.body_link_quat_w.torch[:, torso_id], g_w)
        tilt = torch.rad2deg(torch.acos((-g_b[:, 2]).clamp(-1, 1)))
        tilt_sum[live] += tilt[live]
        tilt_n[live] += 1
        toe = toe_in_deg()
        if toe_at_reset is None:
            toe_at_reset = toe.mean(dim=0).cpu()
        toe_sum[live] += toe[live]
        walking = live & (robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1) > 0.2)
        toe_walk_sum[walking] += toe[walking]
        walk_n[walking] += 1
        hipyaw_sum[live] += torch.rad2deg(robot.data.joint_pos.torch[:, hip_yaw_ids])[live]
        standing = live & (robot.data.root_lin_vel_w.torch[:, :2].norm(dim=1) < 0.1)
        z = robot.data.root_pos_w.torch[:, 2]
        knee = torch.rad2deg(robot.data.joint_pos.torch[:, knee_ids]).mean(dim=1)
        pose_stats["z_walk"].append(z[walking]); pose_stats["z_stand"].append(z[standing])
        pose_stats["knee_walk"].append(knee[walking]); pose_stats["knee_stand"].append(knee[standing])
        fdx, fw = feet_in_pelvis_frame()
        pose_stats["dx_stand"].append(fdx[standing]); pose_stats["w_stand"].append(fw[standing])

        if args_cli.vision:  # copy before the step: finished envs are reset (and cleared) inside env.step
            fs_rec[live] = env._table_perception.first_seen_t[live]
        act = policy(obs["policy"])
        obs, _, term, trunc, _ = env.step(act)
        new = (term | trunc) & ~done
        for name in term_names:
            hit = env.termination_manager.get_term(name) & new
            for i in hit.nonzero().flatten().tolist():
                if reason[i] == "running":
                    reason[i] = name
        done |= new
        if done.all():
            break

sd, fd, mv, md, fh, ad = (t.cpu() for t in (start_d, final_d, moved, min_d, final_head, arm_dev))
tl = (tilt_sum / tilt_n.clamp(min=1)).cpu()
bins = [(0.5, 1.5), (1.5, 2.5), (2.5, 4.01)]
print("\n================ DIAG RESULTS ================")
print(f"policy: {args_cli.policy}\nenvs: {N}, one episode each, start radius 0.5-4 m, no noise/push")
for lo, hi in bins:
    m = (sd >= lo) & (sd < hi)
    n = int(m.sum())
    if n == 0:
        continue
    idx = m.nonzero().flatten().tolist()
    r = [reason[i] for i in idx]
    print(f"\n-- start {lo:.1f}-{hi:.1f} m  (n={n})")
    print(f"  mean start dist      : {sd[m].mean():.2f} m")
    print(f"  mean moved (root xy) : {mv[m].mean():.2f} m   | moved < 0.2 m: {(mv[m] < 0.2).float().mean()*100:.0f}%")
    print(f"  mean closest dist    : {md[m].mean():.2f} m")
    print(f"  mean final dist      : {fd[m].mean():.2f} m")
    print(f"  final < 0.5 m        : {(fd[m] < 0.5).float().mean()*100:.0f}%   < 0.3 m: {(fd[m] < 0.3).float().mean()*100:.0f}%")
    ok = torch.tensor([x == "time_out" for x in r]) & (fd[m] < 0.5)
    print(f"  success (timeout & <0.5 m): {ok.float().mean()*100:.0f}%")
    for name in term_names:
        print(f"  end by {name:14s}: {r.count(name)/n*100:.0f}%")
    print(f"  mean |heading err| at end: {fh[m].mean():.2f} rad")
    print(f"  mean torso tilt      : {tl[m].mean():.1f} deg")
all_ok = torch.tensor([x == "time_out" for x in reason]) & (fd < 0.5)
print(f"\nOVERALL success<0.5: {all_ok.float().mean()*100:.0f}%  final<0.3: {(fd < 0.3).float().mean()*100:.0f}%  "
      f"mean final dist {fd.mean():.2f} m")
print(f"torso tilt from vertical (episode mean per env): mean {tl.mean():.1f} deg, max {tl.max():.1f} deg")
toe_m = (toe_sum / tilt_n.clamp(min=1).unsqueeze(1)).cpu()
has_walk = walk_n > 0
toe_w = (toe_walk_sum[has_walk] / walk_n[has_walk].unsqueeze(1)).cpu()
hy = (hipyaw_sum / tilt_n.clamp(min=1).unsqueeze(1)).cpu()
print(f"toe-in (+ = inward) at reset (default pose): L {toe_at_reset[0]:.1f}, R {toe_at_reset[1]:.1f} deg")
print(f"toe-in episode mean   : L {toe_m[:, 0].mean():.1f}, R {toe_m[:, 1].mean():.1f} deg")
print(f"toe-in while walking  : L {toe_w[:, 0].mean():.1f}, R {toe_w[:, 1].mean():.1f} deg  (speed > 0.2 m/s)")
print(f"hip yaw joint mean    : L {hy[:, 0].mean():.1f}, R {hy[:, 1].mean():.1f} deg")
print(f"arm joints max |pos - default| over all envs: mean {ad.mean():.3f} rad, max {ad.max():.3f} rad")
def _pm(k):
    t = torch.cat(pose_stats[k])
    return f"{t.mean().item():.3f}" if t.numel() else "n/a"
knee_default = torch.rad2deg(robot.data.default_joint_pos.torch[0, knee_ids]).mean().item()
print(f"pelvis height (m)     : walking {_pm('z_walk')}, standing {_pm('z_stand')}")
print(f"knee angle (deg)      : walking {_pm('knee_walk')}, standing {_pm('knee_stand')}  (default {knee_default:.1f})")
dxs = torch.cat(pose_stats["dx_stand"]) * 100
ws = torch.cat(pose_stats["w_stand"]) * 100
if dxs.numel():
    print(f"feet while standing   : left-ahead dx mean {dxs.mean():.1f} cm (|dx| {dxs.abs().mean():.1f}), "
          f"left ahead in {(dxs > 3).float().mean()*100:.0f}% / right ahead in {(dxs < -3).float().mean()*100:.0f}% of samples, "
          f"width {ws.mean():.1f} cm")
edges = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0, 99.0]
hist = "  ".join(f"{a:.2f}-{b:.2f}:{int(((fd >= a) & (fd < b)).sum())}" for a, b in zip(edges[:-1], edges[1:]))
print(f"final dist histogram  : {hist}")
if args_cli.vision:
    fs = fs_rec.cpu()
    ok = ~torch.isnan(fs)
    print(f"perception            : saw the table in {ok.float().mean()*100:.0f}% of episodes, "
          f"first seen after {fs[ok].mean():.2f} s (median {fs[ok].median():.2f} s, max {fs[ok].max():.2f} s)")
print("==============================================")

env.close()
simulation_app.close()
