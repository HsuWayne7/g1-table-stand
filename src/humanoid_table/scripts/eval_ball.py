"""Evaluate a ball-touch policy (BallTouch / BallTouch5): success, speed, falls, search time and gait.

Uses the Play cfg (full ball area: 1-5 m, all around; no push, no obs noise). One episode per env.
Prints:
  * finished balls per episode, rate of episodes with all balls, falls, time-outs
  * time per ball (appear -> finished), split into
      search : appear -> first step the ball is in the camera's horizontal FOV (+-43.5 deg) and < 6 m
      walk   : first in view -> touch (wait versions: the touch counted by the task; else first gap < 3 cm)
      settle : touch -> finished (stand still 0.5 s, or the wait after the touch)
    "appear" is when the ball is placed (ball_serial changes), so the hidden-ball wait is not in "search".
  * gait while moving (> 0.3 m/s, not waiting): left / right foot contact and flight (both feet in the air) %
  * speed while waiting after a touch
  * ball direction at spawn (front +-45 / side / back) vs time per ball
  * walking: mean / max forward speed while walking (> 0.2 m/s), sideways fraction (|v_y| > |v_x|),
    foot landing lead (landing foot ahead of the other, cm; both feet should be similar)
  * standing at the ball: feet front/back offset and width (default 0 / 23.6 cm)

Usage (from /home/wayne/IsaacLab, venv active):
  PYTHONPATH=/home/wayne/hunanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES ./isaaclab.sh -p \
      /home/wayne/hunanoid_ws/src/humanoid_table/scripts/eval_ball.py --headless --policy .../exported/policy.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True, help="Exported JIT policy.pt")
parser.add_argument("--num_envs", type=int, default=200)
parser.add_argument("--balls", type=int, default=5, choices=[1, 5], help="1 = BallTouch, 5 = BallTouch5")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cfg", default=None, help="Env cfg class in --module (default: by --balls, ball1 cfg)")
parser.add_argument("--module", default="ball_touch_env_cfg", help="Cfg module in humanoid_table (e.g. ball29_env_cfg)")
parser.add_argument("--search_turn", type=float, default=None,
                    help="Search rule: ball out of view -> turn in place at this wz (rad/s, -1 = right)")
parser.add_argument("--stop_center", type=float, default=0.3, help="Search rule stops when the ball is in this middle fraction")
parser.add_argument("--boost_vx", type=float, default=None, help="Speed rule: ball centered and > 1.5 m -> this vx")
parser.add_argument("--act_noise", type=float, nargs=3, default=None, help="Gaussian action noise std (as in training)")
parser.add_argument("--half_angle", type=float, default=None, help="Override ball direction range +-deg")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import math

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv

import importlib

cfgs = importlib.import_module(f"humanoid_table.{args_cli.module}")

if args_cli.cfg:
    cfg = getattr(cfgs, args_cli.cfg)()
else:
    cfg = (cfgs.BallTouch5EnvCfg_PLAY if args_cli.balls == 5 else cfgs.BallTouchEnvCfg_PLAY)()
cfg.scene.num_envs = args_cli.num_envs
cfg.seed = args_cli.seed
if args_cli.half_angle is not None:
    cfg.commands.ball.half_angle_deg = args_cli.half_angle
env = ManagerBasedRLEnv(cfg)
N, dev = env.num_envs, env.device
robot = env.scene["robot"]
ball = env.command_manager.get_term("ball")
HALF_FOV = math.radians(87.0 / 2)
feet_ids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
csens = env.scene.sensors["contact_forces"]
c_feet, _ = csens.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)


def feet_dx_width():
    p = robot.data.body_link_pos_w.torch[:, feet_ids] - robot.data.root_pos_w.torch[:, None, :]
    q = math_utils.yaw_quat(robot.data.root_link_quat_w.torch)
    p_l = math_utils.quat_apply_inverse(q, p[:, 0])
    p_r = math_utils.quat_apply_inverse(q, p[:, 1])
    return p_l[:, 0] - p_r[:, 0], p_l[:, 1] - p_r[:, 1]


def ball_angle():
    rel = ball.command
    return torch.atan2(rel[:, 1], rel[:, 0]), rel[:, :2].norm(dim=1)


obs, _ = env.reset()
policy = torch.jit.load(args_cli.policy, map_location=dev).eval()
if hasattr(policy, "reset"):
    policy.reset()
rule = None
if args_cli.search_turn is not None:
    from humanoid_table.mdp.search_rule import SearchTurnRule

    rule = SearchTurnRule(env, wz=args_cli.search_turn, stop_center=args_cli.stop_center, boost_vx=args_cli.boost_vx)
rule_steps = 0
rule_late_d, rule_late_a = [], []  # rule active after the ball was first seen: ball distance / angle

done = torch.zeros(N, dtype=torch.bool, device=dev)
outcome = ["timeout"] * N
balls_final = torch.zeros(N, dtype=torch.long, device=dev)
# per-ball phase timing (current ball)
t_seen = torch.full((N,), -1.0, device=dev)
t_touch = torch.full((N,), -1.0, device=dev)
t_start = torch.zeros(N, device=dev)
a0, _ = ball_angle()
spawn_ang = a0.abs().clone()
records = []  # (total, search, walk, settle, spawn angle deg)
walk_speed, sideways, steps_walk = [], 0, 0
land_lead = {0: [], 1: []}
stand_dx, stand_w = [], []
prev_count = ball.balls_done.clone()
nb = cfg.commands.ball.num_balls
use_wait = cfg.commands.ball.wait_s > 0
prev_serial = ball.ball_serial.clone()
g_mov = g_l = g_r = g_fl = 0
wait_spd = []
t_all = []  # episode time when the last ball was finished (successful episodes)
steps_all = 0
lid_n = lid_found = 0
lid_err = []
lid_bin = [[0, 0] for _ in range(4)]
cam_bin = [[0, 0] for _ in range(4)]
act_sum = torch.zeros(3, device=dev); act_sat = torch.zeros(3, device=dev)
# clutter collisions (solid clutter only): any robot body pushed by clutter with > 1 N
has_clutter = "clutter_contact" in env.scene.sensors
hit_steps = 0
hit_ep = torch.zeros(N, dtype=torch.bool, device=dev)

with torch.inference_mode():
    for step in range(int(cfg.episode_length_s / env.step_dt) + 5):
        t_now = step * env.step_dt
        live = ~done
        steps_all += int(live.sum())
        ang, dist = ball_angle()
        gap = ball.touch_gap()
        waiting = ball.waiting
        seen = live & ~waiting & (t_seen < 0) & (ang.abs() < HALF_FOV) & (dist < 6.0)
        t_seen[seen] = t_now
        if not use_wait:
            touch = live & (t_touch < 0) & (gap < 0.03)
            t_touch[touch] = t_now
        # gait
        vb = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_lin_vel_w.torch)
        spd = vb[:, :2].norm(dim=1)
        walking = live & (spd > 0.2)
        walk_speed += vb[walking, 0].tolist()
        sideways += int((walking & (vb[:, 1].abs() > vb[:, 0].abs())).sum())
        steps_walk += int(walking.sum())
        fdx, fw = feet_dx_width()
        fc = csens.compute_first_contact(env.step_dt).torch[:, c_feet].bool()
        fwd = live & (vb[:, 0] > 0.3) & (vb[:, 1].abs() < vb[:, 0])
        for k, sign in ((0, 1.0), (1, -1.0)):
            m = fc[:, k] & fwd
            if m.any():
                land_lead[k] += (sign * fdx[m]).tolist()
        cont = csens.data.current_contact_time.torch[:, c_feet] > 0.0
        mov = live & (spd > 0.3) & ~waiting
        g_mov += int(mov.sum())
        g_l += int((mov & cont[:, 0]).sum())
        g_r += int((mov & cont[:, 1]).sum())
        g_fl += int((mov & ~cont[:, 0] & ~cont[:, 1]).sum())
        wait_spd += spd[live & waiting].tolist()
        stand = live & (waiting if use_wait else (gap < 0.03)) & (spd < 0.1)
        stand_dx += fdx[stand].tolist()
        stand_w += fw[stand].tolist()

        if has_clutter:
            from humanoid_table.mdp.obstacle import clutter_touch

            h = live & clutter_touch(env).any(dim=1)
            hit_steps += int(h.sum())
            hit_ep |= h
        actions = policy(obs["policy"], [obs["depth"]])
        if "depth_camera" in env.scene.sensors:
            from humanoid_table.mdp.search_rule import ball_in_view

            vis = ball_in_view(env)
            for k, (lo, hi) in enumerate(((0, 1), (1, 2), (2, 3.5), (3.5, 99))):
                mb = live & ~waiting & (dist >= lo) & (dist < hi)
                cam_bin[k][0] += int(mb.sum()); cam_bin[k][1] += int((mb & vis).sum())
        wt = env.action_manager.get_term("walk")
        lr = getattr(wt, "_rule", None)
        if lr is None and hasattr(wt, "scan"):  # no rule (ball29h): the scan the policy sees
            from types import SimpleNamespace

            sc = wt.scan()
            lr = SimpleNamespace(found=sc["found"], bearing=sc["bearing"])
        if lr is not None and hasattr(lr, "found"):
            m = live & ~waiting
            lid_n += int(m.sum())
            lid_found += int((m & lr.found).sum())
            mf = m & lr.found
            if mf.any():
                lid_err += (math_utils.wrap_to_pi(lr.bearing[mf] - ang[mf])).abs().rad2deg().tolist()
            for k, (lo, hi) in enumerate(((0, 1), (1, 2), (2, 3.5), (3.5, 99))):
                mb = m & (dist >= lo) & (dist < hi)
                lid_bin[k][0] += int(mb.sum()); lid_bin[k][1] += int((mb & lr.found).sum())
        act_sum += actions[live].clamp(-1, 1).sum(0); act_sat += (actions[live].abs() > 1).float().sum(0)
        if args_cli.act_noise is not None:
            actions = actions + torch.randn_like(actions) * torch.tensor(args_cli.act_noise, device=dev)
        if rule is not None:
            actions = rule(actions)
            rule_steps += int((rule.active & live).sum())
            late = rule.active & live & (t_seen >= 0)
            rule_late_d += dist[late].tolist()
            rule_late_a += ang[late].abs().rad2deg().tolist()
        obs, _, term, tout, _ = env.step(actions)

        t_end = t_now + env.step_dt
        if use_wait:
            # touch = balls_done +1 (ball hidden); finished = the wait ended (wait_end_step)
            touched = live & (ball.balls_done > prev_count)
            t_touch[touched] = t_end
            newb = live & ball.wait_end_step
        else:
            # balls finished in this step's command update (also the last one: all_done set, no new ball)
            newb = live & (ball.balls_done != prev_count) & (ball.balls_done > prev_count)
        for i in newb.nonzero().flatten().tolist():
            t_end = t_now + env.step_dt
            ts = t_seen[i].item() if t_seen[i] >= 0 else t_end
            tt = t_touch[i].item() if t_touch[i] >= 0 else t_end
            records.append((t_end - t_start[i].item(), ts - t_start[i].item(), tt - ts, t_end - tt, math.degrees(spawn_ang[i].item())))
        placed = live & (ball.ball_serial != prev_serial)
        if placed.any():
            t_start[placed] = t_end
            t_seen[placed] = -1.0
            t_touch[placed] = -1.0
            a_new, _ = ball_angle()
            spawn_ang[placed] = a_new[placed].abs()
        prev_serial = ball.ball_serial.clone()
        balls_final[live] = torch.maximum(balls_final[live], ball.balls_done[live])
        prev_count = ball.balls_done.clone()

        ended = live & (term | tout)
        if ended.any():
            for i in ended.nonzero().flatten().tolist():
                if balls_final[i] >= nb:
                    outcome[i] = "all_done"
                    t_all.append(t_now + env.step_dt)
                elif tout[i]:
                    outcome[i] = "timeout"
                else:
                    outcome[i] = "fell"
            done |= ended
        if done.all():
            break

print("\n==== EVAL BALL", args_cli.policy)
print(f"episodes {N}, balls per episode {nb}, episode {cfg.episode_length_s:.0f} s")
for o in ("all_done", "timeout", "fell"):
    print(f"  {o:9s}: {sum(x == o for x in outcome) / N * 100:5.1f} %")
bf = balls_final.float()
print(f"finished balls / episode: mean {bf.mean():.2f} / {nb}  " + "  ".join(f"{k}:{int((balls_final == k).sum())}" for k in range(min(nb, 10) + 1)))
if records:
    r = torch.tensor(records)
    print(f"time per ball (n={len(r)}): mean {r[:, 0].mean():.2f} s, median {r[:, 0].median():.2f} s, p90 {r[:, 0].quantile(0.9):.2f} s")
    print(f"  search {r[:, 1].mean():.2f} s | walk {r[:, 2].mean():.2f} s | settle {r[:, 3].mean():.2f} s")
    for name, lo, hi in (("front <45", 0, 45), ("side 45-135", 45, 135), ("back >135", 135, 181)):
        m = (r[:, 4] >= lo) & (r[:, 4] < hi)
        if m.any():
            print(f"  spawn {name:12s}: n {int(m.sum()):4d}, time {r[m, 0].mean():.2f} s, search {r[m, 1].mean():.2f} s")
if t_all:
    ta = torch.tensor(t_all)
    print(f"total time for all {nb} balls (n={len(ta)}): mean {ta.mean():.2f} s, best {ta.min():.2f} s, p90 {ta.quantile(0.9):.2f} s")
if walk_speed:
    ws = torch.tensor(walk_speed)
    print(f"walking: forward speed mean {ws.mean():.2f} m/s, p90 {ws.quantile(0.9):.2f} m/s, sideways {sideways / max(steps_walk, 1) * 100:.0f} % of walking steps")
for k, nm in ((0, "left"), (1, "right")):
    if land_lead[k]:
        ll = torch.tensor(land_lead[k])
        print(f"  {nm:5s} foot lands {ll.mean() * 100:5.1f} cm ahead (n {len(ll)})")
if stand_dx:
    dx, w = torch.tensor(stand_dx), torch.tensor(stand_w)
    print(f"standing at the ball: feet dx {dx.mean() * 100:.1f} cm (|dx| {dx.abs().mean() * 100:.1f}), width {w.mean() * 100:.1f} cm")
if g_mov:
    print(f"gait while moving: left foot on ground {g_l / g_mov * 100:.0f} %, right {g_r / g_mov * 100:.0f} %, "
          f"both in the air {g_fl / g_mov * 100:.0f} %")
if wait_spd:
    wsp = torch.tensor(wait_spd)
    print(f"while waiting after a touch: speed mean {wsp.mean():.2f} m/s, still (< 0.3) {(wsp < 0.3).float().mean() * 100:.0f} %")
print(f"policy action (clamped) mean {(act_sum / max(steps_all, 1)).tolist()}, |a|>1 {(act_sat / max(steps_all, 1)).tolist()}")
if rule is not None:
    print(f"search rule (wz {args_cli.search_turn}) active {rule_steps / max(steps_all, 1) * 100:.0f} % of live steps")
    if rule_late_d:
        d, a = torch.tensor(rule_late_d), torch.tensor(rule_late_a)
        print(f"  after the ball was seen: {len(d) / max(rule_steps, 1) * 100:.0f} % of rule steps, "
              f"ball dist <1 m {(d < 1).float().mean() * 100:.0f} %, 1-2 m {((d >= 1) & (d < 2)).float().mean() * 100:.0f} %, "
              f">2 m {(d >= 2).float().mean() * 100:.0f} %; angle mean {a.mean():.0f} deg")
if sum(b[0] for b in cam_bin):
    print("camera: ball in the image " + ", ".join(
        f"{nm} {b[1] / max(b[0], 1) * 100:.0f} %" for nm, b in zip(("<1m", "1-2m", "2-3.5m", ">3.5m"), cam_bin)))
if lid_n:
    print(f"lidar: ball found {lid_found / lid_n * 100:.0f} % of seek steps; by distance "
          + ", ".join(f"{nm} {b[1] / max(b[0], 1) * 100:.0f} %" for nm, b in zip(("<1m", "1-2m", "2-3.5m", ">3.5m"), lid_bin)))
    if lid_err:
        e = torch.tensor(lid_err)
        print(f"  bearing error when found: mean {e.mean():.1f} deg, p90 {e.quantile(0.9):.1f} deg, "
              f"wrong (> 20 deg) {(e > 20).float().mean() * 100:.1f} %")
if has_clutter:
    print(f"clutter: robot touching clutter {hit_steps / max(steps_all, 1) * 100:.1f} % of live steps, "
          f"in {hit_ep.float().mean() * 100:.0f} % of episodes")
print("====")
env.close()
simulation_app.close()
