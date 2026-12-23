"""Record a short clip of one robot (any task in humanoid_table) to an mp4, e.g. to show how an old version failed.

Two modes:
  ball : a ball task (ball_touch_env_cfg or ball29_env_cfg); the policy is called as policy(obs["policy"], [obs["depth"]]).
         Records until --rounds episodes end or --seconds pass.
  walk : a walking task (walk_env_cfg or walk29_env_cfg); the policy is called as policy(obs["policy"]).
         The velocity command follows --seq "vx,vy,wz,seconds;..." (falls reset the robot and the clip goes on).

The camera follows the robot from a fixed direction. 25 fps, real speed.

Usage (from /home/wayne/IsaacLab):
  PYTHONPATH=/home/wayne/humanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES ./isaaclab.sh -p \
      /home/wayne/humanoid_ws/src/humanoid_table/scripts/record_clip.py --headless --enable_cameras \
      --mode walk --module walk_env_cfg --cfg G1Walk2EnvCfg_PLAY --seq "1.0,0,0,4;0,0,0,3" \
      --policy .../exported/policy.pt --out /home/wayne/humanoid_ws/videos/fail_walk2b_stop.mp4
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["ball", "walk"], required=True)
parser.add_argument("--module", required=True, help="Cfg module in humanoid_table, e.g. ball_touch_env_cfg")
parser.add_argument("--cfg", required=True, help="Env cfg class in --module")
parser.add_argument("--policy", required=True, help="Exported JIT policy.pt")
parser.add_argument("--out", required=True, help="Output .mp4 (must not exist)")
parser.add_argument("--rounds", type=int, default=1, help="ball mode: episodes to record")
parser.add_argument("--seconds", type=float, default=30.0, help="ball mode: max clip length (sim time)")
parser.add_argument("--seq", default="0,0,0,5", help='walk mode: "vx,vy,wz,seconds;..."')
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cam", type=float, default=1.0, help="Camera distance scale")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import importlib
import os

import imageio.v2 as imageio
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv

if os.path.exists(args_cli.out):
    raise SystemExit(f"{args_cli.out} already exists")
os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)

cfgs = importlib.import_module(f"humanoid_table.{args_cli.module}")
cfg = getattr(cfgs, args_cli.cfg)()
cfg.scene.num_envs = 1
cfg.seed = args_cli.seed
if args_cli.mode == "walk":
    cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
    cfg.episode_length_s = 1.0e4
env = ManagerBasedRLEnv(cfg, render_mode="rgb_array")
robot = env.scene["robot"]
policy = torch.jit.load(args_cli.policy, map_location=env.device).eval()

CAM_OFFSET = np.array([-3.2, -3.2, 2.0]) * args_cli.cam
STRIDE = max(1, round(0.04 / (cfg.sim.dt * cfg.sim.render_interval)))  # about 25 fps
fps = 1.0 / (cfg.sim.dt * cfg.sim.render_interval * STRIDE)
writer = imageio.get_writer(args_cli.out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
state = {"on": False, "n": 0, "frames": 0, "look": None}
sim_render = env.sim.render


def follow_camera():
    p = robot.data.root_pos_w.torch[0].cpu().numpy().astype(float)
    target = np.array([p[0], p[1], 0.8])
    state["look"] = target if state["look"] is None else 0.9 * state["look"] + 0.1 * target
    env.sim.set_camera_view(tuple(state["look"] + CAM_OFFSET), tuple(state["look"]))


def render_and_capture(*args, **kwargs):
    if state["on"]:
        follow_camera()
    sim_render(*args, **kwargs)
    if state["on"]:
        state["n"] += 1
        if state["n"] % STRIDE == 0:
            frame = env.video_recorder.render_rgb_array()
            if frame is not None and frame.any():  # blank while the renderer warms up
                writer.append_data(frame)
                state["frames"] += 1


env.sim.render = render_and_capture
dt = env.step_dt

with torch.inference_mode():
    obs, _ = env.reset()
    follow_camera()
    for _ in range(30):  # warm up the renderer (no physics)
        sim_render()
        env.video_recorder.render_rgb_array()
    state["on"] = True
    if args_cli.mode == "ball":
        ball = env.command_manager.get_term("ball")
        t_all = 0.0
        for k in range(args_cli.rounds):
            steps, done = 0, 0
            while simulation_app.is_running() and t_all < args_cli.seconds:
                prev = int(ball.balls_done[0])
                obs, _, term, tout, _ = env.step(policy(obs["policy"], [obs["depth"]]))
                steps += 1
                t_all += dt
                if bool(term[0] | tout[0]):
                    tm = env.termination_manager
                    why = [n for n in tm.active_terms if bool(tm.get_term(n)[0])]
                    print(f"[REC] round {k + 1}: {max(done, prev)} balls, {steps * dt:.1f} s, ended by {why}", flush=True)
                    break
                now = int(ball.balls_done[0])
                if now > done:
                    print(f"[REC] round {k + 1}: ball {now} touched at {steps * dt:.1f} s", flush=True)
                    done = now
            else:
                print(f"[REC] round {k + 1}: stopped at {args_cli.seconds:.0f} s, {done} balls", flush=True)
                break
            state["look"] = None
    else:
        cmd = env.command_manager.get_term("base_velocity")
        for part in args_cli.seq.split(";"):
            vx, vy, wz, sec = (float(x) for x in part.split(","))
            falls, acc, n = 0, torch.zeros(3, device=env.device), 0
            for _ in range(int(round(sec / dt))):
                cmd.is_standing_env[:] = False
                cmd.vel_command_b[:] = torch.tensor((vx, vy, wz), device=env.device, dtype=torch.float)
                obs, _, term, _, _ = env.step(policy(obs["policy"]))
                if bool(term[0]):
                    falls += 1
                    state["look"] = None
                acc += torch.stack([robot.data.root_lin_vel_b.torch[0, 0], robot.data.root_lin_vel_b.torch[0, 1],
                                    robot.data.root_ang_vel_b.torch[0, 2]])
                n += 1
            m = (acc / max(n, 1)).tolist()
            print(f"[REC] command ({vx:+.1f}, {vy:+.1f}, {wz:+.1f}) for {sec:.0f} s: mean vx {m[0]:+.2f} vy {m[1]:+.2f} "
                  f"wz {m[2]:+.2f}, falls {falls}", flush=True)

state["on"] = False
writer.close()
print(f"[REC] saved {args_cli.out}: {state['frames']} frames, {state['frames'] / fps:.1f} s at {fps:.0f} fps", flush=True)
env.close()
simulation_app.close()
