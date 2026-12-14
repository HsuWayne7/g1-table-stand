"""Open the viewer with one robot and record N rounds (episodes) of a ball29 policy to an mp4 (25 fps, real speed).

The camera follows the robot. Frames are taken inside env.step (every 2nd render = 0.04 s), because one upper-policy
step is 0.1 s and one frame per step would be choppy.

Usage (from /home/wayne/IsaacLab, venv active):
  PYTHONPATH=/home/wayne/humanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES ./isaaclab.sh -p \
      /home/wayne/humanoid_ws/src/humanoid_table/scripts/record_ball.py --viz kit --enable_cameras \
      --policy .../exported/policy.pt --out /home/wayne/humanoid_ws/videos/ball29b.mp4
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True, help="Exported JIT policy.pt")
parser.add_argument("--out", required=True, help="Output .mp4 (must not exist)")
parser.add_argument("--cfg", default="G1Ball29bEnvCfg_PLAY", help="Env cfg class in ball29_env_cfg")
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import os

import imageio.v2 as imageio
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv

from humanoid_table import ball29_env_cfg as cfgs

if os.path.exists(args_cli.out):
    raise SystemExit(f"{args_cli.out} already exists")
os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)

cfg = getattr(cfgs, args_cli.cfg)()
cfg.scene.num_envs = 1
cfg.seed = args_cli.seed
env = ManagerBasedRLEnv(cfg, render_mode="rgb_array")
robot, ball = env.scene["robot"], env.command_manager.get_term("ball")
policy = torch.jit.load(args_cli.policy, map_location=env.device).eval()

CAM_OFFSET = np.array([-3.2, -3.2, 2.0])  # world frame, fixed direction: turning of the robot stays visible
STRIDE = 2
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

with torch.inference_mode():
    obs, _ = env.reset()
    follow_camera()
    for _ in range(30):  # warm up the renderer (no physics)
        sim_render()
        env.video_recorder.render_rgb_array()
    state["on"] = True
    for k in range(args_cli.rounds):
        steps, done = 0, 0
        while simulation_app.is_running():
            prev = int(ball.balls_done[0])
            obs, _, term, tout, _ = env.step(policy(obs["policy"], [obs["depth"]]))
            steps += 1
            if bool(term[0] | tout[0]):
                # the env is already reset here: read which termination fired
                tm = env.termination_manager
                why = [n for n in tm.active_terms if bool(tm.get_term(n)[0])]
                print(f"[REC] round {k + 1}: {max(done, prev)} balls, {steps * env.step_dt:.1f} s, ended by {why}", flush=True)
                break
            now = int(ball.balls_done[0])
            if now > done:
                print(f"[REC] round {k + 1}: ball {now} touched at {steps * env.step_dt:.1f} s", flush=True)
                done = now
        state["look"] = None  # new round: jump to the robot's new place

state["on"] = False
writer.close()
print(f"[REC] saved {args_cli.out}: {state['frames']} frames, {state['frames'] / fps:.1f} s at {fps:.0f} fps", flush=True)
env.close()
simulation_app.close()
