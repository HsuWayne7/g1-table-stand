"""Check the table scene: table/cube exist, table collides, and robot-table contact is detected.

Envs 0, 1: robot at the stand pose, not touching the table  -> expect ~0 table force.
Env 2:     robot 0.15 m from the edge, facing the table, pushed at +1 m/s -> expect contact.
Env 3:     same, but turned sideways (yaw 90 deg)                         -> expect contact.

Usage (from /home/wayne/IsaacLab, venv active):
    PYTHONPATH=/home/wayne/hunanoid_ws/src OMNI_KIT_ACCEPT_EULA=YES \
        ./isaaclab.sh -p /home/wayne/hunanoid_ws/src/humanoid_table/scripts/test_scene.py
Add ``--viz kit --loop`` to watch it in a window (repeats until the window is closed).
"""

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seconds", type=float, default=2.0, help="Simulated seconds per run.")
parser.add_argument("--loop", action="store_true", help="Keep repeating until the window is closed.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.scene import InteractiveScene

from humanoid_table.scene_cfg import STAND_POS_XY, TABLE_CONTACT_BODIES, TABLE_NEAR_EDGE_X, TableSceneCfg

NUM_ENVS = 4
CONTACT_THRESHOLD = 1.0  # N


def reset(scene: InteractiveScene):
    """Place the four robots and give envs 2-3 a push towards the table."""
    robot = scene["robot"]
    device = robot.device

    near_x = TABLE_NEAR_EDGE_X - 0.15
    xy = torch.tensor(
        [[STAND_POS_XY[0], STAND_POS_XY[1]], [STAND_POS_XY[0], 0.3], [near_x, 0.0], [near_x, 0.0]], device=device
    )
    yaw = torch.tensor([0.0, 0.0, 0.0, math.pi / 2], device=device)
    zeros = torch.zeros_like(yaw)

    root_pose = robot.data.default_root_pose.torch.clone()
    root_pose[:, :2] = xy
    root_pose[:, :3] += scene.env_origins
    root_pose[:, 3:7] = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)  # (x, y, z, w) in Isaac Lab 3.0
    robot.write_root_pose_to_sim_index(root_pose=root_pose)

    root_vel = robot.data.default_root_vel.torch.clone()
    root_vel[2:, 0] = 1.0  # world +x, towards the table
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel)

    robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch.clone())
    robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch.clone())
    scene.reset()


def run_once(sim: sim_utils.SimulationContext, scene: InteractiveScene) -> bool:
    """Simulate one run and print a summary. Returns False if the app was closed."""
    robot, table = scene["robot"], scene["table"]
    sensors = [scene[f"table_contact_{body}"] for body in TABLE_CONTACT_BODIES]
    body_names = TABLE_CONTACT_BODIES
    dt = sim.get_physics_dt()
    steps = int(args_cli.seconds / dt)

    reset(scene)
    table_pos0 = table.data.root_pos_w.torch.clone()
    max_force = torch.zeros(NUM_ENVS, len(body_names), device=robot.device)
    min_height = torch.full((NUM_ENVS,), 10.0, device=robot.device)

    for _ in range(steps):
        if not simulation_app.is_running():
            return False
        robot.set_joint_position_target_index(target=robot.data.default_joint_pos.torch)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)

        # force_matrix_w per sensor: (envs, 1 body, 1 filter body = table, 3)
        force = torch.stack([s.data.force_matrix_w.torch.norm(dim=-1).sum(dim=(1, 2)) for s in sensors], dim=1)
        max_force = torch.maximum(max_force, force)
        min_height = torch.minimum(min_height, robot.data.root_pos_w.torch[:, 2])

    table_shift = (table.data.root_pos_w.torch - table_pos0).norm(dim=-1)
    print("\n================ table scene check ================")
    print(f"sensor bodies ({len(body_names)}): {body_names}")
    print(f"force_matrix_w shape per sensor: {tuple(sensors[0].data.force_matrix_w.torch.shape)}")
    for env in range(NUM_ENVS):
        touching = [
            f"{body_names[b]}={max_force[env, b].item():.0f}N"
            for b in range(len(body_names))
            if max_force[env, b] > CONTACT_THRESHOLD
        ]
        print(
            f"env {env}: max table force {max_force[env].max().item():8.1f} N | "
            f"table moved {table_shift[env].item() * 100:.2f} cm | "
            f"min root height {min_height[env].item():.2f} m | "
            f"bodies touching table: {touching if touching else 'none'}"
        )
    print("===================================================\n")
    return True


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device))
    sim.set_camera_view([-2.0, -4.0, 3.0], [1.0, 0.0, 0.5])
    scene = InteractiveScene(TableSceneCfg(num_envs=NUM_ENVS, env_spacing=8.0))
    sim.reset()

    while run_once(sim, scene) and args_cli.loop:
        pass


if __name__ == "__main__":
    main()
    simulation_app.close()
