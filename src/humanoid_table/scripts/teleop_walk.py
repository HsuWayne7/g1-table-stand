"""Drive the G1 23-DoF walking policy with the keyboard in the Isaac Sim window.

    W / S        forward / backward          (forward speed set by 1 / 2 / 3 = 0.5 / 1.0 / 1.5 m/s, backward 0.5)
    A / D        step left / right           (0.3 m/s)
    LEFT / RIGHT turn left / right           (yaw rate set by 4 / 5 / 6 = 0.3 / 0.6 / 1.0 rad/s)
    SPACE        stop (zero command)
    R            reset the robot

Keys can be combined (e.g. W + LEFT walks forward while turning). The camera follows the robot. The green arrow is
the command, the blue arrow the measured velocity. Measured speeds are printed once a second.

Usage (from /home/wayne/IsaacLab, with OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/home/wayne/hunanoid_ws/src):
    ./isaaclab.sh -p /home/wayne/hunanoid_ws/src/humanoid_table/scripts/teleop_walk.py --viz kit \
        --policy logs/rsl_rl/g1_23_walk/<run>/exported/policy.pt
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--policy", required=True, help="exported TorchScript policy (exported/policy.pt)")
parser.add_argument("--cfg", default="G1Walk5EnvCfg_PLAY", help="env cfg class in humanoid_table.walk_env_cfg or walk29_env_cfg")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
app = app_launcher.app

import carb  # noqa: E402
import omni.appwindow  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from humanoid_table import walk29_env_cfg as C29  # noqa: E402
from humanoid_table import walk_env_cfg as C  # noqa: E402

cfg = getattr(C29 if hasattr(C29, args.cfg) else C, args.cfg)()
cfg.scene.num_envs = 1
cfg.episode_length_s = 1.0e5
cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
cfg.commands.base_velocity.debug_vis = True
cfg.viewer.origin_type = "asset_root"
cfg.viewer.asset_name = "robot"
cfg.viewer.env_index = 0
cfg.viewer.eye = (-3.0, -2.0, 1.5)
cfg.viewer.lookat = (0.0, 0.0, 0.5)

env = ManagerBasedRLEnv(cfg)
cmd = env.command_manager.get_term("base_velocity")
rob = env.scene["robot"]
policy = torch.jit.load(args.policy, map_location=env.device).eval()


class Keys:
    def __init__(self):
        self.down: set[str] = set()
        self.fwd = 1.0
        self.yaw = 1.0
        self.reset = False
        self._input = carb.input.acquire_input_interface()
        self._kb = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(self._kb, self._on)

    def _on(self, e, *a, **k):
        if e.type not in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_RELEASE):
            return True  # CHAR / KEY_REPEAT events: e.input is a plain string
        n = e.input.name
        if e.type == carb.input.KeyboardEventType.KEY_PRESS:
            self.down.add(n)
            if n in ("KEY_1", "KEY_2", "KEY_3"):
                self.fwd = {"KEY_1": 0.5, "KEY_2": 1.0, "KEY_3": 1.5}[n]
                print(f"[teleop] forward speed {self.fwd} m/s", flush=True)
            if n in ("KEY_4", "KEY_5", "KEY_6"):
                self.yaw = {"KEY_4": 0.3, "KEY_5": 0.6, "KEY_6": 1.0}[n]
                print(f"[teleop] yaw rate {self.yaw} rad/s", flush=True)
            if n == "R":
                self.reset = True
            if n == "SPACE":
                self.down.clear()
        elif e.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self.down.discard(n)
        return True

    def command(self) -> tuple[float, float, float]:
        d = self.down
        vx = (self.fwd if "W" in d else 0.0) - (0.5 if "S" in d else 0.0)
        vy = (0.3 if "A" in d else 0.0) - (0.3 if "D" in d else 0.0)
        wz = (self.yaw if "LEFT" in d else 0.0) - (self.yaw if "RIGHT" in d else 0.0)
        return vx, vy, wz


keys = Keys()
print(__doc__, flush=True)
obs, _ = env.reset()
steps_per_s = int(round(1.0 / env.step_dt))
acc = torch.zeros(3, device=env.device)
k = 0
with torch.inference_mode():
    while app.is_running():
        if keys.reset:
            keys.reset = False
            obs, _ = env.reset()
        c = keys.command()
        cmd.is_standing_env[:] = False
        cmd.vel_command_b[:] = torch.tensor(c, device=env.device)
        obs, _, term, _, _ = env.step(policy(obs["policy"]))
        if term.any():
            print("[teleop] FELL - robot reset", flush=True)
        acc += torch.stack([rob.data.root_lin_vel_b.torch[0, 0], rob.data.root_lin_vel_b.torch[0, 1],
                            rob.data.root_ang_vel_b.torch[0, 2]])
        k += 1
        if k % steps_per_s == 0:
            m = (acc / steps_per_s).tolist()
            acc.zero_()
            print(f"[teleop] command vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f} | measured (1 s mean) "
                  f"vx {m[0]:+.2f} vy {m[1]:+.2f} wz {m[2]:+.2f}", flush=True)

env.close()
app.close()
