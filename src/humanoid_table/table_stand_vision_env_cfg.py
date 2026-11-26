"""Vision version of the table-stand task: the actor gets the goal only from simulated onboard perception.

Same scene, actions, rewards, terminations and curriculum as TableStandEnvCfg (v7). Only the actor's ``goal``
observation is replaced by the perceived stand pose + visibility flags (see mdp/perception.py). The critic keeps
the true goal (privileged, training only) and also gets the perception output.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.configclass import configclass

from . import mdp as table_mdp
from .table_stand_env_cfg import TableStandEnvCfg

PERCEPTION_CFG = {
    "camera_body": "head_link",
    "hfov_deg": 87.0,  # Intel RealSense D435 depth horizontal FOV
    "range_m": (0.3, 6.0),  # usable detection range (D435 depth min ~0.3 m)
    "latency_steps": 5,  # 5 x 0.02 s = 0.1 s detection latency
    "dropout": 0.1,  # 10 % of frames: detector misses the table
    "pos_noise": (0.01, 0.02),  # position std = 1 cm + 2 % of distance
    "yaw_noise_deg": 2.0,
    # odometry (leg kinematics + IMU), per-episode errors + white noise
    "odom_scale_err": 0.05,  # +-5 % speed scale error
    "odom_yaw_bias": 0.01,  # +-0.01 rad/s (~0.6 deg/s) gyro bias
    "odom_vel_noise": 0.05,  # m/s
    "odom_yaw_noise": 0.02,  # rad/s
    "max_since_s": 5.0,
}


@configclass
class TableStandVisionEnvCfg(TableStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        perceived = ObsTerm(func=table_mdp.perceived_goal, params={"perception_cfg": PERCEPTION_CFG})
        self.observations.policy.goal = perceived  # replaces the true goal (no extra noise: it is inside)
        self.observations.critic.perceived_goal = perceived
        self.events.reset_perception = EventTerm(func=table_mdp.reset_perception, mode="reset")


@configclass
class TableStandVisionEnvCfg_PLAY(TableStandVisionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)
