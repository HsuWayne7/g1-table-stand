"""Stage 2 (two layers): G1 29-DoF finds floating balls with the head depth camera and touches them, as fast as possible.

* Lower layer (frozen): walk29f (assets/policies/walk29f_policy.pt) at 50 Hz, run inside the action term
  ``WalkerCommandAction``. It walks, turns, side-steps and stops on its own; it never falls in the walk29 tests.
* Upper layer (trained here, 10 Hz): action = velocity command (vx -0.5..1.5, vy -0.3..0.3, wz -1..1).
  Actor sees only the depth image (128 x 80, D435-like noise) + base angular velocity, gravity, its last command.
  Critic (training only) also gets the ball position, touch gap, wait progress and the base velocity.
* Ball rules (ball3/ball4, chosen by the user): a ball has no collision; touching it with any proxy sphere (hands,
  elbows, belly, chest, head) within 5 cm of its surface counts at once. The ball then disappears for 1 s (stand
  still), then the next one appears 1-5 m away. Training: endless balls in 20 s; play / eval: 5 balls, 45 s.
* Rewards (minimal, nothing gated by distance): progress toward the ball surface, +30 per ball paid after the 1 s
  wait (only if still standing), standing still during the wait, -40 for a fall, small command-rate penalty.
* Camera: the real D435 sits on torso_link at (0.058, 0.018, 0.42) pitched 47.6 deg down; with that pitch a 1 m
  high ball is out of view beyond ~0.7 m, so the position is kept and the pitch is 20 deg (as in the 23-DoF task).
"""

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_physx.physics import PhysxCfg

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from . import mdp as table_mdp
from .ball_touch_env_cfg import BALL_CAM_PITCH_DEG, BALL_CFG, BALL_RADIUS, DEPTH_CAMERA_BALL
from .mdp.walker_action import WalkerCommandActionCfg
from .robots import G1_29_TORSO_PRIM, G1_29DOF_CFG
from .table_stand_depth_env_cfg import DEPTH_RANGE

WALKER_POLICY = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "policies", "walk29f_policy.pt")
WALKER_RANGES = {"lin_vel_x": (-0.5, 1.5), "lin_vel_y": (-0.3, 0.3), "ang_vel_z": (-1.0, 1.0)}
UPPER_DECIMATION = 20  # 20 x 5 ms = 0.1 s: upper policy at 10 Hz, walker every 4 physics steps (50 Hz)

# (body, offset in the body frame (m), radius (m)) for the 29-DoF bodies; the rubber hand is fixed to
# wrist_yaw_link at x 0.0415 (URDF), torso_link's frame is 5.4 cm above the pelvis, the head (mid360) at z 0.41.
TOUCH_PROXIES_29 = [
    ("left_wrist_yaw_link", (0.07, 0.0, 0.0), 0.04),
    ("right_wrist_yaw_link", (0.07, 0.0, 0.0), 0.04),
    ("left_elbow_link", (0.0, 0.0, 0.0), 0.04),
    ("right_elbow_link", (0.0, 0.0, 0.0), 0.04),
    ("torso_link", (0.03, 0.0, 0.03), 0.10),  # belly
    ("torso_link", (0.03, 0.0, 0.20), 0.11),  # chest
    ("torso_link", (0.0, 0.0, 0.38), 0.09),  # head
]

_half = math.radians(BALL_CAM_PITCH_DEG) / 2
DEPTH_CAMERA_29 = DEPTH_CAMERA_BALL.replace(
    prim_path="{ENV_REGEX_NS}/Robot/" + G1_29_TORSO_PRIM,
    offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
        pos=(0.0576, 0.0175, 0.42), rot=(0.0, math.sin(_half), 0.0, math.cos(_half)), convention="world"
    ),
)


@configclass
class Ball29SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply", static_friction=1.0, dynamic_friction=1.0
        ),
        debug_vis=False,
    )
    robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ball = BALL_CFG
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    depth_camera = DEPTH_CAMERA_29
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class Ball29CommandsCfg:
    ball = table_mdp.BallCommandCfg(
        resampling_time_range=(1.0e6, 1.0e6),
        ball_radius=BALL_RADIUS,
        num_balls=1000,  # endless in training
        dist_range=(1.0, 5.0),
        half_angle_deg=180.0,
        height_range=(0.8, 1.1),
        area_radius=4.0,
        touch_margin=0.05,
        max_penetration=1.0,
        hold_s=0.0,
        still_lin=1.0e3,
        still_ang=1.0e3,
        wait_s=1.0,
        touch_proxies=TOUCH_PROXIES_29,
    )


@configclass
class Ball29ActionsCfg:
    walk = WalkerCommandActionCfg(policy_path=WALKER_POLICY, ranges=WALKER_RANGES)


@configclass
class Ball29ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        last_command = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class DepthCfg(ObsGroup):
        depth = ObsTerm(
            func=table_mdp.depth_image,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "min_depth": DEPTH_RANGE[0],
                "max_depth": DEPTH_RANGE[1],
                "noise_rel": 0.01,
                "dropout": 0.02,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        last_command = ObsTerm(func=mdp.last_action)
        ball = ObsTerm(func=table_mdp.ball_state, params={"command_name": "ball"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    depth: DepthCfg = DepthCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Ball29EventsCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)}, "velocity_range": {}},
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale, mode="reset", params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)}
    )


@configclass
class Ball29RewardsCfg:
    ball_progress = RewTerm(func=table_mdp.ball_progress, weight=2.0, params={"max_speed": 1.5, "command_name": "ball"})
    ball_success = RewTerm(  # +30 per ball (weight x dt 0.1), paid when the 1 s wait ends with the robot standing
        func=table_mdp.ball_success_after_wait, weight=300.0, params={"command_name": "ball"}
    )
    wait_still = RewTerm(func=table_mdp.wait_stand_still, weight=3.0, params={"std": 0.3, "command_name": "ball"})
    fall_penalty = RewTerm(  # -40
        func=mdp.is_terminated_term, weight=-400.0, params={"term_keys": ["fell", "bad_orientation"]}
    )
    command_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)


@configclass
class Ball29TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    all_balls_done = DoneTerm(func=table_mdp.all_balls_done, params={"command_name": "ball"})
    fell = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.4})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class Ball29CurriculumCfg:
    # (max distance m, half angle deg): first balls the camera can see, then farther, then all around
    ball_area = CurrTerm(
        func=table_mdp.BallCurriculum,
        params={
            "command_name": "ball",
            "levels": [(2.5, 40.0), (3.5, 40.0), (5.0, 40.0), (5.0, 90.0), (5.0, 135.0), (5.0, 180.0)],
            "promote_rate": 0.7,
            "target_balls": 3,
        },
    )


@configclass
class G1Ball29EnvCfg(ManagerBasedRLEnvCfg):
    """Training: endless balls in 20 s."""

    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    scene: Ball29SceneCfg = Ball29SceneCfg(num_envs=512, env_spacing=10.0)
    observations: Ball29ObservationsCfg = Ball29ObservationsCfg()
    actions: Ball29ActionsCfg = Ball29ActionsCfg()
    commands: Ball29CommandsCfg = Ball29CommandsCfg()
    rewards: Ball29RewardsCfg = Ball29RewardsCfg()
    terminations: Ball29TerminationsCfg = Ball29TerminationsCfg()
    events: Ball29EventsCfg = Ball29EventsCfg()
    curriculum: Ball29CurriculumCfg = Ball29CurriculumCfg()

    def __post_init__(self):
        self.decimation = UPPER_DECIMATION
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = 4
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.depth_camera.update_period = self.decimation * self.sim.dt


@configclass
class G1Ball29EnvCfg_PLAY(G1Ball29EnvCfg):
    """Play / eval: 5 balls in a row (ends 1 s after the 5th touch), at most 45 s, full area (1-5 m, all around)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.episode_length_s = 45.0
        self.commands.ball.num_balls = 5
        self.observations.policy.enable_corruption = False
        self.curriculum.ball_area = None


# ---------------------------------------------------------------------------------------------------------------
# ball29b: search rule inside the env + time penalty, all directions from the start (no curriculum).
# ---------------------------------------------------------------------------------------------------------------
from .mdp.search_rule import WalkerSearchActionCfg, ball_seeking  # noqa: E402


@configclass
class Ball29bActionsCfg:
    walk = WalkerSearchActionCfg(policy_path=WALKER_POLICY, ranges=WALKER_RANGES)


@configclass
class G1Ball29bEnvCfg(G1Ball29EnvCfg):
    """ball29a + search rule (ball out of view -> turn right in place until it is near the middle of the image)
    + time penalty -1 per second while a ball is waiting to be touched (faster = more reward); balls 1-5 m, all
    around from the start."""

    actions: Ball29bActionsCfg = Ball29bActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.ball_area = None
        self.commands.ball.half_angle_deg = 180.0
        self.rewards.seek_time = RewTerm(func=ball_seeking, weight=-10.0, params={"command_name": "ball"})
        _obs_actual_command(self)


def _obs_actual_command(cfg):
    """last_command = the command actually sent to the walker (the rule's while searching)."""
    for g in (cfg.observations.policy, cfg.observations.critic):
        g.last_command = ObsTerm(func=mdp.last_action, params={"action_name": "walk"})


@configclass
class G1Ball29bEnvCfg_PLAY(G1Ball29EnvCfg_PLAY):
    actions: Ball29bActionsCfg = Ball29bActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _obs_actual_command(self)


# ---------------------------------------------------------------------------------------------------------------
# ball29c: no wait - the next ball appears as soon as one is touched (user's rule change 2026-12-18).
# ---------------------------------------------------------------------------------------------------------------
def _no_wait(cfg):
    cfg.commands.ball.wait_s = 0.0
    if hasattr(cfg.rewards, "ball_success"):
        # +30 at the touch itself (ball_success_after_wait never fires without a wait)
        cfg.rewards.ball_success = RewTerm(func=table_mdp.ball_success, weight=300.0, params={"command_name": "ball"})
        cfg.rewards.wait_still = None


@configclass
class G1Ball29cEnvCfg(G1Ball29bEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _no_wait(self)


@configclass
class G1Ball29cEnvCfg_PLAY(G1Ball29bEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _no_wait(self)


# ---------------------------------------------------------------------------------------------------------------
# ball29d: no wait (as ball29c) + the search rule uses the head LiDAR (MID-360) instead of the true ball position.
# ---------------------------------------------------------------------------------------------------------------
from .mdp.lidar_search import WalkerLidarSearchActionCfg, mid360_cfg  # noqa: E402
from .robots import G1_29_TORSO_PRIM as _TORSO  # noqa: E402


@configclass
class Ball29dActionsCfg:
    walk = WalkerLidarSearchActionCfg(policy_path=WALKER_POLICY, ranges=WALKER_RANGES)


def _lidar(cfg, upside_down: bool):
    cfg.scene.lidar = mid360_cfg(
        "{ENV_REGEX_NS}/Robot/" + _TORSO, vfov=(-7.0, 52.0), upside_down=upside_down
    )
    cfg.scene.lidar.update_period = cfg.decimation * cfg.sim.dt


@configclass
class G1Ball29dEnvCfg(G1Ball29cEnvCfg):
    """LiDAR upside down (about -52..+7 deg), as on the real G1 (user checked 2026-12-20; the URDF shows it upright)."""

    actions: Ball29dActionsCfg = Ball29dActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _lidar(self, upside_down=True)


@configclass
class G1Ball29dEnvCfg_PLAY(G1Ball29cEnvCfg_PLAY):
    """LiDAR upside down, as on the real G1."""

    actions: Ball29dActionsCfg = Ball29dActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _lidar(self, upside_down=True)


@configclass
class G1Ball29dUpEnvCfg_PLAY(G1Ball29cEnvCfg_PLAY):
    """LiDAR upright as in the URDF (about -7..+52 deg): misses near balls; kept for comparison."""

    actions: Ball29dActionsCfg = Ball29dActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _lidar(self, upside_down=False)


@configclass
class G1Ball29dInvEnvCfg_PLAY(G1Ball29cEnvCfg_PLAY):
    """Same as G1Ball29dEnvCfg_PLAY (LiDAR upside down); kept so the old task name still works."""

    actions: Ball29dActionsCfg = Ball29dActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _lidar(self, upside_down=True)


# ---------------------------------------------------------------------------------------------------------------
# ball29e: real D435 pitch (URDF d435_joint: 0.8308 rad = 47.6 deg down) + upside-down LiDAR search, no wait.
# ---------------------------------------------------------------------------------------------------------------
REAL_CAM_PITCH_DEG = math.degrees(0.8307767239493009)


def _real_cam(cfg):
    h = math.radians(REAL_CAM_PITCH_DEG) / 2
    cfg.scene.depth_camera.offset = cfg.scene.depth_camera.offset.replace(rot=(0.0, math.sin(h), 0.0, math.cos(h)))


@configclass
class G1Ball29eEnvCfg(G1Ball29dEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _real_cam(self)


@configclass
class G1Ball29eEnvCfg_PLAY(G1Ball29dEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _real_cam(self)


# ---------------------------------------------------------------------------------------------------------------
# ball29f: clutter (walls, boxes, people, pillar, table) seen by the camera and the LiDAR; LiDAR ball detection
# = small floating object (mdp/lidar_search._floating). The clutter has no collision.
# ---------------------------------------------------------------------------------------------------------------
from .mdp.clutter import add_clutter, clutter_targets, place_clutter  # noqa: E402


def _clutter(cfg):
    add_clutter(cfg.scene)
    cfg.scene.depth_camera.mesh_prim_paths = list(cfg.scene.depth_camera.mesh_prim_paths) + clutter_targets()
    cfg.scene.lidar.mesh_prim_paths = list(cfg.scene.lidar.mesh_prim_paths) + clutter_targets()
    cfg.events.place_clutter = EventTerm(func=place_clutter, mode="reset")
    cfg.actions.walk.detector = "floating"


@configclass
class G1Ball29fEnvCfg(G1Ball29eEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _clutter(self)


@configclass
class G1Ball29fEnvCfg_PLAY(G1Ball29eEnvCfg_PLAY):
    """Real camera pitch 47.6 deg + upside-down LiDAR + clutter."""

    def __post_init__(self):
        super().__post_init__()
        _clutter(self)


@configclass
class G1Ball29fCam20EnvCfg_PLAY(G1Ball29dEnvCfg_PLAY):
    """Camera 20 deg (as trained) + upside-down LiDAR + clutter: the detector test without the camera change."""

    def __post_init__(self):
        super().__post_init__()
        _clutter(self)


# ---------------------------------------------------------------------------------------------------------------
# ball29g: solid clutter (the robot is blocked) + the upper policy sees the LiDAR: ball (found, bearing, distance)
# and the nearest obstacle in 16 directions. Real camera 47.6 deg, upside-down LiDAR, no wait. Penalties for
# any body touching clutter and for the root coming within 0.4 m of an object or wall.
# Balls are placed >= 0.6 m from every object; objects 1.8 .. 4.3 m from the env origin (not on the robot).
# Fine-tuned from ball29b (scripts/pad_checkpoint.py adds zero weights for the new inputs).
# ---------------------------------------------------------------------------------------------------------------
from .mdp.obstacle import (  # noqa: E402
    WalkerLidarNavActionCfg,
    clutter_contact,
    clutter_contact_cfg,
    clutter_proximity,
    lidar_ball_obs,
    lidar_obstacles,
)


def _clutter_penalties(cfg):
    cfg.scene.clutter_contact = clutter_contact_cfg()
    cfg.scene.clutter_contact.update_period = cfg.sim.dt
    cfg.rewards.body_contact = RewTerm(func=clutter_contact, weight=-10.0)  # -1 per touched object per 0.1 s
    cfg.rewards.clutter_near = RewTerm(func=clutter_proximity, weight=-5.0, params={"min_dist": 0.4})


@configclass
class Ball29gActionsCfg:
    walk = WalkerLidarNavActionCfg(policy_path=WALKER_POLICY, ranges=WALKER_RANGES)


def _solid_clutter(cfg):
    add_clutter(cfg.scene, collision=True)
    cfg.scene.depth_camera.mesh_prim_paths = list(cfg.scene.depth_camera.mesh_prim_paths) + clutter_targets()
    cfg.scene.lidar.mesh_prim_paths = list(cfg.scene.lidar.mesh_prim_paths) + clutter_targets()
    cfg.events.place_clutter = EventTerm(func=place_clutter, mode="reset", params={"r_range": (1.8, 4.3)})
    cfg.commands.ball.clutter_clearance = 0.6
    # LiDAR inputs: new terms go after the old ones (pad_checkpoint.py relies on this order)
    for g in (cfg.observations.policy, cfg.observations.critic):
        g.lidar_ball = ObsTerm(func=lidar_ball_obs)
        g.lidar_obstacles = ObsTerm(func=lidar_obstacles)
    _clutter_penalties(cfg)


@configclass
class G1Ball29gEnvCfg(G1Ball29eEnvCfg):
    actions: Ball29gActionsCfg = Ball29gActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _solid_clutter(self)


@configclass
class G1Ball29gEnvCfg_PLAY(G1Ball29eEnvCfg_PLAY):
    actions: Ball29gActionsCfg = Ball29gActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _solid_clutter(self)


@configclass
class G1Ball29fSolidEnvCfg_PLAY(G1Ball29eEnvCfg_PLAY):
    """Step 1: ball29f (no LiDAR inputs) with solid clutter, for ball29b without retraining."""

    def __post_init__(self):
        super().__post_init__()
        add_clutter(self.scene, collision=True)
        self.scene.depth_camera.mesh_prim_paths = list(self.scene.depth_camera.mesh_prim_paths) + clutter_targets()
        self.scene.lidar.mesh_prim_paths = list(self.scene.lidar.mesh_prim_paths) + clutter_targets()
        self.events.place_clutter = EventTerm(func=place_clutter, mode="reset", params={"r_range": (1.8, 4.3)})
        self.actions.walk.detector = "floating"
        self.commands.ball.clutter_clearance = 0.6
        _clutter_penalties(self)


# ---------------------------------------------------------------------------------------------------------------
# ball29h (user's choice 2026-12-20): new upper policy from scratch on the walk29f walker. Empty arena (no clutter),
# no wait (next ball at the touch), ball center 0.6 .. 1.3 m high, real camera 47.6 deg, upside-down LiDAR.
# No search rule: the policy sees the depth image + the LiDAR ball (found, bearing, distance) and turns by itself.
# Balls 1-5 m, all around, from the start (no curriculum). Time penalty -1 / s while a ball is to be found.
# ---------------------------------------------------------------------------------------------------------------
from .mdp.obstacle import WalkerLidarObsActionCfg  # noqa: E402


@configclass
class Ball29hActionsCfg:
    walk = WalkerLidarObsActionCfg(policy_path=WALKER_POLICY, ranges=WALKER_RANGES)


def _ball29h(cfg):
    cfg.curriculum.ball_area = None
    cfg.commands.ball.half_angle_deg = 180.0
    cfg.commands.ball.height_range = (0.6, 1.3)
    _no_wait(cfg)
    _lidar(cfg, upside_down=True)
    _real_cam(cfg)
    for g in (cfg.observations.policy, cfg.observations.critic):
        g.lidar_ball = ObsTerm(func=lidar_ball_obs)
    cfg.rewards.seek_time = RewTerm(func=ball_seeking, weight=-10.0, params={"command_name": "ball"})


@configclass
class G1Ball29hEnvCfg(G1Ball29EnvCfg):
    actions: Ball29hActionsCfg = Ball29hActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _ball29h(self)


@configclass
class G1Ball29hEnvCfg_PLAY(G1Ball29EnvCfg_PLAY):
    actions: Ball29hActionsCfg = Ball29hActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _ball29h(self)


# ---------------------------------------------------------------------------------------------------------------
# ball29h2 (user 2026-12-21): ball29h from scratch again + walk the straight line to the ball. When a ball appears
# the line runs from the robot to it: reward speed toward the ball only while on the line and facing the ball,
# small penalty for being off the line; the critic gets the offset and the heading error.
# Balls in front first (curriculum), action std 0.5 (runner G1Ball29h2PPORunnerCfg), time penalty -2 / s.
# ---------------------------------------------------------------------------------------------------------------
def _ball29h2(cfg, train: bool):
    _ball29h(cfg)
    cfg.observations.critic.ball_line = ObsTerm(func=table_mdp.ball_line_obs, params={"command_name": "ball"})
    cfg.rewards.seek_time.weight = -2.0
    cfg.rewards.straight_walk = RewTerm(
        func=table_mdp.ball_straight_walk, weight=3.0,
        params={"max_speed": 1.0, "line_std": 0.3, "heading_std": 0.5, "command_name": "ball"},
    )
    cfg.rewards.line_dev = RewTerm(
        func=table_mdp.ball_line_deviation, weight=-1.0, params={"max_dev": 1.0, "command_name": "ball"}
    )
    if train:
        cfg.curriculum.ball_area = CurrTerm(
            func=table_mdp.BallCurriculum,
            params={
                "command_name": "ball",
                "levels": [(2.5, 30.0), (4.0, 30.0), (5.0, 45.0), (5.0, 90.0), (5.0, 135.0), (5.0, 180.0)],
                "promote_rate": 0.6,
                "target_balls": 2,  # promote at ~1.2 balls per 20 s episode
                "start_level": 0,
            },
        )


@configclass
class G1Ball29h2EnvCfg(G1Ball29EnvCfg):
    actions: Ball29hActionsCfg = Ball29hActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _ball29h2(self, train=True)


@configclass
class G1Ball29h2EnvCfg_PLAY(G1Ball29EnvCfg_PLAY):
    actions: Ball29hActionsCfg = Ball29hActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _ball29h2(self, train=False)


# ---------------------------------------------------------------------------------------------------------------
# ball29h3 (user 2026-12-21): ball29h2 from scratch, balls farther (2-7 m: room to speed up) and faster walking:
# straight-line reward full only at 1.5 m/s (walker max), time penalty -3 / s. Env spacing 16 m, ball area 7 m.
# The walker (walk29f, max 1.5 m/s) is unchanged.
# ---------------------------------------------------------------------------------------------------------------
def _ball29h3(cfg, train: bool):
    _ball29h2(cfg, train)
    cfg.scene.env_spacing = 16.0
    cfg.commands.ball.dist_range = (2.0, 7.0)
    cfg.commands.ball.area_radius = 7.0
    cfg.rewards.straight_walk.params["max_speed"] = 1.5
    cfg.rewards.seek_time.weight = -3.0
    if train:
        cfg.curriculum.ball_area.params["levels"] = [
            (3.5, 30.0), (5.0, 30.0), (7.0, 45.0), (7.0, 90.0), (7.0, 135.0), (7.0, 180.0)
        ]


@configclass
class G1Ball29h3EnvCfg(G1Ball29EnvCfg):
    actions: Ball29hActionsCfg = Ball29hActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _ball29h3(self, train=True)


@configclass
class G1Ball29h3EnvCfg_PLAY(G1Ball29EnvCfg_PLAY):
    actions: Ball29hActionsCfg = Ball29hActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        _ball29h3(self, train=False)
