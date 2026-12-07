"""G1 ball-touch task: in an empty field, find a floating ball with the head depth camera, touch it, stop and stand.

* Actor (pure vision): head depth image 128x80 + proprioception. It is never told where the ball is.
* Critic (training only): also the ball position in the robot frame, the touch gap, hold progress, ball count.
* The ball (r 0.10 m, center 0.8-1.1 m high) has no collision; touching is decided by distance (see mdp/ball.py).
  It is put 1-5 m from the robot; the curriculum widens the direction from the camera view (+-45 deg) to 360 deg.
* A ball is finished after touching it and standing still for 0.5 s. Then the next ball appears.
  BallTouch: 1 ball per episode (15 s). BallTouch5: 5 balls in a row (45 s).
* As fast as possible: time penalty every step, a bonus per ball, and a bonus = remaining time after the last ball.
* Gait: same gait / posture terms as the table-stand depth tasks (feet air time, feet slide, feet yaw, hip
  deviation, torso upright, ...) + heading toward the ball and a sideways-walking penalty (face where you walk).

All numbers are starting points to be tuned.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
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
from .table_stand_depth_env_cfg import DEPTH_CAMERA_HEAD, DEPTH_RANGE
from .table_stand_env_cfg import _OBS_JOINTS_CFG, FEET, LEG_JOINTS

from isaaclab_assets import G1_MINIMAL_CFG  # isort: skip

BALL_RADIUS = 0.10
BALL_CAM_PITCH_DEG = 20.0
"""Camera pitch for this task. 30 deg (table tasks) puts the top of the view only 1 deg below the horizon,
so a 1.1 m high ball 5 m away would be half out of view; at 20 deg the view spans +9 deg .. -49 deg, which still
shows a ball touching the palms (0.36 m ahead, 0.36 m below the camera, -45 deg)."""

_half = math.radians(BALL_CAM_PITCH_DEG) / 2
DEPTH_CAMERA_BALL = DEPTH_CAMERA_HEAD.replace(
    mesh_prim_paths=[
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="/World/ground", track_mesh_transforms=False),
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Ball", track_mesh_transforms=True),
    ],
    offset=DEPTH_CAMERA_HEAD.offset.replace(rot=(0.0, math.sin(_half), 0.0, math.cos(_half))),
)

# kinematic, no collision: only the camera sees it; moved by the ball command
BALL_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Ball",
    spawn=sim_utils.SphereCfg(
        radius=BALL_RADIUS,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.0)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 1.0)),
)


##
# Scene
##


@configclass
class BallTouchSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot = G1_MINIMAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    ball = BALL_CFG
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    depth_camera = DEPTH_CAMERA_BALL
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )


##
# MDP
##

EPISODE_S_1 = 15.0
EPISODE_S_5 = 45.0


@configclass
class CommandsCfg:
    ball = table_mdp.BallCommandCfg(
        resampling_time_range=(1.0e6, 1.0e6),
        ball_radius=BALL_RADIUS,
        num_balls=1,
        dist_range=(1.0, 5.0),
        half_angle_deg=180.0,
        height_range=(0.8, 1.1),
        area_radius=4.0,
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_JOINTS, scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor 1D input: proprioception only (no ball information, no remaining time), with noise."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, params={"asset_cfg": _OBS_JOINTS_CFG}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, params={"asset_cfg": _OBS_JOINTS_CFG}, noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class DepthCfg(ObsGroup):
        """Actor 2D input: depth image (N, 1, H, W)."""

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
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _OBS_JOINTS_CFG})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _OBS_JOINTS_CFG})
        actions = ObsTerm(func=mdp.last_action)
        # privileged
        ball = ObsTerm(func=table_mdp.ball_state, params={"command_name": "ball"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_height = ObsTerm(func=mdp.base_pos_z)
        feet_forces = ObsTerm(
            func=table_mdp.feet_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
            scale=0.01,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    depth: DepthCfg = DepthCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.0),
            "dynamic_friction_range": (0.4, 0.8),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    add_torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    # start near the env origin with a random heading (the ball command then places the ball around it)
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    hold_default_joints = EventTerm(func=table_mdp.hold_default_joint_targets, mode="reset")
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


_FEET_LR = SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)


@configclass
class RewardsCfg:
    # -- task: speed
    fall_penalty = RewTerm(func=mdp.is_terminated_term, weight=-200.0, params={"term_keys": ["fell", "torso_contact"]})
    ball_success = RewTerm(func=table_mdp.ball_success, weight=500.0, params={"command_name": "ball"})  # +10 / ball
    all_done_bonus = RewTerm(func=table_mdp.all_done_time_bonus, weight=25.0, params={"command_name": "ball"})
    time_penalty = RewTerm(func=mdp.is_alive, weight=-1.0)  # -1 per second
    ball_velocity = RewTerm(
        func=table_mdp.ball_velocity_tracking,
        weight=2.0,
        params={"max_speed": 1.0, "slow_gain": 2.0, "std": 0.3, "command_name": "ball"},
    )
    ball_progress = RewTerm(func=table_mdp.ball_progress, weight=2.0, params={"max_speed": 1.5, "command_name": "ball"})
    ball_heading = RewTerm(func=table_mdp.ball_heading_tracking, weight=2.0, params={"std": 0.5, "command_name": "ball"})
    lateral_walk = RewTerm(func=table_mdp.lateral_walk_far_ball, weight=-1.0, params={"far_gap": 0.6, "command_name": "ball"})
    # -- task: stop and stand at the ball
    penetration = RewTerm(func=table_mdp.ball_penetration, weight=-50.0, params={"free_depth": 0.02, "command_name": "ball"})
    stand_still = RewTerm(func=table_mdp.stand_still_near_ball, weight=-2.0, params={"near_gap": 0.1, "command_name": "ball"})
    feet_stance = RewTerm(
        func=table_mdp.feet_stance_near_ball,
        weight=-5.0,
        params={"near_gap": 0.15, "stance_width": 0.236, "command_name": "ball", "asset_cfg": _FEET_LR},
    )
    joint_deviation_stand = RewTerm(
        func=table_mdp.joint_deviation_near_ball,
        weight=-0.5,
        params={"near_gap": 0.1, "command_name": "ball", "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )
    # -- gait (same as the table-stand tasks)
    feet_air_time = RewTerm(
        func=table_mdp.feet_air_time_far_ball,
        weight=1.0,
        params={
            "far_gap": 0.3,
            "threshold": 0.4,
            "command_name": "ball",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        },
    )
    feet_yaw_align = RewTerm(
        func=table_mdp.feet_yaw_align_l2, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)}
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )
    joint_deviation_sagittal = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint", ".*_hip_pitch_joint"])},
    )
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.71})
    # -- regularization
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    torso_upright = RewTerm(
        func=table_mdp.body_upright_l2, weight=-5.0, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")}
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])},
    )
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2.0e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint"])},
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    all_balls_done = DoneTerm(func=table_mdp.all_balls_done, params={"command_name": "ball"})
    torso_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0},
    )
    fell = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.5})


@configclass
class CurriculumCfg:
    # (max distance m, half angle deg): first only balls the camera can see, then farther, then all around
    ball_area = CurrTerm(
        func=table_mdp.BallCurriculum,
        params={
            "command_name": "ball",
            "levels": [(2.5, 40.0), (3.5, 40.0), (5.0, 40.0), (5.0, 90.0), (5.0, 135.0), (5.0, 180.0)],
            "promote_rate": 0.7,
        },
    )


##
# Environments
##


@configclass
class BallTouchEnvCfg(ManagerBasedRLEnvCfg):
    """1 ball per episode."""

    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    scene: BallTouchSceneCfg = BallTouchSceneCfg(num_envs=1024, env_spacing=10.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = EPISODE_S_1
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class BallTouch5EnvCfg(BallTouchEnvCfg):
    """5 balls in a row; the episode ends after the 5th (or at 45 s)."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = EPISODE_S_5
        self.commands.ball.num_balls = 5


def _play(cfg):
    cfg.scene.num_envs = 16
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = None
    cfg.curriculum.ball_area = None  # full area: 1-5 m, all around


@configclass
class BallTouchEnvCfg_PLAY(BallTouchEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BallTouch5EnvCfg_PLAY(BallTouch5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# ball2: ball1 / ball5 finished no ball (2026-12-03). The -1/s time penalty made falling early pay (standing earned
# ~0), the heading reward (2.0) dominated (turn to the ball and stand), and nothing rewarded the last 0.2-0.4 m.
# Here: no time penalty, dense "closer is better" rewards like the table task (coarse tanh 1 m + fine 0.1 m),
# heading 2.0 -> 1.0 (sideways penalty kept), velocity tracking std 0.3 -> 0.5.
# ---------------------------------------------------------------------------------------------------------------
def _ball2(cfg):
    cfg.rewards.time_penalty = None
    cfg.rewards.ball_near = RewTerm(func=table_mdp.ball_near_tanh, weight=1.0, params={"std": 1.0, "command_name": "ball"})
    cfg.rewards.ball_touch_fine = RewTerm(
        func=table_mdp.ball_touch_fine, weight=3.0, params={"std": 0.1, "command_name": "ball"}
    )
    cfg.rewards.ball_heading.weight = 1.0
    cfg.rewards.ball_velocity.params["std"] = 0.5


@configclass
class BallTouch2EnvCfg(BallTouchEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball2(self)


@configclass
class BallTouch2x5EnvCfg(BallTouch5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball2(self)


@configclass
class BallTouch2EnvCfg_PLAY(BallTouch2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class BallTouch2x5EnvCfg_PLAY(BallTouch2x5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# ball3: ball2 also finished no ball: every episode stopped 0.15-0.18 m from the ball, because feet_stance (on only
# within 0.15 m) was a wall, and the gait was a lunge (left foot ~43 cm ahead). New, simpler rules (user, 2026-12-03):
#   * touching the ball (any proxy within 5 cm of its surface) finishes it at once, no standing still required
#   * the ball then disappears for 1 s (the robot should stop: reward for standing still), then the next ball appears
#   * training: endless balls in a 20 s episode (more balls = more reward = faster); play / eval: 5 balls, 45 s
# Rewards rebuilt from the minimum; nothing is gated by distance to the ball (no walls).
# ---------------------------------------------------------------------------------------------------------------
@configclass
class Ball3RewardsCfg(RewardsCfg):
    # -- removed (distance-gated walls, time penalty, heading, velocity profile)
    all_done_bonus = None
    time_penalty = None
    ball_velocity = None
    ball_heading = None
    penetration = None
    stand_still = None
    feet_stance = None
    joint_deviation_stand = None
    # -- task
    ball_success = RewTerm(func=table_mdp.ball_success, weight=1500.0, params={"command_name": "ball"})  # +30 / ball
    ball_near = RewTerm(func=table_mdp.ball_near_tanh, weight=1.0, params={"std": 1.0, "command_name": "ball"})
    ball_touch_fine = RewTerm(func=table_mdp.ball_touch_fine, weight=2.0, params={"std": 0.1, "command_name": "ball"})
    wait_still = RewTerm(func=table_mdp.wait_stand_still, weight=3.0, params={"std": 0.3, "command_name": "ball"})
    # -- gait (feet_slide, feet_yaw_align, hip / sagittal deviation, base height, regularization: as RewardsCfg)
    feet_air_time = RewTerm(
        func=table_mdp.feet_air_time_seek,
        weight=2.0,
        params={"threshold": 0.4, "command_name": "ball", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
    )
    feet_offset = RewTerm(func=table_mdp.feet_offset_ema, weight=-3.0, params={"tau": 1.0, "asset_cfg": _FEET_LR})
    lateral_walk = RewTerm(func=table_mdp.lateral_walk_far_ball, weight=-0.5, params={"far_gap": -1.0, "command_name": "ball"})
    # kept from RewardsCfg unchanged: fall_penalty -200, ball_progress 2.0


def _ball3_cmd(cfg, num_balls: int):
    b = cfg.commands.ball
    b.num_balls = num_balls
    b.touch_margin = 0.05
    b.max_penetration = 1.0  # any overlap counts
    b.hold_s = 0.0  # the touch itself finishes the ball
    b.still_lin = 1.0e3
    b.still_ang = 1.0e3
    b.wait_s = 1.0


@configclass
class BallTouch3EnvCfg(BallTouchEnvCfg):
    """Training: endless balls in 20 s; each touch -> 1 s wait (ball hidden) -> next ball."""

    rewards: Ball3RewardsCfg = Ball3RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        _ball3_cmd(self, num_balls=1000)
        self.curriculum.ball_area.params["target_balls"] = 3
        self.curriculum.ball_area.params["promote_rate"] = 0.7


@configclass
class BallTouch3EnvCfg_PLAY(BallTouch3EnvCfg):
    """Play / eval: 5 balls in a row (episode ends 1 s after the 5th touch), at most 45 s, full area."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = EPISODE_S_5
        _ball3_cmd(self, num_balls=5)
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# ball4: ball3 learned to dive at the ball: +30 at the touch, while falling cost only 200 * 0.02 = 4 (falls 99.8 %
# at it 3000, wait_still always 0). Now the +30 is paid when the 1 s wait after the touch ends and the robot is
# still standing (a fall ends the episode first), and a fall costs 2000 * 0.02 = 40 (more than one ball).
# ---------------------------------------------------------------------------------------------------------------
@configclass
class BallTouch4EnvCfg(BallTouch3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball4(self)


def _ball4(cfg):
    cfg.rewards.ball_success = RewTerm(
        func=table_mdp.ball_success_after_wait, weight=1500.0, params={"command_name": "ball"}
    )  # +30 / ball, after the wait
    cfg.rewards.fall_penalty.weight = -2000.0  # -40


@configclass
class BallTouch4EnvCfg_PLAY(BallTouch3EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ball4(self)


# ---------------------------------------------------------------------------------------------------------------
# ball5 (V5, from scratch): ball4b finished 5/5 balls in every eval episode, but hopped on the right foot (left foot
# never landed, 58 % airborne, 1.6 m/s) and never stopped in the wait. Every loophole seen so far is closed here:
#   gait : a foot in the air > 0.5 s, both feet in the air, speed > 1.2 m/s, feet < 15 cm apart are penalized;
#          progress capped at 1.0 m/s; base height -10 -> -20; anti-lunge and feet air time kept
#   task : the +30 needs standing still (< 0.3 m/s, < 0.5 rad/s) for 1 s after the touch (motion restarts the
#          wait); a touch with the pelvis tilted > 25 deg does not count; fall -40 kept
#   log  : per-episode left / right foot contact and flight fractions while moving, mean speed while waiting
# ---------------------------------------------------------------------------------------------------------------
_FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)


def _ball5(cfg):
    b = cfg.commands.ball
    b.wait_still_required = True
    b.wait_still_lin = 0.3
    b.wait_still_ang = 0.5
    b.max_tilt = math.radians(25.0)
    b.gait_metrics = True
    r = cfg.rewards
    r.ball_progress.params["max_speed"] = 1.0
    r.base_height.weight = -20.0
    r.foot_air_long = RewTerm(
        func=table_mdp.foot_air_too_long, weight=-5.0, params={"max_air": 0.5, "cap": 1.5, "sensor_cfg": _FEET_SENSOR}
    )
    r.flight = RewTerm(func=table_mdp.flight_phase, weight=-5.0, params={"sensor_cfg": _FEET_SENSOR})
    r.over_speed = RewTerm(func=table_mdp.speed_over_limit, weight=-2.0, params={"limit": 1.2})
    r.feet_close = RewTerm(func=table_mdp.feet_too_close, weight=-5.0, params={"min_width": 0.15, "asset_cfg": _FEET_LR})


@configclass
class BallTouchV5EnvCfg(BallTouch4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball5(self)


@configclass
class BallTouchV5EnvCfg_PLAY(BallTouch4EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ball5(self)


# ---------------------------------------------------------------------------------------------------------------
# ball6 (V6, from scratch): ball5 stopped at it 3021 with 0 balls, marching in place ~1.2 m from the ball
# (feet_air_time paid also without moving). User: "the less it moves after the touch, the more points".
#   * after a touch: fixed 1 s wait (no restart), then the next ball; paid 30 x mean stillness during the wait,
#     stillness = exp(-(v/0.3)^2 - (yaw_rate/1.0)^2): 0.1 m/s -> 0.9, 0.3 m/s -> 0.37, 1 m/s -> 0
#   * feet_air_time only while the base moves faster than 0.2 m/s
#   * everything else as ball5
# ---------------------------------------------------------------------------------------------------------------
def _ball6(cfg):
    b = cfg.commands.ball
    b.wait_still_required = False
    b.wait_score_std = 0.3
    b.wait_score_std_ang = 1.0
    cfg.rewards.ball_success = RewTerm(func=table_mdp.ball_success_graded, weight=1500.0, params={"command_name": "ball"})
    cfg.rewards.feet_air_time.params["min_speed"] = 0.2


@configclass
class BallTouchV6EnvCfg(BallTouchV5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball6(self)


@configclass
class BallTouchV6EnvCfg_PLAY(BallTouchV5EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ball6(self)


# ---------------------------------------------------------------------------------------------------------------
# ball7 (V7, from scratch): ball6 stopped at it 3024: walking now, but the left foot stayed on the ground 99 % while
# moving and only the right foot stepped (feet_air_time and foot_air_too_long both allow a planted foot). User chose
# a gait clock, as Unitree's G1 legged_gym:
#   * clock period 0.8 s; left foot should be on the ground in phase [0, 0.55), right foot half a period later
#   * policy and critic see sin / cos of the phase; (0, 0) during the 1 s wait (clock stopped = stand), restarts at 0
#   * reward: number of feet matching the clock (0..2) x 2.0 while the clock runs (synthetic: perfect 2.0, left
#     foot planted 1.55, both planted 1.1, right hop 1.45 per s before the weight); swing foot 8 cm high, -20
#   * feet_air_time removed (the term every gait loophole so far came through); everything else as ball6
# ---------------------------------------------------------------------------------------------------------------
GAIT_SWING_Z = 0.13  # ankle_roll_link z when standing is ~0.048 m: 0.13 = foot lifted ~8 cm


def _ball7(cfg):
    cfg.commands.ball.gait_period = 0.8
    cfg.commands.ball.gait_stance_frac = 0.55
    clock = ObsTerm(func=table_mdp.gait_clock, params={"command_name": "ball"})
    cfg.observations.policy.gait_clock = clock
    cfg.observations.critic.gait_clock = clock
    r = cfg.rewards
    r.feet_air_time = None
    r.gait_contact = RewTerm(
        func=table_mdp.gait_phase_contact, weight=2.0, params={"command_name": "ball", "sensor_cfg": _FEET_SENSOR}
    )
    r.swing_height = RewTerm(
        func=table_mdp.gait_swing_height,
        weight=-20.0,
        params={"height": GAIT_SWING_Z, "command_name": "ball", "sensor_cfg": _FEET_SENSOR, "asset_cfg": _FEET_LR},
    )


@configclass
class BallTouchV7EnvCfg(BallTouchV6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball7(self)


@configclass
class BallTouchV7EnvCfg_PLAY(BallTouchV6EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ball7(self)


# ---------------------------------------------------------------------------------------------------------------
# ball8 (V8, from scratch): ball7 stopped at it 3015: the clock fixed the gait (feet on the ground 55 % / 54 %, ~90 %
# in rhythm) but it stepped in place (~0.06 balls per episode from it 500 on): the clock reward ~3.6 per episode was
# paid in place, approaching the ball only ~0.13.
#   * clock reward x clamp(speed toward the ball / 0.3, 0, 1): 0 in place / backing off; full at >= 0.3 m/s toward it.
#     Early on the balls are within +-40 deg ahead, so plain walking forward in rhythm already pays (before vision works)
#   * log: mean speed toward the ball while seeking (Metrics/ball/approach_speed)
#   * everything else as ball7
# ---------------------------------------------------------------------------------------------------------------
def _ball8(cfg):
    cfg.rewards.gait_contact.params["approach_full"] = 0.3


@configclass
class BallTouchV8EnvCfg(BallTouchV7EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball8(self)


@configclass
class BallTouchV8EnvCfg_PLAY(BallTouchV7EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ball8(self)


# ---------------------------------------------------------------------------------------------------------------
# ball9 (V9, from scratch): ball8 stopped at it 1014: it learned to stand still (approach speed -0.01 m/s, flat since
# it 700); the distance reward 1 - tanh(gap / 1) x 1 was almost flat at 1-2.5 m (~0.1 per episode). User: "closer =
# more points, farther = more penalty":
#   * ball_near replaced by 2 x clamp(1 - gap / 2 m, -1, 1) per s: +2 touching, +1 at 1 m, 0 at 2 m, -1 at 3 m,
#     -2 from 4 m on; every metre closer = +1 per s. Worst case over a 20 s episode -40 = one fall (no reason to fall)
#   * everything else as ball8 (clock reward only while the distance shrinks)
# ---------------------------------------------------------------------------------------------------------------
def _ball9(cfg):
    cfg.rewards.ball_near = None
    cfg.rewards.ball_dist = RewTerm(
        func=table_mdp.ball_distance_linear,
        weight=2.0,
        params={"zero_dist": 2.0, "min_value": -1.0, "command_name": "ball"},
    )


@configclass
class BallTouchV9EnvCfg(BallTouchV8EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _ball9(self)


@configclass
class BallTouchV9EnvCfg_PLAY(BallTouchV8EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ball9(self)
