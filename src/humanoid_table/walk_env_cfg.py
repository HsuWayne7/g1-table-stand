"""Two-layer ball task, stage 1: G1 23-DoF blind walking skill that follows velocity commands.

Built on Isaac Lab's official flat G1 velocity task (G1FlatEnvCfg), changed to:
  * robot: Unitree's official G1 23-DoF (robots.G1_23DOF_CFG); the policy drives the 12 leg joints (action scale
    0.25 as Unitree), waist and arms are held at the default pose by their PD
  * commands: vx -0.5..1.5 m/s, vy +-0.3 m/s, yaw rate +-1 rad/s, resampled every 2-5 s (the upper layer will change
    commands at any time), 15 % zero command (stand)
  * gait clock 0.8 s (as Unitree / ball7): input sin / cos; reward = feet matching the clock while walking; with a
    zero command the clock stops, input (0, 0), reward both feet down + no drifting + default leg pose
  * policy input has no base linear velocity (not measured on the real robot); the critic gets it (privileged)
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

from . import mdp as table_mdp
from .mdp import walk as W
from isaaclab.sensors import ContactSensorCfg

from .robots import G1_23_FEET_PRIM, G1_23_TORSO_PRIM, G1_23DOF_CFG

LEG_JOINTS_23 = [
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
]
ARM_JOINTS_23 = [".*_shoulder_pitch_joint", ".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_elbow_joint", ".*_wrist_roll_joint"]
FEET_LR = ["left_ankle_roll_link", "right_ankle_roll_link"]
_FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=FEET_LR, preserve_order=True)
_FEET_BODY = SceneEntityCfg("robot", body_names=FEET_LR, preserve_order=True)
WALK_SWING_Z = 0.12  # ankle_roll_link z when standing 0.035 m (check_walk.py) -> foot lifted ~8 cm (checked in check_walk.py)
VX_RANGE = (-0.5, 1.5)
VY_RANGE = (-0.3, 0.3)
WZ_RANGE = (-1.0, 1.0)


@configclass
class WalkObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_clock = ObsTerm(func=W.walk_gait_clock, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_clock = ObsTerm(func=W.walk_gait_clock, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        base_height = ObsTerm(func=mdp.base_pos_z)
        feet_forces = ObsTerm(func=table_mdp.feet_contact_forces, params={"sensor_cfg": _FEET_SENSOR}, scale=0.01)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class G1WalkEnvCfg(G1FlatEnvCfg):
    observations: WalkObservationsCfg = WalkObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # -- robot
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.num_envs = 4096
        # contact sensors: the USD is nested (see robots.py) -> one sensor for the feet, one for the torso
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/" + G1_23_FEET_PRIM
        self.scene.torso_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/" + G1_23_TORSO_PRIM, history_length=3)
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg("torso_contact", body_names="torso_link")
        self.actions.joint_pos.joint_names = LEG_JOINTS_23
        self.actions.joint_pos.scale = 0.25
        # -- commands
        c = W.GaitVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(2.0, 5.0),
            rel_standing_envs=0.15,
            rel_heading_envs=0.0,
            heading_command=False,
            debug_vis=True,
            ranges=W.GaitVelocityCommandCfg.Ranges(lin_vel_x=VX_RANGE, lin_vel_y=VY_RANGE, ang_vel_z=WZ_RANGE),
        )
        self.commands.base_velocity = c
        # -- events: hold waist / arms at the default pose, torso mass +-, friction range, pushes
        self.events.hold_default_joints = EventTerm(func=table_mdp.hold_default_joint_targets, mode="reset")
        self.events.physics_material.params["static_friction_range"] = (0.4, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.4, 0.8)
        self.events.add_torso_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_distribution_params": (-1.0, 3.0),
                "operation": "add",
            },
        )
        # -- rewards (official G1 flat values kept unless changed here)
        r = self.rewards
        r.feet_air_time = None  # replaced by the gait clock (air time was gamed in ball4 / 5 / 6)
        r.gait_contact = RewTerm(
            func=W.walk_gait_contact, weight=0.5, params={"command_name": "base_velocity", "sensor_cfg": _FEET_SENSOR}
        )
        r.swing_height = RewTerm(
            func=W.walk_swing_height,
            weight=-20.0,
            params={"height": WALK_SWING_Z, "command_name": "base_velocity", "sensor_cfg": _FEET_SENSOR, "asset_cfg": _FEET_BODY},
        )
        r.stand_feet = RewTerm(
            func=W.stand_feet_contact, weight=0.5, params={"command_name": "base_velocity", "sensor_cfg": _FEET_SENSOR}
        )
        r.stand_motion = RewTerm(func=W.stand_still_motion, weight=-2.0, params={"command_name": "base_velocity"})
        r.stand_pose = RewTerm(
            func=W.stand_joint_deviation,
            weight=-0.5,
            params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS_23)},
        )
        r.feet_slide.params["sensor_cfg"] = _FEET_SENSOR
        r.feet_slide.params["asset_cfg"] = _FEET_BODY
        r.feet_close = RewTerm(func=table_mdp.feet_too_close, weight=-5.0, params={"min_width": 0.15, "asset_cfg": _FEET_BODY})
        r.base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.76})
        r.joint_deviation_arms.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=ARM_JOINTS_23)
        r.joint_deviation_fingers = None
        r.joint_deviation_torso.params["asset_cfg"] = SceneEntityCfg("robot", joint_names="waist_yaw_joint")
        # -- terminations: torso on the ground or tilted > 1 rad
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


@configclass
class G1WalkEnvCfg_PLAY(G1WalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


# ---------------------------------------------------------------------------------------------------------------
# walk2: walk1 stopped at it 1009 (72 % falls, 0.92 m/s tracking error, hops when the command is zero). Rebuilt on
# Unitree's own G1 velocity recipe (unitree_rl_lab tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py), adapted:
#   * command curriculum: ranges start at +-0.1 and widen by 0.1 when tracking > 80 % (limits vx -0.5..1.5,
#     vy +-0.3, wz +-1.0; Unitree: vx 1.0, wz 0.2 without a yaw curriculum), resampled every 10 s, 10 % stand
#   * all 23 joints driven (scale 0.25); 5-frame observation history, ang vel x0.2, joint vel x0.05
#   * reset standing still (no random base velocity), joint velocity +-1; push +-0.5 m/s every 5 s
#   * Unitree's rewards (alive, orientation -5, action rate -0.05, foot clearance, undesired contacts, energy ...),
#     gait clock kept (0.5, only while walking), light stand rewards for a zero command
#   * terminations: tilt > 0.8 rad, pelvis below 0.2 m
# ---------------------------------------------------------------------------------------------------------------
from isaaclab.managers import CurriculumTermCfg as CurrTerm  # noqa: E402

WALK2_VX = (-0.5, 1.5)
WALK2_VY = (-0.3, 0.3)
WALK2_WZ = (-1.0, 1.0)


@configclass
class Walk2ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_clock = ObsTerm(func=W.walk_gait_clock, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_clock = ObsTerm(func=W.walk_gait_clock, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Walk2RewardsCfg:
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z = RewTerm(func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.5})
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=W.walk_energy, weight=-2.0e-5)
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS_23)}
    )
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist.*"])}
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})
    gait = RewTerm(func=W.walk_gait_contact, weight=0.5, params={"command_name": "base_velocity", "sensor_cfg": _FEET_SENSOR})
    feet_slide = RewTerm(func=mdp.feet_slide, weight=-0.2, params={"sensor_cfg": _FEET_SENSOR, "asset_cfg": _FEET_BODY})
    feet_clearance = RewTerm(
        func=W.foot_clearance, weight=1.0, params={"std": 0.05, "tanh_mult": 2.0, "target_height": 0.1, "asset_cfg": _FEET_BODY}
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])},
    )
    # zero command: stand still (ours, light; the upper layer stops the robot with a zero command)
    stand_feet = RewTerm(func=W.stand_feet_contact, weight=0.25, params={"command_name": "base_velocity", "sensor_cfg": _FEET_SENSOR})
    stand_motion = RewTerm(func=W.stand_still_motion, weight=-1.0, params={"command_name": "base_velocity"})
    stand_pose = RewTerm(
        func=W.stand_joint_deviation,
        weight=-0.3,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS_23)},
    )


@configclass
class Walk2TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class G1Walk2EnvCfg(G1WalkEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations = Walk2ObservationsCfg()
        self.rewards = Walk2RewardsCfg()
        self.terminations = Walk2TerminationsCfg()
        # all 23 joints, as Unitree
        self.actions.joint_pos.joint_names = [".*"]
        self.actions.joint_pos.scale = 0.25
        # commands: start tiny, widened by the curriculum
        c = self.commands.base_velocity
        c.resampling_time_range = (10.0, 10.0)
        c.rel_standing_envs = 0.10
        c.ranges.lin_vel_x = (-0.1, 0.1)
        c.ranges.lin_vel_y = (-0.1, 0.1)
        c.ranges.ang_vel_z = (-0.1, 0.1)
        self.curriculum.cmd_levels = CurrTerm(
            func=W.vel_cmd_levels,
            params={
                "command_name": "base_velocity",
                "lin_term": "track_lin_vel_xy",
                "ang_term": "track_ang_vel_z",
                "lin_x_limit": WALK2_VX,
                "lin_y_limit": WALK2_VY,
                "ang_limit": WALK2_WZ,
            },
        )
        # events
        self.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (-1.0, 1.0)
        self.events.physics_material.params["static_friction_range"] = (0.3, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.3, 1.0)
        self.events.push_robot.interval_range_s = (5.0, 5.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}
        self.episode_length_s = 20.0


@configclass
class G1Walk2EnvCfg_PLAY(G1Walk2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.curriculum.cmd_levels = None
        c = self.commands.base_velocity
        c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z = WALK2_VX, WALK2_VY, WALK2_WZ


# ---------------------------------------------------------------------------------------------------------------
# walk3: fine-tune walk2b (model_5100). walk2b tracks vx/vy well up to 1.5 m/s with 0 falls, but turns only
# ~0.1 rad/s (the yaw curriculum never promoted) and falls when the command switches from moving to zero
# (64/64 after fwd 1.0 + turn 0.5). Changes: full command ranges from the start (no curriculum, yaw +-1), commands
# resampled every 2-5 s with 25 % zero commands, so turning and stopping from motion happen often.
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk3EnvCfg(G1Walk2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum.cmd_levels = None
        c = self.commands.base_velocity
        c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z = WALK2_VX, WALK2_VY, WALK2_WZ
        c.resampling_time_range = (2.0, 5.0)
        c.rel_standing_envs = 0.25


@configclass
class G1Walk3EnvCfg_PLAY(G1Walk2EnvCfg_PLAY):
    pass


# ---------------------------------------------------------------------------------------------------------------
# walk4: walk3 failed (falls on purpose on a zero command, no termination penalty; still no turning). Fine-tune
# walk2b model_5100 again with walk3's commands (full ranges, every 2-5 s) and:
#   * termination penalty -200 (as Isaac Lab's G1 rough task), so falling never beats the stand penalties
#   * hip yaw deviation -1.0 -> -0.1 (turning on the spot needs hip yaw); hip roll stays -1.0
#   * 20 % zero commands
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk4EnvCfg(G1Walk3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = 0.20
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"])
        self.rewards.joint_deviation_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])}
        )


@configclass
class G1Walk4EnvCfg_PLAY(G1Walk2EnvCfg_PLAY):
    pass


# ---------------------------------------------------------------------------------------------------------------
# walk5: fine-tune walk2b model_5100 to turn in place. walk3 / walk4 (full yaw range at once, commands every
# 2-5 s, more standing) broke within 300 it for an unknown reason, so walk2's settings are kept (commands every
# 10 s, 10 % stand) and only these change:
#   * yaw curriculum judged per second alive (walk2's per-episode sum was cut by falls): +-0.3 -> up to +-1.0
#   * 20 % of commands turn in place (vx = vy = 0, |wz| >= 0.2 so the gait clock runs)
#   * hip yaw deviation -1.0 -> -0.2 (hip roll stays -1.0)
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk5EnvCfg(G1Walk2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.ranges.lin_vel_x, c.ranges.lin_vel_y = WALK2_VX, WALK2_VY
        c.ranges.ang_vel_z = (-0.3, 0.3)
        c.rel_turn_envs = 0.20
        self.curriculum.cmd_levels = None
        self.curriculum.yaw_levels = CurrTerm(
            func=W.yaw_cmd_levels,
            params={"command_name": "base_velocity", "ang_term": "track_ang_vel_z", "ang_limit": WALK2_WZ},
        )
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"])
        self.rewards.joint_deviation_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1, weight=-0.2, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])}
        )


@configclass
class G1Walk5EnvCfg_PLAY(G1Walk2EnvCfg_PLAY):
    pass


# ---------------------------------------------------------------------------------------------------------------
# walk5b: fine-tune walk5 (model_6599). walk5 was stable but turned only 0.25 rad/s at a 1.0 command and the yaw
# curriculum stayed at +-0.3: with std 0.5 not turning at a 0.3 command still earns 70 % of the yaw reward.
# Only the yaw tracking reward changes: std 0.5 -> 0.25 (not turning at 0.3 earns 24 %), weight 0.5 -> 1.0.
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk5bEnvCfg(G1Walk5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z.weight = 1.0
        self.rewards.track_ang_vel_z.params["std"] = 0.25


# ---------------------------------------------------------------------------------------------------------------
# walk6: balance first. walk5b falls forward (both hip pitches flex) 0.4 s after the command drops from 1.0 m/s to
# zero: the gait clock stopped and the stand rewards (both feet down, no motion, default pose) started at once while
# the body still moved at 1 m/s. User's rule: on key release keep balance first, plant both feet only after that.
#   * balance_first: after a zero command the gait clock and gait rewards keep running and the stand rewards stay
#     off until the measured speed is below 0.2 m/s and 0.3 rad/s
#   * termination penalty -200
#   * commands every 5-10 s, 20 % zero (sudden, no ramp), so stops from motion happen more often
# Fine-tunes walk5b (model_8099); everything else as walk5b.
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk6EnvCfg(G1Walk5bEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.balance_first = True
        c.settle_lin = 0.2
        c.settle_ang = 0.3
        c.resampling_time_range = (5.0, 10.0)
        c.rel_standing_envs = 0.20
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class G1Walk6EnvCfg_PLAY(G1Walk2EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.balance_first = True
        self.commands.base_velocity.settle_lin = 0.2
        self.commands.base_velocity.settle_ang = 0.3


# ---------------------------------------------------------------------------------------------------------------
# walk6b: walk6 (stopped at it 8400) balanced well (0.1 % falls) but only ~10 % of the robots with a zero command
# ever reached stand mode: stepping in place sways the pelvis above 0.2 m/s at times, so the instantaneous speed
# never counted as slow and the robot kept stepping. The speeds are now judged on their mean over one gait period
# (0.8 s). Fine-tunes walk6 model_8400; everything else as walk6.
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk6bEnvCfg(G1Walk6EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.settle_window = 0.8


@configclass
class G1Walk6bEnvCfg_PLAY(G1Walk6EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.settle_window = 0.8


# ---------------------------------------------------------------------------------------------------------------
# walk6c: walk6b (stopped at it 8700) still almost never stood (0-3 % of the ~16 % zero commands) and its stand
# rewards kept falling: stepping after a zero command earned the gait reward (+0.5) and avoided the stand penalties,
# so it kept its mean speed above 0.2 m/s. The gait reward now needs a commanded motion: after a zero command the
# clock still runs (it may step to keep balance) but stepping earns nothing; standing (+0.25 both feet) is the only
# extra reward. Fine-tunes walk6b model_8700; everything else as walk6b.
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Walk6cEnvCfg(G1Walk6bEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.gait.params["only_when_commanded"] = True
