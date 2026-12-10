"""G1 29-DoF velocity walking, trained from scratch (user's decision 2026-12-08).

walk29a = a faithful copy of Unitree's own Isaac Lab task "Unitree-G1-29dof-Velocity"
(unitree_rl_lab: tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py, mdp/rewards.py, mdp/curriculums.py,
agents/rsl_rl_ppo_cfg.py), on the official URDF ~/g1_description/urdf/g1_29dof.urdf (robots.G1_29DOF_CFG).

Differences forced by our setup (not design choices):
  * terrain: a flat plane; Unitree uses a terrain generator whose only sub-terrain is a flat mesh plane
  * the height scanner Unitree defines but never observes is left out
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .mdp import walk as W
from .robots import G1_29DOF_CFG

# Unitree's command limits (the curriculum widens lin x / y up to these; yaw stays at its start range)
UNITREE_VX = (-0.5, 1.0)
UNITREE_VY = (-0.3, 0.3)
UNITREE_WZ = (-0.2, 0.2)

FEET = ".*ankle_roll.*"


@configclass
class Walk29SceneCfg(InteractiveSceneCfg):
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
    )
    robot: ArticulationCfg = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0)
    )


@configclass
class Walk29ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class Walk29CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)),
    )


@configclass
class Walk29ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)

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
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.history_length = 5

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Walk29EventCfg:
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
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


_FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=FEET)
_FEET_BODY = SceneEntityCfg("robot", body_names=FEET)


@configclass
class Walk29RewardsCfg:
    # task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    # base
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=W.walk_energy, weight=-2e-5)
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*"])},
    )
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist.*"])}
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )
    # robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})
    # feet
    gait = RewTerm(
        func=W.unitree_feet_gait,
        weight=0.5,
        params={
            "period": 0.8,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": _FEET_SENSOR,
        },
    )
    feet_slide = RewTerm(func=mdp.feet_slide, weight=-0.2, params={"asset_cfg": _FEET_BODY, "sensor_cfg": _FEET_SENSOR})
    feet_clearance = RewTerm(
        func=W.foot_clearance,
        weight=1.0,
        params={"std": 0.05, "tanh_mult": 2.0, "target_height": 0.1, "asset_cfg": _FEET_BODY},
    )
    # other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])},
    )


@configclass
class Walk29TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class Walk29CurriculumCfg:
    lin_vel_cmd_levels = CurrTerm(
        func=W.unitree_lin_vel_cmd_levels,
        params={"reward_term_name": "track_lin_vel_xy", "lin_x_limit": UNITREE_VX, "lin_y_limit": UNITREE_VY},
    )


@configclass
class G1Walk29EnvCfg(ManagerBasedRLEnvCfg):
    """walk29a: Unitree-G1-29dof-Velocity as published by Unitree."""

    scene: Walk29SceneCfg = Walk29SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: Walk29ObservationsCfg = Walk29ObservationsCfg()
    actions: Walk29ActionsCfg = Walk29ActionsCfg()
    commands: Walk29CommandsCfg = Walk29CommandsCfg()
    rewards: Walk29RewardsCfg = Walk29RewardsCfg()
    terminations: Walk29TerminationsCfg = Walk29TerminationsCfg()
    events: Walk29EventCfg = Walk29EventCfg()
    curriculum: Walk29CurriculumCfg = Walk29CurriculumCfg()
    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class G1Walk29EnvCfg_PLAY(G1Walk29EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.lin_vel_cmd_levels = None
        r = self.commands.base_velocity.ranges
        r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = UNITREE_VX, UNITREE_VY, UNITREE_WZ


# ---------------------------------------------------------------------------------------------------------------
# Step 5, one change at a time, each fine-tuning the previous model.
# walk29b: forward speed up to 1.5 m/s. walk29a reached Unitree's limit vx 1.0 at it ~5500 (0.3 % falls, stops from
# 1.0 m/s without falling). The ranges start where walk29a ended (vx -0.5..1.0, vy +-0.3) and the same curriculum
# widens vx up to 1.5. Yaw stays at Unitree's +-0.1 (turning is the next step).
# ---------------------------------------------------------------------------------------------------------------
WALK29B_VX = (-0.5, 1.5)


@configclass
class G1Walk29bEnvCfg(G1Walk29EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        r = self.commands.base_velocity.ranges
        r.lin_vel_x, r.lin_vel_y = UNITREE_VX, UNITREE_VY
        self.curriculum.lin_vel_cmd_levels.params["lin_x_limit"] = WALK29B_VX


@configclass
class G1Walk29bEnvCfg_PLAY(G1Walk29EnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = WALK29B_VX


# walk29c: turning. walk29a/b were trained with Unitree's yaw range +-0.1 only and do not turn in place at all.
# Fine-tune walk29b: yaw range +-1.0 rad/s at once (no curriculum: walk5's yaw curriculum got stuck at +-0.3) and
# 20 % of the commands turn in place (vx = vy = 0, |wz| 0.2..1.0). Everything else as walk29b.
WALK29C_WZ = (-1.0, 1.0)


@configclass
class G1Walk29cEnvCfg(G1Walk29bEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        old = self.commands.base_velocity
        self.commands.base_velocity = W.TurnVelocityCommandCfg(
            asset_name=old.asset_name, resampling_time_range=old.resampling_time_range,
            rel_standing_envs=old.rel_standing_envs, rel_heading_envs=old.rel_heading_envs,
            heading_command=old.heading_command, debug_vis=old.debug_vis, ranges=old.ranges,
            rel_turn_envs=0.2, min_turn=0.2,
        )
        self.commands.base_velocity.ranges.ang_vel_z = WALK29C_WZ


@configclass
class G1Walk29cEnvCfg_PLAY(G1Walk29bEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.ang_vel_z = WALK29C_WZ


# walk29d: walk29c (yaw +-1.0, 20 % turn in place) still did not turn at all (0.0 rad/s at commands 0.2..1.0). Turning
# in place needs the hip yaw joints, and Unitree's joint_deviation_legs (-1.0) punishes hip yaw as hard as hip roll,
# while the yaw tracking reward (0.5) gains little. Fine-tune walk29c: hip yaw deviation -1.0 -> -0.2 in its own term
# (hip roll keeps -1.0), yaw tracking weight 0.5 -> 1.0 (same as linear tracking).
@configclass
class G1Walk29dEnvCfg(G1Walk29cEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"])
        self.rewards.joint_deviation_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1, weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])},
        )
        self.rewards.track_ang_vel_z.weight = 1.0


G1Walk29dEnvCfg_PLAY = G1Walk29cEnvCfg_PLAY


# walk29e: walk29d turns at 1.0 rad/s but is too slow on small commands (turn 0.5 -> 0.3, 0.2 -> 0; side-step 0.3 ->
# 0.1..0.17). With Unitree's tracking std 0.5 a 0.2 error still pays exp(-0.04/0.25) = 85 %. Fine-tune walk29d with a
# stricter std 0.25 for both tracking terms (0.2 error -> 53 %). Nothing else changes.
@configclass
class G1Walk29eEnvCfg(G1Walk29dEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy.params["std"] = 0.25
        self.rewards.track_ang_vel_z.params["std"] = 0.25
        # the stricter std lowers the tracking score, so the curriculum (widen at > 80 %) could not regrow vx from
        # 1.0 to 1.5: start at the full range walk29b/c/d reached
        self.commands.base_velocity.ranges.lin_vel_x = WALK29B_VX


G1Walk29eEnvCfg_PLAY = G1Walk29dEnvCfg_PLAY


# walk29f: walk29e fixed side-stepping (0.3 -> 0.30 / -0.27) but turning in place got worse (1.0 -> 0.58, 0.5 -> 0;
# training yaw error 0.33 -> 0.46). With std 0.25 a robot that does not turn gets almost the same (near-zero) yaw
# reward as one that half-turns, so there is little to climb. Fine-tune walk29e with the yaw std back at 0.5 (linear
# std stays 0.25).
@configclass
class G1Walk29fEnvCfg(G1Walk29eEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z.params["std"] = 0.5


G1Walk29fEnvCfg_PLAY = G1Walk29eEnvCfg_PLAY


# walk29g: walk29f is the best so far but drifts +0.10..0.15 rad/s when walking straight and over-turns while walking
# (0.2 -> 0.33). A 0.15 yaw error still pays 91 % with std 0.5. Fine-tune walk29f with the yaw std between walk29e
# (0.25, turning collapsed) and walk29f (0.5): 0.35 (0.15 error -> 83 %, 0.5 error -> 13 %).
@configclass
class G1Walk29gEnvCfg(G1Walk29fEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_ang_vel_z.params["std"] = 0.35


G1Walk29gEnvCfg_PLAY = G1Walk29fEnvCfg_PLAY


# walk29h: walk29f/g drift when walking straight (wz +0.10..0.15, walk29g also vy -0.06..-0.17) and tuning the yaw std
# did not fix it. Fine-tune walk29f (the best so far) with left-right mirror data augmentation in PPO
# (mdp/symmetry_g1.py, runner G1Walk29SymPPORunnerCfg). The env itself is exactly walk29f.
G1Walk29hEnvCfg = G1Walk29fEnvCfg
G1Walk29hEnvCfg_PLAY = G1Walk29fEnvCfg_PLAY
