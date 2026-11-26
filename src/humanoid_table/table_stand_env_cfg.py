"""End-to-end G1 table-stand task (approach 3): walk to a fixed stand point in front of a table, face it, stop, stand.

The policy outputs leg joint position offsets (PD control). Torso, arms and fingers are not actuated by the policy
and are held at their default angles. Built from the same pieces as Isaac-Velocity-Flat-G1-v0, but without the
velocity command. All numbers are starting points to be tuned.
"""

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
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_physx.physics import PhysxCfg

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from . import mdp as table_mdp
from .scene_cfg import STAND_POS_XY, STAND_YAW, TABLE_CONTACT_BODIES, TableObjectsCfg

from isaaclab_assets import G1_MINIMAL_CFG  # isort: skip

EPISODE_S = 20.0

LEG_JOINTS = [
    ".*_hip_yaw_joint",
    ".*_hip_roll_joint",
    ".*_hip_pitch_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
]
"""Joints driven by the policy (12)."""

OBS_JOINTS = LEG_JOINTS + ["torso_joint", ".*_shoulder_.*_joint", ".*_elbow_.*_joint"]
"""Joints the policy observes: legs, torso, arms (no fingers)."""

FEET = ".*_ankle_roll_link"


##
# Scene
##


@configclass
class TableStandSceneCfg(TableObjectsCfg):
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
    # all robot bodies vs everything (ground + table): feet air time, torso contact
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )


##
# MDP
##


@configclass
class CommandsCfg:
    # Fixed goal: the stand point, facing the table. Never resampled within an episode.
    pose_command = mdp.UniformPose2dCommandCfg(
        asset_name="robot",
        simple_heading=False,
        resampling_time_range=(1.0e6, 1.0e6),
        debug_vis=True,
        position_success_threshold=0.3,
        ranges=mdp.UniformPose2dCommandCfg.Ranges(
            pos_x=(STAND_POS_XY[0], STAND_POS_XY[0]),
            pos_y=(STAND_POS_XY[1], STAND_POS_XY[1]),
            heading=(STAND_YAW, STAND_YAW),
        ),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=LEG_JOINTS, scale=0.5, use_default_offset=True
    )


_OBS_JOINTS_CFG = SceneEntityCfg("robot", joint_names=OBS_JOINTS)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor: only what a real robot can measure (plus external localization for the goal), with noise."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        goal = ObsTerm(
            func=table_mdp.goal_pose_rel,
            params={"command_name": "pose_command"},
            noise=Unoise(n_min=-0.02, n_max=0.02),
        )
        remaining_time = ObsTerm(func=mdp.remaining_time_s, scale=1.0 / EPISODE_S)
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
    class CriticCfg(ObsGroup):
        """Critic: same terms without noise, plus privileged information."""

        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        goal = ObsTerm(func=table_mdp.goal_pose_rel, params={"command_name": "pose_command"})
        remaining_time = ObsTerm(func=mdp.remaining_time_s, scale=1.0 / EPISODE_S)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": _OBS_JOINTS_CFG})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": _OBS_JOINTS_CFG})
        actions = ObsTerm(func=mdp.last_action)
        # privileged
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_height = ObsTerm(func=mdp.base_pos_z)
        feet_forces = ObsTerm(
            func=table_mdp.feet_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)},
            scale=0.01,
        )
        # TODO(v2): per-env friction / mass randomization values

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    # startup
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
    # reset
    reset_base = EventTerm(
        func=table_mdp.reset_root_around_goal,
        mode="reset",
        params={"radius_range": (0.5, 1.5), "keep_out_margin": 0.4},
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )
    # torso/arms/fingers have no action term -> keep their PD targets at the default pose
    hold_default_joints = EventTerm(func=table_mdp.hold_default_joint_targets, mode="reset")
    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    # -- task
    fall_penalty = RewTerm(
        func=mdp.is_terminated_term, weight=-200.0, params={"term_keys": ["fell", "torso_contact"]}
    )
    table_penalty = RewTerm(func=mdp.is_terminated_term, weight=-100.0, params={"term_keys": "table_contact"})
    goal_velocity = RewTerm(
        func=table_mdp.goal_velocity_tracking,
        weight=2.0,
        params={"max_speed": 0.8, "std": 0.3, "command_name": "pose_command"},
    )
    heading_track = RewTerm(
        func=table_mdp.heading_tracking,
        weight=0.5,
        params={"near_dist": 0.5, "std": 0.5, "command_name": "pose_command"},
    )
    position_coarse = RewTerm(
        func=table_mdp.position_tanh, weight=1.0, params={"std": 2.0, "command_name": "pose_command"}
    )
    position_progress = RewTerm(
        func=table_mdp.position_progress, weight=2.0, params={"max_speed": 1.0, "command_name": "pose_command"}
    )
    position_final = RewTerm(
        func=table_mdp.position_final_window,
        weight=2.0,
        params={"std": 0.5, "window_s": 2.0, "command_name": "pose_command"},
    )
    # always-on precision reward (window = whole episode): 0.80 at 5 cm, 0.10 at 30 cm
    position_fine = RewTerm(
        func=table_mdp.position_final_window,
        weight=2.0,
        params={"std": 0.1, "window_s": EPISODE_S, "command_name": "pose_command"},
    )
    heading_near = RewTerm(
        func=table_mdp.heading_error_near, weight=-0.5, params={"near_dist": 0.5, "command_name": "pose_command"}
    )
    stand_still_near = RewTerm(
        func=table_mdp.stand_still_near, weight=-1.0, params={"near_dist": 0.08, "command_name": "pose_command"}
    )
    # back to the default stance in the last 3 s (time-gated, no distance "wall")
    joint_deviation_final = RewTerm(
        func=table_mdp.joint_deviation_final_window,
        weight=-0.5,
        params={"window_s": 3.0, "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )
    # feet side by side near the goal (default pose: dx 0 cm, width 23.6 cm, measured)
    feet_stance = RewTerm(
        func=table_mdp.feet_stance_near,
        weight=-5.0,
        params={
            "near_dist": 0.3,
            "stance_width": 0.236,
            "command_name": "pose_command",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
        },
    )
    feet_air_time = RewTerm(
        func=table_mdp.feet_air_time_far,
        weight=0.75,
        params={
            "far_dist": 0.3,
            "threshold": 0.4,
            "command_name": "pose_command",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
        },
    )
    # -- posture: keep the pelvis at the default standing height (0.710 m, measured) and the knees/hips near default
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.71})
    joint_deviation_sagittal = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint", ".*_hip_pitch_joint"])},
    )
    # -- regularization (values from Isaac-Velocity-Flat-G1-v0)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    feet_yaw_align = RewTerm(
        func=table_mdp.feet_yaw_align_l2, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)}
    )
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
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET),
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"])},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    table_contact = DoneTerm(
        func=table_mdp.table_contact,
        params={"sensor_names": [f"table_contact_{b}" for b in TABLE_CONTACT_BODIES], "threshold": 1.0},
    )
    torso_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0},
    )
    fell = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.5})


@configclass
class CurriculumCfg:
    start_radius = CurrTerm(
        func=table_mdp.StartRadiusCurriculum,
        params={
            "event_term": "reset_base",
            "reward_term": "position_final",
            "command_name": "pose_command",
            "radius_start": (0.5, 1.5),
            "radius_step": 0.5,
            "radius_max": 4.0,
            "success_dist": 0.5,
            "promote_rate": 0.8,
            "std_start": 0.5,
            "std_end": 0.25,
        },
    )


##
# Environment
##


@configclass
class TableStandEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))
    scene: TableStandSceneCfg = TableStandSceneCfg(num_envs=2048, env_spacing=8.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = EPISODE_S
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class TableStandEnvCfg_PLAY(TableStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)
