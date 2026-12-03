"""Depth-image version ("pure vision"): the student policy sees only a head depth image + proprioception.

Trained by distillation (student imitates a teacher):
* teacher = vis1 policy (simulated table detector + odometry), observation group ``policy`` (training only)
* student = CNN on the depth image (group ``depth``) + proprioception without any goal information (group ``student``)

Depth camera: ray-cast (no rendering) D435-like camera on ``head_link``, pitched down 30 deg, HFOV 87 deg,
VFOV 58 deg, 64x40 pixels, sees the floor, the table and the cube (not the robot itself).
"""

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import MultiMeshRayCasterCameraCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from . import mdp as table_mdp
from .table_stand_env_cfg import EPISODE_S, _OBS_JOINTS_CFG, TableStandSceneCfg
from .table_stand_vision_env_cfg import TableStandVisionEnvCfg

CAM_PITCH_DEG = 30.0  # downward pitch of the head camera (assumption, not measured on the real G1)
CAM_W, CAM_H = 64, 40
DEPTH_RANGE = (0.3, 6.0)

_half = math.radians(CAM_PITCH_DEG) / 2
DEPTH_CAMERA = MultiMeshRayCasterCameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/head_link",
    mesh_prim_paths=[
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="/World/ground", track_mesh_transforms=False),
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Table", track_mesh_transforms=False),
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Cube", track_mesh_transforms=False),
    ],
    # world convention: forward +X, up +Z; rotation about +Y by +pitch tilts the view down. Quaternion is (x, y, z, w).
    offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
        pos=(0.05, 0.0, 0.0), rot=(0.0, math.sin(_half), 0.0, math.cos(_half)), convention="world"
    ),
    pattern_cfg=patterns.PinholeCameraPatternCfg(
        focal_length=1.0,
        horizontal_aperture=2 * math.tan(math.radians(87.0 / 2)),
        vertical_aperture=2 * math.tan(math.radians(58.0 / 2)),
        width=CAM_W,
        height=CAM_H,
    ),
    data_types=["distance_to_image_plane"],
    max_distance=DEPTH_RANGE[1],
    depth_clipping_behavior="zero",
    update_period=0.0,  # every policy step (50 Hz); the real D435 runs at 30-90 Hz
)


@configclass
class TableStandDepthSceneCfg(TableStandSceneCfg):
    depth_camera = DEPTH_CAMERA


@configclass
class StudentProprioCfg(ObsGroup):
    """Student 1D inputs: proprioception only (no goal), same noise as the actor groups."""

    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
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
class DepthImageCfg(ObsGroup):
    """Student 2D input: depth image (N, 1, H, W)."""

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
class TableStandDepthEnvCfg(TableStandVisionEnvCfg):
    scene: TableStandDepthSceneCfg = TableStandDepthSceneCfg(num_envs=1024, env_spacing=8.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.student = StudentProprioCfg()
        self.observations.depth = DepthImageCfg()
        # the teacher is already good at all distances: full start range, no curriculum
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (0.5, 4.0)


@configclass
class TableStandDepthEnvCfg_PLAY(TableStandDepthEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.student.enable_corruption = False
        self.events.push_robot = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)


@configclass
class TableStandDepthPPOEnvCfg(TableStandVisionEnvCfg):
    """Same depth camera + student obs, but for PPO from scratch: keep vis1's start-radius curriculum."""

    scene: TableStandDepthSceneCfg = TableStandDepthSceneCfg(num_envs=1024, env_spacing=8.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.student = StudentProprioCfg()
        self.observations.depth = DepthImageCfg()


@configclass
class TableStandDepthPPOEnvCfg_PLAY(TableStandDepthPPOEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.student.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)


# ---------------------------------------------------------------------------------------------------------------
# DepthWall: same as DepthPPO plus a wall behind the table. Without it the box-shaped table looks identical from
# the front and the back in a depth image (the 5 cm cube is < 1 pixel), so the policy sometimes went to the far side.
# ---------------------------------------------------------------------------------------------------------------
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402

from .scene_cfg import TABLE_CENTER_XY, TABLE_SIZE  # noqa: E402

WALL_GAP = 0.1  # distance from the table's far edge to the wall
WALL_SIZE = (0.1, 3.0, 1.5)  # thickness (x), width (y), height (z)
WALL_X = TABLE_CENTER_XY[0] + TABLE_SIZE[0] / 2 + WALL_GAP + WALL_SIZE[0] / 2
SPAWN_MAX_X = WALL_X - WALL_SIZE[0] / 2 - 0.4  # robots never start behind / inside the wall

DEPTH_CAMERA_WALL = DEPTH_CAMERA.replace(
    mesh_prim_paths=DEPTH_CAMERA.mesh_prim_paths
    + [MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Wall", track_mesh_transforms=False)]
)


@configclass
class TableStandDepthWallSceneCfg(TableStandSceneCfg):
    # static collider (no rigid body): never moves
    wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall",
        spawn=sim_utils.CuboidCfg(
            size=WALL_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.7, 0.75)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(WALL_X, TABLE_CENTER_XY[1], WALL_SIZE[2] / 2)),
    )
    depth_camera = DEPTH_CAMERA_WALL


@configclass
class TableStandDepthWallEnvCfg(TableStandDepthPPOEnvCfg):
    scene: TableStandDepthWallSceneCfg = TableStandDepthWallSceneCfg(num_envs=1024, env_spacing=8.0)

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base.params["max_x"] = SPAWN_MAX_X


@configclass
class TableStandDepthWallEnvCfg_PLAY(TableStandDepthWallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.student.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)


# ---------------------------------------------------------------------------------------------------------------
# DepthCube: no wall; the policy must tell the table's front from its back by the cube (near the front edge).
# Fixes the camera height: in g1_minimal.usd the head_link frame is at the pelvis (0.74 m), so DEPTH_CAMERA above
# (used by Depth / DepthPPO / DepthWall, kept for reproducibility) actually sat at waist height and could not see
# the table top. Here the camera is offset to the face (~1.17 m; head mesh spans 1.05-1.25 m, front face x=0.064).
# Checked (no noise): at 128x80, pitch 30 deg the cube covers 2-8 px at 1-3 m; at 64x40 only within 1 m;
# at pitch 48 deg the table leaves the view beyond ~2 m.
# ---------------------------------------------------------------------------------------------------------------
HEAD_CAM_POS = (0.06, 0.0, 0.43)  # from head_link (= pelvis) frame; z=0.43 is from memory of the G1 URDF, roughly checked
CUBE_CAM_W, CUBE_CAM_H = 128, 80

DEPTH_CAMERA_HEAD = DEPTH_CAMERA.replace(
    offset=DEPTH_CAMERA.offset.replace(pos=HEAD_CAM_POS),  # same 30 deg downward pitch
    pattern_cfg=DEPTH_CAMERA.pattern_cfg.replace(width=CUBE_CAM_W, height=CUBE_CAM_H),
)


@configclass
class TableStandDepthCubeSceneCfg(TableStandSceneCfg):
    depth_camera = DEPTH_CAMERA_HEAD


@configclass
class TableStandDepthCubeEnvCfg(TableStandDepthPPOEnvCfg):
    scene: TableStandDepthCubeSceneCfg = TableStandDepthCubeSceneCfg(num_envs=1024, env_spacing=8.0)


@configclass
class TableStandDepthCubeEnvCfg_PLAY(TableStandDepthCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.student.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubePath: DepthCube + "around-the-table path" rewards (mdp/path.py). Walk up to the table first, then move
# along its edge (facing the table, so the cube stays in view) to the stand point. Only the four approach rewards
# change; observations, network and everything else are the same as DepthCube (so cube1 can be resumed).
# ---------------------------------------------------------------------------------------------------------------
@configclass
class TableStandDepthCubePathEnvCfg(TableStandDepthCubeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.goal_velocity.func = table_mdp.path_velocity_tracking
        self.rewards.heading_track.func = table_mdp.path_heading_tracking
        self.rewards.position_coarse.func = table_mdp.path_position_tanh
        self.rewards.position_progress.func = table_mdp.path_position_progress


@configclass
class TableStandDepthCubePathEnvCfg_PLAY(TableStandDepthCubePathEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.student.enable_corruption = False
        self.events.push_robot = None
        self.curriculum.start_radius = None
        self.events.reset_base.params["radius_range"] = (1.0, 4.0)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubeBack{20,10,05}: DepthCubePath + bigger cube + more side/back starts, trained in three stages
# (20 cm -> 10 cm -> 5 cm, each resumed from the previous one).
# Why: path1 could not tell front from back (eval: 0% success from behind). In the policy input a 5 cm cube
# changes the normalized depth by only ~0.01, smaller than the noise / dropout, so the CNN ignores it.
# A big cube first teaches the CNN to look at the cube; then it is shrunk back to the real 5 cm.
# ---------------------------------------------------------------------------------------------------------------
from .scene_cfg import CUBE_CFG, CUBE_POS  # noqa: E402

BEHIND_PROB = 0.5  # fraction of episodes forced to start beside / behind the table


def _cube_of_size(size: float):
    """CUBE_CFG with edge length ``size``, same center xy, resting on the table top."""
    return CUBE_CFG.replace(
        spawn=CUBE_CFG.spawn.replace(size=(size, size, size)),
        init_state=CUBE_CFG.init_state.replace(pos=(CUBE_POS[0], CUBE_POS[1], TABLE_SIZE[2] + size / 2)),
    )


@configclass
class TableStandDepthCube20SceneCfg(TableStandDepthCubeSceneCfg):
    cube = _cube_of_size(0.20)


@configclass
class TableStandDepthCube10SceneCfg(TableStandDepthCubeSceneCfg):
    cube = _cube_of_size(0.10)


def _play(cfg):
    cfg.scene.num_envs = 16
    cfg.observations.policy.enable_corruption = False
    cfg.observations.student.enable_corruption = False
    cfg.events.push_robot = None
    cfg.curriculum.start_radius = None
    cfg.events.reset_base.params["radius_range"] = (1.0, 4.0)


@configclass
class TableStandDepthCubeBack05EnvCfg(TableStandDepthCubePathEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base.params["behind_prob"] = BEHIND_PROB


@configclass
class TableStandDepthCubeBack10EnvCfg(TableStandDepthCubeBack05EnvCfg):
    scene: TableStandDepthCube10SceneCfg = TableStandDepthCube10SceneCfg(num_envs=1024, env_spacing=8.0)


@configclass
class TableStandDepthCubeBack20EnvCfg(TableStandDepthCubeBack05EnvCfg):
    scene: TableStandDepthCube20SceneCfg = TableStandDepthCube20SceneCfg(num_envs=1024, env_spacing=8.0)


@configclass
class TableStandDepthCubeBack05EnvCfg_PLAY(TableStandDepthCubeBack05EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class TableStandDepthCubeBack10EnvCfg_PLAY(TableStandDepthCubeBack10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


@configclass
class TableStandDepthCubeBack20EnvCfg_PLAY(TableStandDepthCubeBack20EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubeBack10Stance: Back10 (10 cm cube, final choice) + feet side by side at the end.
# Why: the depth policies stop with the right foot ahead of the left; feet_stance_near is squared, so a
# 5-10 cm offset costs almost nothing. feet_stance_final is L1, last 3 s, < 0.5 m. Weight -2 is a first guess.
# ---------------------------------------------------------------------------------------------------------------
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402


@configclass
class TableStandDepthCubeBack10StanceEnvCfg(TableStandDepthCubeBack10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_stance_final = RewTerm(
            func=table_mdp.feet_stance_final,
            weight=-2.0,
            params={
                "window_s": 3.0,
                "near_dist": 0.5,
                "stance_width": 0.236,
                "command_name": "pose_command",
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
                ),
            },
        )


@configclass
class TableStandDepthCubeBack10StanceEnvCfg_PLAY(TableStandDepthCubeBack10StanceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# DepthCubeBack10Stance2: stance1 still stops with the right foot 3.4 cm ahead (weight -2 too small to be worth an
# extra half step). Stronger (-10) and longer window (last 5 s) so it has time to stop and then bring the foot up.
@configclass
class TableStandDepthCubeBack10Stance2EnvCfg(TableStandDepthCubeBack10StanceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_stance_final.weight = -10.0
        self.rewards.feet_stance_final.params["window_s"] = 5.0


@configclass
class TableStandDepthCubeBack10Stance2EnvCfg_PLAY(TableStandDepthCubeBack10Stance2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# DepthCubeBack10Stance3: stance2 still has the right foot ahead (31% > 3 cm) and a narrower stance (19.8 cm), and the
# left hip yaw looks rotated. Separate |dx| term (-10, so dx is weighted -20 in total), windows 5 -> 7 s,
# and an L1 penalty on the left hip yaw for the whole episode (-1.0; turning needs some hip yaw, so not too strong).
@configclass
class TableStandDepthCubeBack10Stance3EnvCfg(TableStandDepthCubeBack10Stance2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_stance_final.params["window_s"] = 7.0
        self.rewards.feet_dx_final = RewTerm(
            func=table_mdp.feet_dx_final,
            weight=-10.0,
            params={
                "window_s": 7.0,
                "near_dist": 0.5,
                "command_name": "pose_command",
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
                ),
            },
        )
        self.rewards.left_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_hip_yaw_joint"])},
        )


@configclass
class TableStandDepthCubeBack10Stance3EnvCfg_PLAY(TableStandDepthCubeBack10Stance3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubeBack10Pillar: stance3 + two static pillars (r 0.10 m, table height) at random spots every reset.
# The camera ray-casts the pillars too (track_mesh_transforms=True, they move at reset). Touching a pillar ends the
# episode like touching the table (same sensors, filter = table + pillars; same -100 penalty).
# The path rewards do not know about the pillars: avoiding them is learnt only from the contact termination.
# ---------------------------------------------------------------------------------------------------------------
from .scene_cfg import PILLAR_NAMES, STAND_POS_XY, TABLE_CONTACT_BODIES, obstacle_sensor, pillar_cfg  # noqa: E402

PILLAR_PARAMS = {
    "x_range": (STAND_POS_XY[0] - 3.5, STAND_POS_XY[0] + 4.0),
    "y_range": (-3.5, 3.5),
    "table_clear": 0.3 + 0.10,  # pillar center > 0.4 m from the table edge (gap >= 0.3 m)
    "stand_clear": 0.7,
    "robot_clear": 0.7,
    "pillar_clear": 1.0,
}

DEPTH_CAMERA_HEAD_PILLARS = DEPTH_CAMERA_HEAD.replace(
    mesh_prim_paths=list(DEPTH_CAMERA_HEAD.mesh_prim_paths)
    + [
        MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/" + n.capitalize(), track_mesh_transforms=True)
        for n in PILLAR_NAMES
    ],
)


@configclass
class TableStandDepthCube10PillarSceneCfg(TableStandDepthCube10SceneCfg):
    depth_camera = DEPTH_CAMERA_HEAD_PILLARS
    pillar1 = pillar_cfg("pillar1", (-2.5, 3.5))
    pillar2 = pillar_cfg("pillar2", (-2.5, -3.5))

    def __post_init__(self):
        for b in TABLE_CONTACT_BODIES:
            setattr(self, f"table_contact_{b}", obstacle_sensor(b))


@configclass
class TableStandDepthCubeBack10PillarEnvCfg(TableStandDepthCubeBack10Stance3EnvCfg):
    scene: TableStandDepthCube10PillarSceneCfg = TableStandDepthCube10PillarSceneCfg(num_envs=1024, env_spacing=8.0)

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base.func = table_mdp.reset_root_and_pillars
        self.events.reset_base.params["pillar_params"] = dict(PILLAR_PARAMS)


@configclass
class TableStandDepthCubeBack10PillarEnvCfg_PLAY(TableStandDepthCubeBack10PillarEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubeBack10Pillar2: pillar + (1) penalty for being within 0.5 m of a pillar surface (signal before contact),
# (2) in 50% of the episodes pillar1 is put on the straight line start -> stand point (more pillars in the way).
# ---------------------------------------------------------------------------------------------------------------
from .scene_cfg import PILLAR_RADIUS  # noqa: E402


@configclass
class TableStandDepthCubeBack10Pillar2EnvCfg(TableStandDepthCubeBack10PillarEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base.params["pillar_params"]["on_path_prob"] = 0.5
        self.rewards.pillar_proximity = RewTerm(
            func=table_mdp.pillar_proximity,
            weight=-2.0,
            params={"clear_dist": 0.5, "pillar_radius": PILLAR_RADIUS, "pillar_names": list(PILLAR_NAMES)},
        )


@configclass
class TableStandDepthCubeBack10Pillar2EnvCfg_PLAY(TableStandDepthCubeBack10Pillar2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubeBack10Pillar3 (trained from scratch, pure vision): pillar2 with
#   * pillar_proximity -2 -> -20 (pillar2's per-episode value was ~-0.005, negligible next to the -100 contact),
#   * pillar_approach -5: speed toward a pillar within 1 m of its surface (tells the direction: go sideways),
#   * path velocity / heading tracking x0.3 within 0.8 m of a pillar (the path ignores the pillars).
# ---------------------------------------------------------------------------------------------------------------
_PILLAR_RELAX = {"pillar_names": list(PILLAR_NAMES), "pillar_radius": PILLAR_RADIUS, "relax_dist": 0.8, "relax_scale": 0.3}


@configclass
class TableStandDepthCubeBack10Pillar3EnvCfg(TableStandDepthCubeBack10Pillar2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.pillar_proximity.weight = -20.0
        self.rewards.pillar_approach = RewTerm(
            func=table_mdp.pillar_approach,
            weight=-5.0,
            params={"near_dist": 1.0, "pillar_radius": PILLAR_RADIUS, "pillar_names": list(PILLAR_NAMES)},
        )
        self.rewards.goal_velocity.params.update(_PILLAR_RELAX)
        self.rewards.heading_track.params.update(_PILLAR_RELAX)


@configclass
class TableStandDepthCubeBack10Pillar3EnvCfg_PLAY(TableStandDepthCubeBack10Pillar3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)


# ---------------------------------------------------------------------------------------------------------------
# DepthCubeBack10Pillar4 (from scratch): pillar3 learnt to walk sideways (97% far from the table), so its camera
# missed half of the pillars. Here: heading_track 0.5 -> 2.0 and lateral_walk_far -1 (|sideways speed| when more
# than 0.6 m from the table edge), so the robot faces where it walks.
# ---------------------------------------------------------------------------------------------------------------
@configclass
class TableStandDepthCubeBack10Pillar4EnvCfg(TableStandDepthCubeBack10Pillar3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.heading_track.weight = 2.0
        self.rewards.lateral_walk_far = RewTerm(func=table_mdp.lateral_walk_far, weight=-1.0, params={"far_dist": 0.6})


@configclass
class TableStandDepthCubeBack10Pillar4EnvCfg_PLAY(TableStandDepthCubeBack10Pillar4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _play(self)
