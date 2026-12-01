"""Fixed scene for the G1 table-stand task: a table, a cube on it, and the target stand pose.

All positions are in the environment frame (relative to each env origin), in meters.
The robot walks along +x towards the table; the table's near edge faces the robot.
All values are starting points to be tuned.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass

from isaaclab_assets import G1_MINIMAL_CFG  # isort: skip

##
# Geometry constants
##

TABLE_SIZE = (0.8, 1.2, 0.72)
"""Table box size (depth along x, width along y, height)."""

TABLE_CENTER_XY = (1.5, 0.0)
"""Table center in the env frame."""

TABLE_NEAR_EDGE_X = TABLE_CENTER_XY[0] - TABLE_SIZE[0] / 2
"""x coordinate of the table edge facing the robot (1.1 m)."""

CUBE_SIZE = 0.05
CUBE_POS = (TABLE_NEAR_EDGE_X + 0.15, 0.0, TABLE_SIZE[2] + CUBE_SIZE / 2)
"""Cube center: on the table top, 0.15 m behind the near edge."""

STAND_OFFSET_FROM_EDGE = 0.35
STAND_POS_XY = (TABLE_NEAR_EDGE_X - STAND_OFFSET_FROM_EDGE, 0.0)
"""Target robot root position (0.75, 0.0)."""

STAND_YAW = 0.0
"""Target robot heading: facing +x, i.e. the table."""

TABLE_CONTACT_BODIES = [
    "torso_link",
    "pelvis",
    "head_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_roll_link",
    "right_elbow_roll_link",
    "left_palm_link",
    "right_palm_link",
]
"""Robot bodies checked for table contact. Scene key of each sensor: ``table_contact_<body>``."""

##
# Asset configs
##

# Kinematic rigid body: collides but is never moved by contacts.
TABLE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    spawn=sim_utils.CuboidCfg(
        size=TABLE_SIZE,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=30.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.2)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(TABLE_CENTER_XY[0], TABLE_CENTER_XY[1], TABLE_SIZE[2] / 2)),
)

# Stage 1: the cube is fixed (kinematic). Stage 3 (real grasping) would make it dynamic.
CUBE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Cube",
    spawn=sim_utils.CuboidCfg(
        size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_POS),
)


def _table_sensor(body: str) -> ContactSensorCfg:
    """Contact sensor on one robot body, reporting only the force from the table.

    PhysX needs one filter match per sensed body, so each body gets its own sensor
    (a single sensor on "Robot/.*" filtered by the table fails with "expected 176, found 4").
    """
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table"],
        history_length=3,
    )


# Static obstacle pillars (DepthCubeBack10Pillar): same height as the table, moved to random spots at every reset.
PILLAR_RADIUS = 0.10
PILLAR_HEIGHT = TABLE_SIZE[2]
PILLAR_NAMES = ["pillar1", "pillar2"]


def pillar_cfg(name: str, park_xy: tuple[float, float]) -> RigidObjectCfg:
    """Kinematic cylinder; ``park_xy`` is only the spawn spot, the reset event moves it."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name.capitalize(),
        spawn=sim_utils.CylinderCfg(
            radius=PILLAR_RADIUS,
            height=PILLAR_HEIGHT,
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.55)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(park_xy[0], park_xy[1], PILLAR_HEIGHT / 2)),
    )


def obstacle_sensor(body: str) -> ContactSensorCfg:
    """Like ``_table_sensor`` but reports the force from the table and from each pillar (filter order: table,
    pillar1, pillar2)."""
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table"] + ["{ENV_REGEX_NS}/" + n.capitalize() for n in PILLAR_NAMES],
        history_length=3,
    )


##
# Scenes
##


@configclass
class TableObjectsCfg(InteractiveSceneCfg):
    """Table, cube and robot-table contact sensors. Mixed into the test scene and the RL scene."""

    table = TABLE_CFG
    cube = CUBE_CFG

    table_contact_torso_link = _table_sensor("torso_link")
    table_contact_pelvis = _table_sensor("pelvis")
    table_contact_head_link = _table_sensor("head_link")
    table_contact_left_knee_link = _table_sensor("left_knee_link")
    table_contact_right_knee_link = _table_sensor("right_knee_link")
    table_contact_left_ankle_roll_link = _table_sensor("left_ankle_roll_link")
    table_contact_right_ankle_roll_link = _table_sensor("right_ankle_roll_link")
    table_contact_left_elbow_roll_link = _table_sensor("left_elbow_roll_link")
    table_contact_right_elbow_roll_link = _table_sensor("right_elbow_roll_link")
    table_contact_left_palm_link = _table_sensor("left_palm_link")
    table_contact_right_palm_link = _table_sensor("right_palm_link")


@configclass
class TableSceneCfg(TableObjectsCfg):
    """Minimal scene for scripts/test_scene.py: flat ground, light, G1, table, cube."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    robot = G1_MINIMAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
