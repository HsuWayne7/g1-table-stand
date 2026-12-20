"""Clutter for the ball task (ball29f): walls around the arena and objects on the floor, seen by the depth camera
and the LiDAR. No collision (the robot walks through them, like the ball): they only test the ball detection.

Objects (kinematic, no gravity, no collision), all standing on the floor:
  * 4 walls 2 m high, a square of side ``2 * WALL_HALF`` around the env origin
  * boxes of different sizes, cylinders like people (r 0.25 m, 1.7 m) and thin pillars
  * a table (top at 0.75 m on 4 legs): its top edge looks like a floating object - the hard case
Positions are random at every reset (``place_clutter``), 1.2 .. 4.3 m from the env origin, random yaw.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import MultiMeshRayCasterCfg

WALL_HALF = 4.8  # env spacing is 10 m
_GREY = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.6))
_PROPS = dict(
    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
    mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
    visual_material=_GREY,
)


def _box(name, size, pos, rot=(0.0, 0.0, 0.0, 1.0)):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Clutter_" + name,
        spawn=sim_utils.CuboidCfg(size=size, **_PROPS),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
    )


def _cyl(name, radius, height, pos):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Clutter_" + name,
        spawn=sim_utils.CylinderCfg(radius=radius, height=height, axis="Z", **_PROPS),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
    )


_YAW90 = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
WALLS = {
    "wall_n": _box("wall_n", (2 * WALL_HALF, 0.1, 2.0), (0.0, WALL_HALF, 1.0)),
    "wall_s": _box("wall_s", (2 * WALL_HALF, 0.1, 2.0), (0.0, -WALL_HALF, 1.0)),
    "wall_e": _box("wall_e", (2 * WALL_HALF, 0.1, 2.0), (WALL_HALF, 0.0, 1.0), _YAW90),
    "wall_w": _box("wall_w", (2 * WALL_HALF, 0.1, 2.0), (-WALL_HALF, 0.0, 1.0), _YAW90),
}
# movable objects: name -> (cfg, height of its center above the floor)
OBJECTS = {
    "box_s": (_box("box_s", (0.4, 0.4, 0.4), (2.0, 2.0, 0.2)), 0.2),
    "box_m": (_box("box_m", (0.6, 0.5, 0.8), (-2.0, 2.0, 0.4)), 0.4),
    "box_l": (_box("box_l", (1.2, 0.6, 1.0), (2.0, -2.0, 0.5)), 0.5),
    "person_a": (_cyl("person_a", 0.25, 1.7, (-2.0, -2.0, 0.85)), 0.85),
    "person_b": (_cyl("person_b", 0.25, 1.7, (3.0, 0.0, 0.85)), 0.85),
    "pillar": (_cyl("pillar", 0.08, 2.0, (-3.0, 0.0, 1.0)), 1.0),
    "table_top": (_box("table_top", (1.0, 0.6, 0.04), (0.0, 3.0, 0.75)), 0.75),
}
# table legs follow the top (offsets in the top's frame), 0.73 m high
TABLE_LEGS = {
    f"table_leg{i}": ((sx * 0.45, sy * 0.25), _box(f"table_leg{i}", (0.04, 0.04, 0.73), (0.0, 3.0, 0.365)))
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))
}


def add_clutter(scene_cfg):
    """Add walls, objects and table legs to a scene cfg (as attributes Clutter names)."""
    for k, c in WALLS.items():
        setattr(scene_cfg, "clutter_" + k, c)
    for k, (c, _) in OBJECTS.items():
        setattr(scene_cfg, "clutter_" + k, c)
    for k, (_, c) in TABLE_LEGS.items():
        setattr(scene_cfg, "clutter_" + k, c)


def clutter_targets():
    """Ray-cast targets for the camera / LiDAR: every clutter prim, tracked (they move at reset)."""
    return [MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Clutter_.*", track_mesh_transforms=True)]


def place_clutter(env, env_ids, r_range=(1.2, 4.3)):
    """Event (reset): random spot (r_range from the env origin) and yaw for every movable object; legs follow."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n, dev = len(env_ids), env.device
    origin = env.scene.env_origins[env_ids]
    for k, (_, zc) in OBJECTS.items():
        obj = env.scene["clutter_" + k]
        r = torch.empty(n, device=dev).uniform_(*r_range)
        a = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
        yaw = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
        pos = torch.stack([origin[:, 0] + r * torch.cos(a), origin[:, 1] + r * torch.sin(a),
                           torch.full((n,), zc, device=dev)], dim=1)
        quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1), env_ids=env_ids)
        if k == "table_top":
            for lk, ((ox, oy), _) in TABLE_LEGS.items():
                off = torch.tensor([ox, oy, 0.0], device=dev).expand(n, 3)
                lp = pos + math_utils.quat_apply(quat, off)
                lp[:, 2] = 0.365
                env.scene["clutter_" + lk].write_root_pose_to_sim_index(
                    root_pose=torch.cat([lp, quat], dim=1), env_ids=env_ids)
