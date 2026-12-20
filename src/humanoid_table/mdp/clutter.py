"""Clutter for the ball task (ball29f): walls around the arena and objects on the floor, seen by the depth camera
and the LiDAR. No collision (the robot walks through them, like the ball): they only test the ball detection.

Objects (kinematic, no gravity, no collision), all standing on the floor:
  * 4 walls 2 m high, a square of side ``2 * WALL_HALF`` around the env origin
  * boxes of different sizes, cylinders like people (r 0.25 m, 1.7 m) and thin pillars
  * a table (top at 0.75 m on 4 legs): its top edge looks like a floating object - the hard case
Positions are random at every reset (``place_clutter``), 1.2 .. 4.3 m from the env origin, random yaw.

ball29g: ``add_clutter(scene, collision=True)`` makes them solid (kinematic: the robot is blocked, they do not move);
``place_clutter`` keeps each object's footprint (``env._clutter_fp``) so balls can be placed clear of it and the
reward can see how close the robot is (``clutter_clearance``).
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
# footprint half sizes (x, y) in the object's frame (cylinders as squares), same order as OBJECTS
FOOTPRINT_HALF = {
    "box_s": (0.2, 0.2), "box_m": (0.3, 0.25), "box_l": (0.6, 0.3), "person_a": (0.25, 0.25),
    "person_b": (0.25, 0.25), "pillar": (0.08, 0.08), "table_top": (0.5, 0.3),
}
# table legs follow the top (offsets in the top's frame), 0.73 m high
TABLE_LEGS = {
    f"table_leg{i}": ((sx * 0.45, sy * 0.25), _box(f"table_leg{i}", (0.04, 0.04, 0.73), (0.0, 3.0, 0.365)))
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))
}


def add_clutter(scene_cfg, collision: bool = False):
    """Add walls, objects and table legs to a scene cfg (as attributes Clutter names). ``collision``: solid."""

    def solid(c):
        if not collision:
            return c
        return c.replace(spawn=c.spawn.replace(collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                                               activate_contact_sensors=True))

    for k, c in WALLS.items():
        setattr(scene_cfg, "clutter_" + k, solid(c))
    for k, (c, _) in OBJECTS.items():
        setattr(scene_cfg, "clutter_" + k, solid(c))
    for k, (_, c) in TABLE_LEGS.items():
        setattr(scene_cfg, "clutter_" + k, solid(c))


def clutter_targets():
    """Ray-cast targets for the camera / LiDAR: every clutter prim, tracked (they move at reset)."""
    return [MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="{ENV_REGEX_NS}/Clutter_.*", track_mesh_transforms=True)]


def place_clutter(env, env_ids, r_range=(1.2, 4.3)):
    """Event (reset): random spot (r_range from the env origin) and yaw for every movable object; legs follow."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n, dev = len(env_ids), env.device
    origin = env.scene.env_origins[env_ids]
    if not hasattr(env, "_clutter_fp"):
        # (N, K, 3): x, y, yaw of every movable object (world); K in OBJECTS order
        env._clutter_fp = torch.full((env.num_envs, len(OBJECTS), 3), 1.0e3, device=dev)
        env._clutter_half = torch.tensor([FOOTPRINT_HALF[k] for k in OBJECTS], device=dev)
    for j, (k, (_, zc)) in enumerate(OBJECTS.items()):
        obj = env.scene["clutter_" + k]
        r = torch.empty(n, device=dev).uniform_(*r_range)
        a = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
        yaw = torch.empty(n, device=dev).uniform_(-math.pi, math.pi)
        pos = torch.stack([origin[:, 0] + r * torch.cos(a), origin[:, 1] + r * torch.sin(a),
                           torch.full((n,), zc, device=dev)], dim=1)
        quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
        obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1), env_ids=env_ids)
        env._clutter_fp[env_ids, j] = torch.stack([pos[:, 0], pos[:, 1], yaw], dim=1)
        if k == "table_top":
            for lk, ((ox, oy), _) in TABLE_LEGS.items():
                off = torch.tensor([ox, oy, 0.0], device=dev).expand(n, 3)
                lp = pos + math_utils.quat_apply(quat, off)
                lp[:, 2] = 0.365
                env.scene["clutter_" + lk].write_root_pose_to_sim_index(
                    root_pose=torch.cat([lp, quat], dim=1), env_ids=env_ids)


def clutter_clearance(env, xy: torch.Tensor, env_ids=None) -> torch.Tensor:
    """Horizontal distance (m) from points ``xy`` (n, ..., 2, world) to the nearest object footprint or wall.
    0 inside an object. Large (1e3) before the first ``place_clutter``."""
    if not hasattr(env, "_clutter_fp"):
        return torch.full(xy.shape[:-1], 1.0e3, device=xy.device)
    ids = slice(None) if env_ids is None else env_ids
    fp = env._clutter_fp[ids]  # (n, K, 3)
    origin = env.scene.env_origins[ids, :2]
    extra = xy.dim() - 2
    shape = (fp.shape[0],) + (1,) * extra
    p = xy.unsqueeze(-2)  # (n, ..., 1, 2)
    c = fp[..., :2].view(shape + fp.shape[1:2] + (2,))
    yaw = fp[..., 2].view(shape + fp.shape[1:2])
    d = p - c
    cs, sn = torch.cos(yaw), torch.sin(yaw)
    lx = (cs * d[..., 0] + sn * d[..., 1]).abs()
    ly = (-sn * d[..., 0] + cs * d[..., 1]).abs()
    half = env._clutter_half
    ex = (lx - half[:, 0]).clamp(min=0)
    ey = (ly - half[:, 1]).clamp(min=0)
    obj = torch.hypot(ex, ey).min(dim=-1).values
    rel = xy - origin.view((fp.shape[0],) + (1,) * extra + (2,))
    wall = (WALL_HALF - 0.05) - rel.abs().max(dim=-1).values
    return torch.minimum(obj, wall.clamp(min=0))
