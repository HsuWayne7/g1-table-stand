"""Unitree G1 23-DoF (the user's real robot) from Unitree's official URDF.

USD: converted by scripts/convert_g1_23dof.py from ~/g1_description/urdf/g1_23dof.urdf (fixed joints merged).
Joints (23): legs 6 x 2, waist_yaw, arms 5 x 2 (shoulder pitch / roll / yaw, elbow, wrist_roll); rubber hands.

Init pose and actuators copied from Unitree's Isaac Lab training code, UNITREE_G1_23DOF_CFG in
https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py
(ImplicitActuatorCfg groups by motor type, armature 0.01 everywhere, no friction).
"""

import os
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# workspace root found from this file, so renaming the workspace folder does not break the paths
_WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
G1_23DOF_USD = os.path.join(_WS, "assets/g1_23dof/g1_23dof_1/g1_23dof.usda")  # with contact reporters on all links

D435_OFFSET_POS = (0.0576235, 0.01753, 0.41987)
"""D435 mount in the torso_link frame (URDF d435_joint)."""
D435_PITCH_RAD = 0.8307767239493009
"""D435 pitched down 47.6 deg (URDF d435_joint rpy)."""

G1_23DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=G1_23DOF_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            ".*_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "N7520-14.3": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_.*", ".*_hip_yaw_.*", "waist_yaw_joint"],
            effort_limit_sim=88,
            velocity_limit_sim=32.0,
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0},
            armature=0.01,
        ),
        "N7520-22.5": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_.*", ".*_knee_.*"],
            effort_limit_sim=139,
            velocity_limit_sim=20.0,
            stiffness={".*_hip_roll_.*": 100.0, ".*_knee_.*": 150.0},
            damping={".*_hip_roll_.*": 2.0, ".*_knee_.*": 4.0},
            armature=0.01,
        ),
        "N5020-16": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_roll_.*"],
            effort_limit_sim=25,
            velocity_limit_sim=37,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
        "N5020-16-parallel": ImplicitActuatorCfg(
            joint_names_expr=[".*ankle.*"],
            effort_limit_sim=35,
            velocity_limit_sim=30,
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)
"""Unitree G1 23-DoF, official URDF + Unitree's Isaac Lab actuator settings."""

# The converted USD keeps the URDF tree (links nested under their parents, below Robot/Geometry), so a sensor
# regex like "Robot/.*" only reaches the first level. Use these paths instead (relative to the robot prim).
G1_23_ROOT = "Geometry/pelvis"
G1_23_FEET_PRIM = (
    G1_23_ROOT + "/.*_hip_pitch_link/.*_hip_roll_link/.*_hip_yaw_link/.*_knee_link/.*_ankle_pitch_link/.*_ankle_roll_link"
)
G1_23_TORSO_PRIM = G1_23_ROOT + "/torso_link"


# ===============================================================================================================
# Unitree G1 29-DoF (user switched to 29 DoF on 2026-12-08, trained from scratch)
# USD: scripts/convert_g1_23dof.py --urdf ~/g1_description/urdf/g1_29dof.urdf --out assets/g1_29dof
# (contact reporters on all 30 links). Joints: legs 6 x 2, waist yaw / roll / pitch, arms 7 x 2.
# Spawn props, init pose and actuators copied from UNITREE_G1_29DOF_CFG in Unitree's unitree_rl_lab
# (assets/robots/unitree.py): ImplicitActuatorCfg by motor type, armature 0.01, self collisions on, solver 8 / 4,
# soft joint limit factor 0.9 (inherited there from UnitreeArticulationCfg).
# ===============================================================================================================
G1_29DOF_USD = os.path.join(_WS, "assets/g1_29dof/g1_29dof/g1_29dof.usda")

G1_29DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=G1_29DOF_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            "left_hip_pitch_joint": -0.1,
            "right_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "N7520-14.3": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_.*", ".*_hip_yaw_.*", "waist_yaw_joint"],
            effort_limit_sim=88,
            velocity_limit_sim=32.0,
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0},
            armature=0.01,
        ),
        "N7520-22.5": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_.*", ".*_knee_.*"],
            effort_limit_sim=139,
            velocity_limit_sim=20.0,
            stiffness={".*_hip_roll_.*": 100.0, ".*_knee_.*": 150.0},
            damping={".*_hip_roll_.*": 2.0, ".*_knee_.*": 4.0},
            armature=0.01,
        ),
        "N5020-16": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*",
                ".*_elbow_.*",
                ".*_wrist_roll.*",
                ".*_ankle_.*",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            effort_limit_sim=25,
            velocity_limit_sim=37,
            stiffness=40.0,
            damping={".*_shoulder_.*": 1.0, ".*_elbow_.*": 1.0, ".*_wrist_roll.*": 1.0, ".*_ankle_.*": 2.0, "waist_.*_joint": 5.0},
            armature=0.01,
        ),
        "W4010-25": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch.*", ".*_wrist_yaw.*"],
            effort_limit_sim=5,
            velocity_limit_sim=22,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
    },
)
"""Unitree G1 29-DoF, official URDF + Unitree's Isaac Lab settings (UNITREE_G1_29DOF_CFG)."""

G1_29_ROOT = "Geometry/pelvis"
G1_29_FEET_PRIM = G1_23_FEET_PRIM  # same leg tree
G1_29_TORSO_PRIM = G1_29_ROOT + "/waist_yaw_link/waist_roll_link/torso_link"
