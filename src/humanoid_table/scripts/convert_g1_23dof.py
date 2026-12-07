"""Convert Unitree's official G1 23-DoF URDF to USD for Isaac Lab.

Input : /home/wayne/Downloads/g1_description-main/urdf/g1_23dof.urdf (unchanged)
Output: /home/wayne/hunanoid_ws/assets/g1_23dof/ (the importer never overwrites: a rerun writes g1_23dof_1, _2, ...)

Every link gets PhysxContactReportAPI (the tree is nested, see below). Fixed joints are merged (head, logo, IMUs,
D435, MID-360 become part of torso_link / pelvis; the depth camera is mounted on torso_link with the URDF's d435_joint offset). Drive gains in the USD do not matter: the actuator
config in humanoid_table/robots.py overrides them.

    ./isaaclab.sh -p /home/wayne/hunanoid_ws/src/humanoid_table/scripts/convert_g1_23dof.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", default="/home/wayne/Downloads/g1_description-main/urdf/g1_23dof.urdf")
parser.add_argument("--pkg", default="/home/wayne/Downloads/g1_description-main")
parser.add_argument("--out", default="/home/wayne/hunanoid_ws/assets/g1_23dof")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

cfg = UrdfConverterCfg(
    asset_path=args.urdf,
    usd_dir=args.out,
    fix_base=False,
    merge_fixed_joints=True,
    force_usd_conversion=True,
    make_instanceable=True,
    self_collision=False,
    ros_package_paths=[{"name": "g1_description", "path": args.pkg}],
    joint_drive=UrdfConverterCfg.JointDriveCfg(
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=2.0), target_type="position"
    ),
)
conv = UrdfConverter(cfg)
print(f"CONVERTED {conv.usd_path}")

# The USD keeps the URDF tree (links nested). Isaac Lab's activate_contact_sensors stops at the first rigid body
# (pelvis), so contact sensors on feet / torso would find no reporter. Add PhysxContactReportAPI to every link here.
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402

stage = Usd.Stage.Open(conv.usd_path)
n = 0
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        for api in ("PhysxRigidBodyAPI", "PhysxContactReportAPI"):
            if api not in prim.GetAppliedSchemas():
                prim.AddAppliedSchema(api)
        prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
        prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
        n += 1
stage.Save()
print(f"CONTACT REPORT on {n} links")
app.close()
