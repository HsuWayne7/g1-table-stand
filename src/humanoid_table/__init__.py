"""G1 walk-to-table-and-stand project.

Tasks are registered by ``register()``, which the official scripts call through
``--external_callback humanoid_table.register`` (needs ``PYTHONPATH=/home/wayne/hunanoid_ws/src``).
Only gymnasium is imported here so that nothing from Isaac Sim is loaded before the app starts.
"""

import sys

import gymnasium as gym

_TASKS = {
    "Isaac-G1-TableStand-v0": ("table_stand_env_cfg:TableStandEnvCfg", "TableStandPPORunnerCfg"),
    "Isaac-G1-TableStand-Play-v0": ("table_stand_env_cfg:TableStandEnvCfg_PLAY", "TableStandPPORunnerCfg"),
    # actor gets the goal only from simulated onboard perception (head camera + odometry)
    "Isaac-G1-TableStand-Vision-v0": ("table_stand_vision_env_cfg:TableStandVisionEnvCfg", "TableStandVisionPPORunnerCfg"),
    "Isaac-G1-TableStand-Vision-Play-v0": (
        "table_stand_vision_env_cfg:TableStandVisionEnvCfg_PLAY",
        "TableStandVisionPPORunnerCfg",
    ),
    # "pure vision": student sees a head depth image + proprioception, distilled from the vis1 teacher
    "Isaac-G1-TableStand-Depth-v0": ("table_stand_depth_env_cfg:TableStandDepthEnvCfg", "TableStandDepthDistillationRunnerCfg"),
    "Isaac-G1-TableStand-Depth-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthEnvCfg_PLAY",
        "TableStandDepthDistillationRunnerCfg",
    ),
    # same depth policy, trained from scratch with PPO (critic keeps privileged obs)
    "Isaac-G1-TableStand-DepthPPO-v0": ("table_stand_depth_env_cfg:TableStandDepthPPOEnvCfg", "TableStandDepthPPORunnerCfg"),
    "Isaac-G1-TableStand-DepthPPO-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthPPOEnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # depth PPO + a wall behind the table (makes front / back of the table distinguishable)
    "Isaac-G1-TableStand-DepthWall-v0": ("table_stand_depth_env_cfg:TableStandDepthWallEnvCfg", "TableStandDepthPPORunnerCfg"),
    "Isaac-G1-TableStand-DepthWall-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthWallEnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # no wall, head-height 128x80 camera: front / back must be told apart by the cube
    "Isaac-G1-TableStand-DepthCube-v0": ("table_stand_depth_env_cfg:TableStandDepthCubeEnvCfg", "TableStandDepthPPORunnerCfg"),
    "Isaac-G1-TableStand-DepthCube-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeEnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # DepthCube + around-the-table path rewards (approach the table, then move along its edge)
    "Isaac-G1-TableStand-DepthCubePath-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubePathEnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubePath-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubePathEnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # DepthCubePath + 50% side/back starts, cube 20 / 10 / 5 cm (three training stages)
    "Isaac-G1-TableStand-DepthCubeBack20-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack20EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack20-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack20EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack05-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack05EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack05-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack05EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Back10 + feet side by side at the end (L1, last 3 s)
    "Isaac-G1-TableStand-DepthCubeBack10Stance-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10StanceEnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Stance-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10StanceEnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Back10Stance with weight -10, last 5 s
    "Isaac-G1-TableStand-DepthCubeBack10Stance2-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Stance2EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Stance2-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Stance2EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Stance2 + separate |dx| term, 7 s window, left hip yaw penalty
    "Isaac-G1-TableStand-DepthCubeBack10Stance3-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Stance3EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Stance3-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Stance3EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Stance3 + two static pillars at random spots
    "Isaac-G1-TableStand-DepthCubeBack10Pillar-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10PillarEnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Pillar-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10PillarEnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Pillar + pillar-proximity penalty, pillar1 on the path in 50% of the episodes
    "Isaac-G1-TableStand-DepthCubeBack10Pillar2-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Pillar2EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Pillar2-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Pillar2EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Pillar2 + stronger proximity, approach-speed penalty, path rewards relaxed near pillars (from scratch)
    "Isaac-G1-TableStand-DepthCubeBack10Pillar3-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Pillar3EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Pillar3-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Pillar3EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Pillar3 + stronger heading reward + sideways-walking penalty far from the table (from scratch)
    "Isaac-G1-TableStand-DepthCubeBack10Pillar4-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Pillar4EnvCfg",
        "TableStandDepthPPORunnerCfg",
    ),
    "Isaac-G1-TableStand-DepthCubeBack10Pillar4-Play-v0": (
        "table_stand_depth_env_cfg:TableStandDepthCubeBack10Pillar4EnvCfg_PLAY",
        "TableStandDepthPPORunnerCfg",
    ),
    # Ball touch: empty field, find a floating ball with the depth camera, touch it, stop and stand (as fast as possible)
    "Isaac-G1-BallTouch-v0": ("ball_touch_env_cfg:BallTouchEnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch-Play-v0": ("ball_touch_env_cfg:BallTouchEnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    # same, 5 balls in a row (the next ball appears after each one)
    "Isaac-G1-BallTouch5-v0": ("ball_touch_env_cfg:BallTouch5EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch5-Play-v0": ("ball_touch_env_cfg:BallTouch5EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    # ball2: no time penalty, dense near / touch rewards, heading 1.0, velocity std 0.5
    "Isaac-G1-BallTouch2-v0": ("ball_touch_env_cfg:BallTouch2EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch2-Play-v0": ("ball_touch_env_cfg:BallTouch2EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch2x5-v0": ("ball_touch_env_cfg:BallTouch2x5EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch2x5-Play-v0": ("ball_touch_env_cfg:BallTouch2x5EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch3-v0": ("ball_touch_env_cfg:BallTouch3EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch3-Play-v0": ("ball_touch_env_cfg:BallTouch3EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch4-v0": ("ball_touch_env_cfg:BallTouch4EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouch4-Play-v0": ("ball_touch_env_cfg:BallTouch4EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV5-v0": ("ball_touch_env_cfg:BallTouchV5EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV5-Play-v0": ("ball_touch_env_cfg:BallTouchV5EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV6-v0": ("ball_touch_env_cfg:BallTouchV6EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV6-Play-v0": ("ball_touch_env_cfg:BallTouchV6EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV7-v0": ("ball_touch_env_cfg:BallTouchV7EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV7-Play-v0": ("ball_touch_env_cfg:BallTouchV7EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV8-v0": ("ball_touch_env_cfg:BallTouchV8EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV8-Play-v0": ("ball_touch_env_cfg:BallTouchV8EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV9-v0": ("ball_touch_env_cfg:BallTouchV9EnvCfg", "BallTouchPPORunnerCfg"),
    "Isaac-G1-BallTouchV9-Play-v0": ("ball_touch_env_cfg:BallTouchV9EnvCfg_PLAY", "BallTouchPPORunnerCfg"),
    # two-layer ball task, stage 1: G1 23-DoF walking skill following velocity commands
    "Isaac-G1-23-Walk-v0": ("walk_env_cfg:G1WalkEnvCfg", "G1WalkPPORunnerCfg"),
    "Isaac-G1-23-Walk-Play-v0": ("walk_env_cfg:G1WalkEnvCfg_PLAY", "G1WalkPPORunnerCfg"),
    "Isaac-G1-23-Walk2-v0": ("walk_env_cfg:G1Walk2EnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk2-Play-v0": ("walk_env_cfg:G1Walk2EnvCfg_PLAY", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk3-v0": ("walk_env_cfg:G1Walk3EnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk3-Play-v0": ("walk_env_cfg:G1Walk3EnvCfg_PLAY", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk4-v0": ("walk_env_cfg:G1Walk4EnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk4-Play-v0": ("walk_env_cfg:G1Walk4EnvCfg_PLAY", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk5-v0": ("walk_env_cfg:G1Walk5EnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk5-Play-v0": ("walk_env_cfg:G1Walk5EnvCfg_PLAY", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk5b-v0": ("walk_env_cfg:G1Walk5bEnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk6-v0": ("walk_env_cfg:G1Walk6EnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk6-Play-v0": ("walk_env_cfg:G1Walk6EnvCfg_PLAY", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk6b-v0": ("walk_env_cfg:G1Walk6bEnvCfg", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk6b-Play-v0": ("walk_env_cfg:G1Walk6bEnvCfg_PLAY", "G1Walk2PPORunnerCfg"),
    "Isaac-G1-23-Walk6c-v0": ("walk_env_cfg:G1Walk6cEnvCfg", "G1Walk2PPORunnerCfg"),
    # G1 29-DoF from scratch (2026-12-08): walk29a = Unitree-G1-29dof-Velocity as published
    "Isaac-G1-29-Walk-v0": ("walk29_env_cfg:G1Walk29EnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-Play-v0": ("walk29_env_cfg:G1Walk29EnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-b-v0": ("walk29_env_cfg:G1Walk29bEnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-b-Play-v0": ("walk29_env_cfg:G1Walk29bEnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-c-v0": ("walk29_env_cfg:G1Walk29cEnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-c-Play-v0": ("walk29_env_cfg:G1Walk29cEnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-d-v0": ("walk29_env_cfg:G1Walk29dEnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-d-Play-v0": ("walk29_env_cfg:G1Walk29dEnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-e-v0": ("walk29_env_cfg:G1Walk29eEnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-e-Play-v0": ("walk29_env_cfg:G1Walk29eEnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-f-v0": ("walk29_env_cfg:G1Walk29fEnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-f-Play-v0": ("walk29_env_cfg:G1Walk29fEnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-g-v0": ("walk29_env_cfg:G1Walk29gEnvCfg", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-g-Play-v0": ("walk29_env_cfg:G1Walk29gEnvCfg_PLAY", "G1Walk29PPORunnerCfg"),
    "Isaac-G1-29-Walk-h-v0": ("walk29_env_cfg:G1Walk29hEnvCfg", "G1Walk29SymPPORunnerCfg"),
    "Isaac-G1-29-Walk-h-Play-v0": ("walk29_env_cfg:G1Walk29hEnvCfg_PLAY", "G1Walk29SymPPORunnerCfg"),
    # stage 2 (2026-12-11): upper depth policy -> velocity command for the frozen walk29f
    "Isaac-G1-29-Ball-v0": ("ball29_env_cfg:G1Ball29EnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-Play-v0": ("ball29_env_cfg:G1Ball29EnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-b-v0": ("ball29_env_cfg:G1Ball29bEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-b-Play-v0": ("ball29_env_cfg:G1Ball29bEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-c-v0": ("ball29_env_cfg:G1Ball29cEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-c-Play-v0": ("ball29_env_cfg:G1Ball29cEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-d-v0": ("ball29_env_cfg:G1Ball29dEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-d-Play-v0": ("ball29_env_cfg:G1Ball29dEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-e-v0": ("ball29_env_cfg:G1Ball29eEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-e-Play-v0": ("ball29_env_cfg:G1Ball29eEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-f-v0": ("ball29_env_cfg:G1Ball29fEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-f-Play-v0": ("ball29_env_cfg:G1Ball29fEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-d-Inv-Play-v0": ("ball29_env_cfg:G1Ball29dInvEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-f-Solid-Play-v0": ("ball29_env_cfg:G1Ball29fSolidEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-g-v0": ("ball29_env_cfg:G1Ball29gEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-g-Play-v0": ("ball29_env_cfg:G1Ball29gEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-h-v0": ("ball29_env_cfg:G1Ball29hEnvCfg", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-h-Play-v0": ("ball29_env_cfg:G1Ball29hEnvCfg_PLAY", "G1Ball29PPORunnerCfg"),
    "Isaac-G1-29-Ball-h2-v0": ("ball29_env_cfg:G1Ball29h2EnvCfg", "G1Ball29h2PPORunnerCfg"),
    "Isaac-G1-29-Ball-h2-Play-v0": ("ball29_env_cfg:G1Ball29h2EnvCfg_PLAY", "G1Ball29h2PPORunnerCfg"),
    "Isaac-G1-29-Ball-h3-v0": ("ball29_env_cfg:G1Ball29h3EnvCfg", "G1Ball29h2PPORunnerCfg"),
    "Isaac-G1-29-Ball-h3-Play-v0": ("ball29_env_cfg:G1Ball29h3EnvCfg_PLAY", "G1Ball29h2PPORunnerCfg"),
}


def register() -> list[str]:
    """Register the tasks. Returns the command-line args untouched (format expected by train.py / play.py)."""
    for task_id, (env_cfg, runner_cfg) in _TASKS.items():
        if task_id in gym.registry:
            continue
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"humanoid_table.{env_cfg}",
                "rsl_rl_cfg_entry_point": f"humanoid_table.agents.rsl_rl_ppo_cfg:{runner_cfg}",
            },
        )
    return sys.argv[1:]
