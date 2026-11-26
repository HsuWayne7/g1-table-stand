"""G1 walk-to-table-and-stand project.

Tasks are registered by ``register()``, which the official scripts call through
``--external_callback humanoid_table.register`` (needs ``PYTHONPATH=/home/wayne/hunanoid_ws/src``).
Only gymnasium is imported here so that nothing from Isaac Sim is loaded before the app starts.
"""

import sys

import gymnasium as gym

_TASKS = {
    "Isaac-G1-TableStand-v0": "TableStandEnvCfg",
    "Isaac-G1-TableStand-Play-v0": "TableStandEnvCfg_PLAY",
}


def register() -> list[str]:
    """Register the tasks. Returns the command-line args untouched (format expected by train.py / play.py)."""
    for task_id, cfg_name in _TASKS.items():
        if task_id in gym.registry:
            continue
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"humanoid_table.table_stand_env_cfg:{cfg_name}",
                "rsl_rl_cfg_entry_point": "humanoid_table.agents.rsl_rl_ppo_cfg:TableStandPPORunnerCfg",
            },
        )
    return sys.argv[1:]
