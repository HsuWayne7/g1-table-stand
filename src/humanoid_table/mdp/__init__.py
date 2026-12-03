"""Custom MDP terms for the G1 table-stand task."""

from .curriculums import StartRadiusCurriculum  # noqa: F401
from .events import (  # noqa: F401
    hold_default_joint_targets,
    place_pillars,
    reset_root_and_pillars,
    reset_root_around_goal,
)
from .observations import depth_image, feet_contact_forces, goal_pose_rel  # noqa: F401
from .rewards import (  # noqa: F401
    body_upright_l2,
    feet_dx_final,
    feet_stance_final,
    feet_stance_near,
    feet_yaw_align_l2,
    feet_air_time_far,
    goal_velocity_tracking,
    heading_tracking,
    heading_error_near,
    joint_deviation_final_window,
    joint_deviation_near,
    lateral_walk_far,
    path_heading_tracking,
    path_position_progress,
    path_position_tanh,
    path_velocity_tracking,
    pillar_approach,
    pillar_proximity,
    position_final_window,
    position_progress,
    position_tanh,
    stand_still_near,
)
from .perception import perceived_goal, reset_perception  # noqa: F401
from .terminations import table_contact  # noqa: F401
