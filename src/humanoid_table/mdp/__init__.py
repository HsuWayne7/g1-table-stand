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
from .ball import (  # noqa: F401
    BallCommand,
    BallCommandCfg,
    BallCurriculum,
    all_balls_done,
    all_done_time_bonus,
    ball_heading_tracking,
    ball_near_tanh,
    ball_touch_fine,
    ball_penetration,
    ball_progress,
    ball_state,
    ball_success,
    ball_success_after_wait,
    ball_velocity_tracking,
    feet_air_time_far_ball,
    feet_air_time_seek,
    feet_offset_ema,
    feet_too_close,
    flight_phase,
    foot_air_too_long,
    feet_stance_near_ball,
    joint_deviation_near_ball,
    lateral_walk_far_ball,
    speed_over_limit,
    stand_still_near_ball,
    wait_stand_still,
)
