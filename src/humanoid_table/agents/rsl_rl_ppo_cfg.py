"""PPO settings: copied from G1FlatPPORunnerCfg (isaaclab_tasks .../velocity/config/g1/agents), plus asymmetric obs."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class TableStandPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "g1_table_stand"
    # actor sees the noisy "policy" group; critic sees the clean "critic" group with privileged terms
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class TableStandVisionPPORunnerCfg(TableStandPPORunnerCfg):
    experiment_name = "g1_table_stand_vision"


# ---------------------------------------------------------------------------------------------------------------
# Depth-image student, trained by distillation from the vis1 teacher
# ---------------------------------------------------------------------------------------------------------------
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
)


@configclass
class TableStandDepthDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    # same experiment folder as vis1, so the teacher checkpoint can be found by load_run
    experiment_name = "g1_table_stand_vision"
    load_run = "2026-11-26_15-05-07_vis1"
    load_checkpoint = "model_2999.pt"
    # (deprecated fields `policy` / `empirical_normalization` are left MISSING on purpose: rsl-rl >= 4 uses
    #  the student / teacher model configs below; setting them triggers Isaac Lab's old-format conversion)
    obs_groups = {"teacher": ["policy"], "student": ["student", "depth"]}
    # teacher must match the vis1 actor exactly (it is loaded from vis1's actor_state_dict)
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    student = RslRlCNNModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.1),
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            activation="elu",
        ),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=5.0e-4,
        gradient_length=15,
        max_grad_norm=1.0,
        loss_type="mse",
    )


# ---------------------------------------------------------------------------------------------------------------
# Depth-image policy trained from scratch with PPO (no teacher); critic keeps privileged obs (asymmetric)
# ---------------------------------------------------------------------------------------------------------------
@configclass
class TableStandDepthPPORunnerCfg(TableStandPPORunnerCfg):
    experiment_name = "g1_table_stand_depth_ppo"
    obs_groups = {"actor": ["student", "depth"], "critic": ["critic"]}
    actor = RslRlCNNModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=1.0),
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            activation="elu",
        ),
    )


# ---------------------------------------------------------------------------------------------------------------
# Ball touch (pure vision, PPO from scratch): actor = proprioception ("policy") + depth image; critic privileged
# ---------------------------------------------------------------------------------------------------------------
@configclass
class BallTouchPPORunnerCfg(TableStandDepthPPORunnerCfg):
    experiment_name = "g1_ball_touch"
    max_iterations = 6000
    obs_groups = {"actor": ["policy", "depth"], "critic": ["critic"]}


# ---------------------------------------------------------------------------------------------------------------
# Two-layer ball task, stage 1: G1 23-DoF walking skill (official G1 flat PPO settings, asymmetric critic)
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1WalkPPORunnerCfg(TableStandPPORunnerCfg):
    max_iterations = 3000
    save_interval = 100
    experiment_name = "g1_23_walk"


@configclass
class G1Walk2PPORunnerCfg(G1WalkPPORunnerCfg):
    """Unitree's G1 velocity PPO: 512-256-128, entropy 0.01."""

    max_iterations = 6000

    def __post_init__(self):
        super().__post_init__()
        self.actor.hidden_dims = [512, 256, 128]
        self.critic.hidden_dims = [512, 256, 128]
        self.algorithm.entropy_coef = 0.01


@configclass
class G1Walk29PPORunnerCfg(TableStandPPORunnerCfg):
    """Unitree's BasePPORunnerCfg (unitree_rl_lab tasks/locomotion/agents/rsl_rl_ppo_cfg.py): 24 steps, 512-256-128
    elu, init std 1.0, entropy 0.01, lr 1e-3 adaptive (kl 0.01), 5 epochs x 4 mini-batches, gamma 0.99, lam 0.95.
    Unitree runs 50000 iterations; we stop earlier."""

    max_iterations = 6000
    save_interval = 100
    experiment_name = "g1_29_walk"

    def __post_init__(self):
        super().__post_init__()
        self.actor.hidden_dims = [512, 256, 128]
        self.critic.hidden_dims = [512, 256, 128]
        self.algorithm.entropy_coef = 0.01


@configclass
class G1Walk29SymPPORunnerCfg(G1Walk29PPORunnerCfg):
    """G1Walk29PPORunnerCfg + left-right mirror data augmentation (walk29h, to remove the straight-walk drift)."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_rl.rsl_rl.symmetry_cfg import RslRlSymmetryCfg

        from ..mdp.symmetry_g1 import compute_symmetric_states

        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
        )


# ---------------------------------------------------------------------------------------------------------------
# Two-layer ball task, stage 2: upper policy (depth CNN) -> velocity command for the frozen walk29f
# ---------------------------------------------------------------------------------------------------------------
@configclass
class G1Ball29PPORunnerCfg(TableStandDepthPPORunnerCfg):
    experiment_name = "g1_ball29"
    max_iterations = 2000
    save_interval = 100
    num_steps_per_env = 24  # 2.4 s of 10 Hz decisions per rollout (each = 20 physics steps: ~7 s per iteration)
    obs_groups = {"actor": ["policy", "depth"], "critic": ["critic"]}

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.005
        # 512 envs x 24 steps / 4 = 3072 depth images per mini-batch (6144 ran out of the 8 GB GPU memory)
        self.algorithm.num_mini_batches = 4


@configclass
class G1Ball29h2PPORunnerCfg(G1Ball29PPORunnerCfg):
    """ball29h2: smaller starting action noise (std 0.5): ball29h with 1.0 jittered and learned to stand."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.distribution_cfg.init_std = 0.5
