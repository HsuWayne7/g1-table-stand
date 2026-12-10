"""Left-right mirror augmentation for the G1 29-DoF walking policy (RSL-RL symmetry_cfg.data_augmentation_func).

Each sample is also trained in its mirrored form (left <-> right), so the policy cannot prefer one side; this targets
the walk29f/g drift (turns left ~0.12 rad/s and slides right when told to walk straight).

Mirror (reflection through the robot's x-z plane):
  * base_lin_vel, projected_gravity: (x, y, z) -> (x, -y, z)
  * base_ang_vel:                    (x, y, z) -> (-x, y, -z)
  * velocity_commands:               (vx, vy, wz) -> (vx, -vy, -wz)
  * joint terms (joint_pos_rel, joint_vel_rel, last_action) and actions: swap left_* <-> right_*, negate roll and yaw
    joints (G1 left and right roll / yaw joints share the same axis, so mirroring flips their sign; pitch, knee and
    elbow joints keep their sign; the URDF limits are mirrored the same way).
Observation history is laid out per term as (history, dim) flattened, so each term's per-step map is tiled.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

_VEC_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}
_JOINT_TERMS = ("joint_pos_rel", "joint_vel_rel", "last_action")


def _joint_map(names: list[str]) -> tuple[list[int], list[float]]:
    perm, sign = [], []
    for n in names:
        if n.startswith("left_"):
            m = "right_" + n[len("left_"):]
        elif n.startswith("right_"):
            m = "left_" + n[len("right_"):]
        else:
            m = n
        perm.append(names.index(m))
        sign.append(-1.0 if ("roll" in n or "yaw" in n) else 1.0)
    return perm, sign


def _build(env) -> dict:
    """Index / sign tensors per observation group plus the action map, cached on the env."""
    env = env.unwrapped
    cache = getattr(env, "_g1_mirror_cache", None)
    if cache is not None:
        return cache
    names = list(env.scene["robot"].joint_names)
    act_names = list(env.action_manager.get_term("JointPositionAction")._joint_names)
    assert act_names == names, "action joint order differs from robot joint order"
    jperm, jsign = _joint_map(names)
    om = env.observation_manager
    cache = {"action": (torch.tensor(jperm, device=env.device), torch.tensor(jsign, device=env.device))}
    for group in ("policy", "critic"):
        perm, sign, off = [], [], 0
        for term, cfg, dims in zip(om.active_terms[group], om._group_obs_term_cfgs[group], om.group_obs_term_dim[group]):
            h = max(cfg.history_length, 1)
            d = dims[0] // h
            if term in _VEC_SIGNS:
                p, s = list(range(3)), list(_VEC_SIGNS[term])
            elif term in _JOINT_TERMS:
                p, s = jperm, jsign
            else:
                raise ValueError(f"no mirror rule for observation term '{term}'")
            assert len(p) == d, f"{group}/{term}: per-step dim {d} != {len(p)}"
            for k in range(h):
                base = off + k * d
                perm += [base + i for i in p]
                sign += s
            off += dims[0]
        cache[group] = (torch.tensor(perm, device=env.device), torch.tensor(sign, device=env.device))
    env._g1_mirror_cache = cache
    return cache


@torch.no_grad()
def compute_symmetric_states(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """Returns (original + mirrored) observations and actions, stacked along the batch dimension."""
    c = _build(env)
    obs_aug = None
    if obs is not None:
        b = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in ("policy", "critic"):
            if group in obs.keys():
                perm, sign = c[group]
                obs_aug[group][b:] = obs[group][:, perm] * sign
    act_aug = None
    if actions is not None:
        perm, sign = c["action"]
        act_aug = torch.cat([actions, actions[:, perm] * sign], dim=0)
    return obs_aug, act_aug
