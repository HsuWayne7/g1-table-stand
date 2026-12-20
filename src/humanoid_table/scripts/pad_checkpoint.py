"""Widen the first MLP layer of an RSL-RL checkpoint for new 1D observation terms (zero weights: the new inputs
start with no effect, the policy acts exactly as before). Adam state is padded the same way; iteration reset to 0.

RSL-RL CNNModel input = [1D obs..., CNN latent], so actor columns are inserted right after the old 1D part;
the critic (MLP) gets them at the end. The new terms must be appended after the old ones in both obs groups.

  python pad_checkpoint.py IN.pt OUT.pt --actor_1d 9 --critic_in 18 --extra 20
"""

import argparse

import torch

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--actor_1d", type=int, required=True, help="old actor 1D obs size (before the CNN latent)")
p.add_argument("--critic_in", type=int, required=True, help="old critic input size")
p.add_argument("--extra", type=int, required=True, help="new 1D inputs (same for actor and critic)")
a = p.parse_args()

c = torch.load(a.src, map_location="cpu", weights_only=False)


def pad(w, at):
    z = torch.zeros(w.shape[0], a.extra, dtype=w.dtype)
    return torch.cat([w[:, :at], z, w[:, at:]], dim=1)


aw = c["actor_state_dict"]["mlp.0.weight"]
cw = c["critic_state_dict"]["mlp.0.weight"]
assert cw.shape[1] == a.critic_in, cw.shape
old_a, old_c = tuple(aw.shape), tuple(cw.shape)
c["actor_state_dict"]["mlp.0.weight"] = pad(aw, a.actor_1d)
c["critic_state_dict"]["mlp.0.weight"] = pad(cw, a.critic_in)

n_pad = 0
for st in c["optimizer_state_dict"]["state"].values():
    for k in ("exp_avg", "exp_avg_sq"):
        if k in st and tuple(st[k].shape) == old_a:
            st[k] = pad(st[k], a.actor_1d); n_pad += 1
        elif k in st and tuple(st[k].shape) == old_c:
            st[k] = pad(st[k], a.critic_in); n_pad += 1
assert n_pad == 4, f"padded {n_pad} Adam buffers, expected 4"
c["iter"] = 0
torch.save(c, a.dst)
print(f"actor {old_a} -> {tuple(c['actor_state_dict']['mlp.0.weight'].shape)}, "
      f"critic {old_c} -> {tuple(c['critic_state_dict']['mlp.0.weight'].shape)}, saved {a.dst}")
