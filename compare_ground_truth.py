"""Compare a DINO-WM value function against ground_truth.py on every recorded dataset state.

Encodes each dataset frame with the world model, evaluates V = Q(z, pi(z)) and the margin l(z), and
compares sign(V) with the true viability value at the recorded (theta, omega). Reports the dangerous
error (unsafe called safe, per truly-unsafe state) separately from the conservative one, overall,
inside the constraint, on doomed-but-not-failed states, near the boundary and per data policy.

    venv/bin/python compare_ground_truth.py --prefix data/models/value_wm2 --run-name wm2
    -> data/runs/gt_wm2.json
"""
import argparse, json, os
import numpy as np
import torch

from enviornment import FAIL_ANGLE, make_env, add_env_args
from ground_truth import viability_grid, _bilinear
from dino_wm import load_wm, proprio, HISTORY_FRAMES, episode_states
from value_function import load_actor, load_critic, safety_value
from latent_encoder import Margin

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="data/models/value_wm2")
p.add_argument("--wm-path", default="data/models/dynamics_wm2.pt")
p.add_argument("--margin", default="data/models/margin_wm2.pt")
p.add_argument("--margin-hidden", type=int, default=512)
p.add_argument("--margin-bound", type=float, default=1.0)
p.add_argument("--tokens-dir", default="data/dino_tokens")
p.add_argument("--data-dir", default="data/trajectories")
p.add_argument("--run-name", default=None)
add_env_args(p)
args = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = make_env(args, args.data_dir)
thetas, omegas, Vgt = viability_grid(env=env)

wm = load_wm(args.wm_path, dev).eval()
D, S = wm.total_dim, wm.state_dim
actor = load_actor(args.prefix + "_actor.pt", D, dev).to(dev).eval()
critic = load_critic(args.prefix + "_critic.pt", D, dev).to(dev).eval()
margin = Margin(latent_size=D, hidden_size=args.margin_hidden, bound=args.margin_bound)
margin.load_state_dict(torch.load(args.margin, weights_only=True, map_location=dev))
margin.to(dev).eval()

W = HISTORY_FRAMES
TH, OM, V, L, POL = [], [], [], [], []
for f in sorted(os.listdir(args.tokens_dir)):
    if not f.endswith("_policy.npz"):
        continue
    name = f.replace("_policy.npz", "")
    tk = np.load(os.path.join(args.tokens_dir, f))
    tr = np.load(os.path.join(args.data_dir, f))
    tokens = tk["tokens"]
    acts = tk["actions"].astype(np.float32).reshape(len(tk["actions"]), -1)[:, 0]
    prop = proprio(tr["theta"], tr["omega"], S) if S else None
    es, as_ = tk["episode_starts"], tk["action_starts"]
    assert np.array_equal(es, tr["episode_starts"]), name
    for i in range(len(es) - 1):
        f0, f1, a0, a1 = int(es[i]), int(es[i + 1]), int(as_[i]), int(as_[i + 1])
        if f1 - f0 < W + 1:
            continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            s = episode_states(wm, tokens[f0:f1], acts[a0:a1], dev, ep_proprio=prop[f0:f1] if S else None).float().to(dev)  # frames W-1 .. T
        with torch.no_grad():
            w = s.unsqueeze(1)
            V.append(safety_value(actor, critic, w).float().reshape(-1).cpu().numpy())
            L.append(margin(s).float().reshape(-1).cpu().numpy())
        TH.append(tr["theta"][f0 + W - 1:f1]); OM.append(tr["omega"][f0 + W - 1:f1])
        POL += [name] * (f1 - f0 - W + 1)

TH, OM, V, L = (np.concatenate(x) for x in (TH, OM, V, L))
POL = np.array(POL)
in_grid = (np.abs(OM) <= omegas[-1]) & (np.abs(TH) <= thetas[-1])
gt = _bilinear(Vgt, thetas, omegas, TH, OM)
gt_safe = (gt >= 0) & in_grid            # outside the grid (|theta|>0.6 or |omega|>3) counted unsafe
v_safe = V >= 0


def stats(mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    g, v = gt_safe[mask], v_safe[mask]
    return {
        "n": n,
        "sign_agreement": float((g == v).mean()),
        "unsafe_called_safe": float((~g & v).sum() / max((~g).sum(), 1)),   # dangerous, per truly-unsafe state
        "safe_called_unsafe": float((g & ~v).sum() / max(g.sum(), 1)),      # conservative, per truly-safe state
        "frac_gt_unsafe": float((~g).mean()),
        "frac_V_neg": float((~v).mean()),
    }


inside = np.abs(TH) <= FAIL_ANGLE
res = {
    "prefix": args.prefix,
    "all": stats(np.ones_like(v_safe)),
    "inside_constraint |theta|<=0.4": stats(inside),
    "doomed_but_not_failed": stats(inside & ~gt_safe),
    "boundary |V_gt|<0.05": stats(inside & (np.abs(gt) < 0.05)),
    "margin_sign_vs_|theta|<=0.4": float(((L >= 0) == inside).mean()),
    "per_policy": {p_: stats(POL == p_) for p_ in np.unique(POL)},
}
print(json.dumps(res, indent=1))
if args.run_name:
    with open(f"data/runs/gt_{args.run_name}.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote data/runs/gt_{args.run_name}.json")
