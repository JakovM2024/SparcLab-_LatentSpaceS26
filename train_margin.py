"""Train the latent margin function l(z): > 0 safe, < 0 failed.

Freezes the VideoTransformer, precomputes 400-d mean-pooled features, then trains
a standalone Margin MLP on those features with hinge + WGAN rank + gradient penalty.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.optim as optim
from latent_encoder import Margin

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 256
FAIL_BAND = (0.35, 0.45)  # |theta| range near the boundary, where errors concentrate


def parse_args():
    p = argparse.ArgumentParser(description="Train the latent margin function l(z).")
    p.add_argument("--tokens-dir", default="data/dino_tokens", help="cached DINO tokens")
    p.add_argument("--wm-path", default="data/models/dynamics_wm.pt", help="trained VideoTransformer")
    p.add_argument("--latent-size", type=int, default=None, help="default: the world model's total_dim")
    p.add_argument("--hidden-size", type=int, default=128, help="margin MLP hidden size")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-hinge", type=float, default=1.0, help="hinge / sign loss weight")
    p.add_argument("--hinge-delta", type=float, default=1.0,
                   help="hinge targets +-delta; LatentCBF uses delta = 0 (a pure sign term that pins the zero "
                        "level set). delta 1 with a small --beta needs a latent gap >= 2/beta between classes")
    p.add_argument("--lambda-rank", type=float, default=0.0,
                   help="WGAN ranking term E_fail[m] - E_safe[m] (paper eq. 8); 0 disables")
    p.add_argument("--lambda-gp", type=float, default=1.0, help="gradient penalty weight")
    p.add_argument("--beta", type=float, default=1.0, help="target gradient norm in the penalty")
    p.add_argument("--one-sided-gp", action="store_true",
                   help="penalize only ||grad|| > beta (bounds the slope instead of fixing it)")
    p.add_argument("--bound", type=float, default=2.0, help="margin output lies in (-bound, bound)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/models/margin_wm.pt")
    p.add_argument("--run-name", default=None,
                   help="if set, write config + final metrics to data/runs/<run-name>.json")
    return p.parse_args()


def gradient_penalty(margin, z_safe, z_fail, beta, one_sided):
    alpha = torch.rand(len(z_safe), 1, device=z_safe.device)
    z_hat = (alpha * z_safe + (1 - alpha) * z_fail).requires_grad_(True)
    grad = torch.autograd.grad(margin(z_hat).sum(), z_hat, create_graph=True)[0]
    gap = grad.norm(dim=1) - beta
    if one_sided:
        gap = torch.relu(gap)
    return (gap ** 2).mean()


def margin_loss(margin, z_safe, z_fail, args):
    """lambda_hinge * hinge  +  lambda_rank * (E_fail[m] - E_safe[m])  +  lambda_gp * GP."""
    m_safe, m_fail = margin(z_safe), margin(z_fail)
    d = args.hinge_delta
    hinge = torch.relu(d - m_safe).mean() + torch.relu(d + m_fail).mean()
    rank = m_fail.mean() - m_safe.mean()
    gp = gradient_penalty(margin, z_safe, z_fail, args.beta, args.one_sided_gp)
    total = args.lambda_hinge * hinge + args.lambda_rank * rank + args.lambda_gp * gp
    return total, {"hinge": hinge.item(), "rank": rank.item(), "gp": gp.item()}


@torch.no_grad()
def boundary_distances(z_safe, z_fail, max_points=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    zs = z_safe[torch.randperm(len(z_safe), generator=g)[:max_points]]
    zf = z_fail[torch.randperm(len(z_fail), generator=g)[:max_points]]
    d = torch.cdist(zf, zs).min(dim=1).values.cpu().numpy()
    return {q: float(np.quantile(d, q)) for q in (0.0, 0.1, 0.5, 0.9)}


@torch.no_grad()
def evaluate(margin, z, safe, theta, episode_starts):
    m = margin(z).cpu().numpy()
    pred = m > 0
    out = {
        "TP": float(np.mean(pred & safe)), "TN": float(np.mean(~pred & ~safe)),
        "FP": float(np.mean(pred & ~safe)), "FN": float(np.mean(~pred & safe)),
    }
    out["acc"] = out["TP"] + out["TN"]
    band = (np.abs(theta) >= FAIL_BAND[0]) & (np.abs(theta) <= FAIL_BAND[1])
    out["band_acc"] = float(np.mean(pred[band] == safe[band])) if band.any() else float("nan")
    max_deltas = [np.abs(np.diff(m[s:e])).max()
                  for s, e in zip(episode_starts[:-1], episode_starts[1:]) if e - s > 1]
    out["max_dm_mean"] = float(np.mean(max_deltas))
    out["max_dm_std"] = float(np.std(max_deltas))
    return out


def fmt(e):
    return (f"acc {e['acc']:.3f}  band acc {e['band_acc']:.3f}  "
            f"TP {e['TP']:.3f} TN {e['TN']:.3f} FP {e['FP']:.3f} FN {e['FN']:.3f}  "
            f"max|dm| {e['max_dm_mean']:.3f}±{e['max_dm_std']:.3f}")


@torch.no_grad()
def precompute_wm_features(model, tokens_dir, val_fraction=0.1, seed=0,
                           batch_size=16, device="cpu"):
    """Run the frozen VideoTransformer on all token windows, return mean-pooled features."""
    from dino_wm import HISTORY_FRAMES, episode_states, proprio
    from data_collectionINVP import available_policies as _ap

    policies = _ap(os.path.join(tokens_dir, "..", "trajectories"))
    if not policies:
        npz_files = sorted(f for f in os.listdir(tokens_dir) if f.endswith("_policy.npz"))
        policies = [f.replace("_policy.npz", "") for f in npz_files]

    all_features, all_safe, all_theta, all_ep_starts = [], [], [], []
    offset = 0

    for name in policies:
        d = np.load(os.path.join(tokens_dir, f"{name}_policy.npz"))
        tokens = d["tokens"]
        actions = d["actions"].astype(np.float32)
        safe = d["safe"]
        theta = d["theta"]
        states = proprio(theta, d["omega"], model.state_dim) if model.state_dim else None
        ep_starts = d["episode_starts"]
        ac_starts = d["action_starts"]

        for i in range(len(ep_starts) - 1):
            f0, f1 = int(ep_starts[i]), int(ep_starts[i + 1])
            a0, a1 = int(ac_starts[i]), int(ac_starts[i + 1])
            ep_tokens = tokens[f0:f1]
            ep_actions = actions[a0:a1]
            ep_safe = safe[f0:f1]
            ep_theta = theta[f0:f1]
            W = HISTORY_FRAMES

            if len(ep_tokens) < W:
                continue

            # state at frame k (k = W-1 .. T), labelled with frame k's own safety; see dino_wm.py
            ep_feats = episode_states(model, ep_tokens, ep_actions.reshape(len(ep_actions), -1)[:, 0],
                                      device, batch_size,
                                      states[f0:f1] if states is not None else None)
            ep_safe, ep_theta = ep_safe[W - 1:], ep_theta[W - 1:]
            all_features.append(ep_feats)
            all_safe.append(ep_safe)
            all_theta.append(ep_theta)
            all_ep_starts.append(offset)
            offset += len(ep_feats)

    all_ep_starts.append(offset)
    features = torch.cat(all_features).numpy()
    safe = np.concatenate(all_safe)
    theta = np.concatenate(all_theta)
    ep_starts = np.array(all_ep_starts)

    rng = np.random.RandomState(seed)
    n_ep = len(ep_starts) - 1
    perm = rng.permutation(n_ep)
    n_val = max(1, int(n_ep * val_fraction))
    val_eps = set(perm[:n_val])

    train_idx = np.concatenate([np.arange(ep_starts[i], ep_starts[i + 1])
                                for i in range(n_ep) if i not in val_eps])
    val_idx = np.concatenate([np.arange(ep_starts[i], ep_starts[i + 1])
                              for i in range(n_ep) if i in val_eps])

    def _subset(idx):
        return {"features": features[idx], "safe": safe[idx].astype(bool),
                "theta": theta[idx], "episode_starts": np.array([0, len(idx)])}
    return _subset(train_idx), _subset(val_idx)


if __name__ == "__main__":
    args = parse_args()
    assert args.bound > args.hinge_delta, "bound must exceed the hinge targets (+-delta)"
    torch.manual_seed(args.seed)

    from dino_wm import load_wm
    wm_model = load_wm(args.wm_path, DEVICE)
    if args.latent_size is None:
        args.latent_size = wm_model.total_dim
    assert args.latent_size == wm_model.total_dim, "latent size must match the world model"
    for p in wm_model.parameters():
        p.requires_grad_(False)

    print(f"latent_size={args.latent_size}  hidden={args.hidden_size}")
    print("Precomputing transformer features (frozen VideoTransformer)...")
    train, val = precompute_wm_features(
        wm_model, args.tokens_dir, args.val_fraction, args.seed,
        batch_size=16, device=DEVICE)
    z_train = torch.from_numpy(train["features"]).float().to(DEVICE)
    z_val = torch.from_numpy(val["features"]).float().to(DEVICE)

    safe_train = torch.from_numpy(train["safe"]).to(DEVICE)
    z_safe, z_fail = z_train[safe_train], z_train[~safe_train]
    print(f"train: {len(z_safe)} safe / {len(z_fail)} failed latents   val: {len(z_val)} frames")

    d = boundary_distances(z_safe, z_fail, seed=args.seed)
    print("nearest-safe distance from failed latents: "
          + "  ".join(f"q{int(q * 100)}={v:.3f}" for q, v in d.items())
          + f"   (hinge at +-{args.hinge_delta:g} with slope beta={args.beta} needs >= "
            f"{2 * args.hinge_delta / args.beta:.2f})")

    margin = Margin(latent_size=args.latent_size, hidden_size=args.hidden_size, bound=args.bound).to(DEVICE)
    optimizer = optim.Adam(margin.parameters(), lr=args.lr)
    steps_per_epoch = max(1, len(z_safe) // BATCH_SIZE)

    for epoch in range(args.epochs):
        sums = {"total": 0.0, "hinge": 0.0, "rank": 0.0, "gp": 0.0}
        for _ in range(steps_per_epoch):
            s = z_safe[torch.randint(len(z_safe), (BATCH_SIZE,))]
            u = z_fail[torch.randint(len(z_fail), (BATCH_SIZE,))]
            loss, parts = margin_loss(margin, s, u, args)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums["total"] += loss.item()
            for k, v in parts.items():
                sums[k] += v

        avg = {k: v / steps_per_epoch for k, v in sums.items()}
        ev = evaluate(margin, z_val, val["safe"], val["theta"], val["episode_starts"])
        print(f"Epoch {epoch + 1}/{args.epochs}  loss {avg['total']:.4f} "
              f"(hinge {avg['hinge']:.3f} rank {avg['rank']:.3f} gp {avg['gp']:.3f})  | val {fmt(ev)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(margin.state_dict(), args.out)
    print(f"Margin saved to {args.out}")

    if args.run_name:
        os.makedirs("data/runs", exist_ok=True)
        path = f"data/runs/{args.run_name}.json"
        with open(path, "w") as f:
            json.dump({"config": vars(args), "boundary_distances": d, "final_loss": avg,
                       "val": ev}, f, indent=2)
        print(f"Metrics written to {path}")
