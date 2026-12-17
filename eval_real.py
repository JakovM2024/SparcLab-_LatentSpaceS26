"""Evaluate the real-rig pipeline (world model, margin, value) against what actually happened.

The sim checks (check_dino_wm.py, safety_filter.py, diagnose_policy.py) compare against the simulated
pendulum, so they do not apply to rig data. Here the answer key is the recording itself: the encoder
angle theta (labels), the recorded actions, and what happened next.

1. World model, open loop. From real windows (frames k-2..k), roll the model forward with the actions
   that were really sent and compare its predicted theta (proprio head) after 0.25 / 0.5 / 1 s with the
   recorded theta. Baselines: "no change" (theta_k) and "constant velocity" (theta_k + omega_k t).
   Token error is reported relative to "copy the last frame".
2. Margin l(z): accuracy, unsafe-called-safe (FP, the dangerous error), and accuracy near the boundary.
3. Value V(z) = Q(z, pi_safe(z)) vs the outcome of the recording:
   - frames that stayed safe for >= --safe-sec afterwards were viable -> V < 0 there is CONSERVATIVE
   - frames that were already failed -> V > 0 there is DANGEROUS (V should be <= l < 0)
   - mean V binned by time until the recording failed (should rise with time to failure)
   (The recorded actions are not pi_safe, so a failure in the recording does not prove a frame was
   doomed; only the two checks above are clean.)

HELD-OUT DATA: train_dynamics.py trains on every episode it is given. For an honest number, keep some
sessions out of training and evaluate on those:
    python3 rig/merge_real.py data/real/raw/<eval sessions> --keep-full --require-check --out-dir data/real_eval/trajectories
    python3 cache_features.py --data-dir data/real_eval/trajectories --out-dir data/real_eval/dino_tokens --obs-key obs_full
    python3 eval_real.py --tokens-dir data/real_eval/dino_tokens --name real --run-name real_heldout
Without that, `python3 eval_real.py --name real` evaluates on the training data (prints a warning).
"""
import argparse
import json
import os

import numpy as np
import torch

from data_collectionINVP import available_policies
from dino_wm import HISTORY_FRAMES, load_wm, episode_states, proprio
from latent_encoder import Margin
from value_function import load_actor, load_critic, safety_value

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="real", help="model set: data/models/{dynamics,margin,value}_<name>*")
    p.add_argument("--tokens-dir", default="data/real/dino_tokens")
    p.add_argument("--wm-path", default=None)
    p.add_argument("--margin", default=None)
    p.add_argument("--value-prefix", default=None)
    p.add_argument("--margin-hidden", type=int, default=512)
    p.add_argument("--margin-bound", type=float, default=1.0)
    p.add_argument("--fail-angle", type=float, default=0.4)
    p.add_argument("--band", type=float, default=0.05, help="boundary band half-width [rad] for band accuracy")
    p.add_argument("--horizons-sec", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    p.add_argument("--safe-sec", type=float, default=1.0, help="'stayed safe' lookahead for the V check")
    p.add_argument("--max-starts", type=int, default=2000, help="world-model rollout start windows")
    p.add_argument("--moving", type=float, default=0.05, help="'moving' window: |theta change| > this [rad]")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None, help="write data/runs/eval_<run-name>.json")
    p.add_argument("--plot", default=None, help="save a summary figure here")
    a = p.parse_args()
    a.wm_path = a.wm_path or f"data/models/dynamics_{a.name}.pt"
    a.margin = a.margin or f"data/models/margin_{a.name}.pt"
    a.value_prefix = a.value_prefix or f"data/models/value_{a.name}"
    return a


def load_episodes(tokens_dir):
    data_dir = os.path.join(tokens_dir, "..", "trajectories")
    eps, dt = [], None
    for name in available_policies(data_dir):
        d = np.load(os.path.join(tokens_dir, f"{name}_policy.npz"))
        dt = float(d["dt"]) if "dt" in d else dt
        # read every array ONCE: each d[key] access on an .npz decompresses the whole array again
        tokens = d["tokens"]                                   # (N, 256, 384) float16, kept as one array
        theta, omega = d["theta"].astype(np.float32), d["omega"].astype(np.float32)
        safe = d["safe"].astype(bool)
        fs, as_ = d["episode_starts"], d["action_starts"]
        acts = d["actions"].reshape(len(d["actions"]), -1)[:, 0].astype(np.float32)
        for i in range(len(fs) - 1):
            f0, f1 = int(fs[i]), int(fs[i + 1])
            eps.append({"tokens": tokens[f0:f1], "actions": acts[int(as_[i]):int(as_[i + 1])],
                        "theta": theta[f0:f1], "omega": omega[f0:f1], "safe": safe[f0:f1], "policy": name})
        del d
    return eps, dt


@torch.no_grad()
def rollout(model, hist, acts, future, states):
    """hist (B,3,256,384) frames k-2..k, acts (B,3) actions at k-2..k, future (B,T) actions at k+1..k+T,
    states (B,3,S) or None -> predicted tokens (B,T,256,384) and states (B,T,S) for frames k+1..k+T."""
    toks, sts = [], []
    with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
        for j in range(future.shape[1]):
            feats = model.forward_features(hist, acts, states)
            nxt = model.predict_next_tokens(feats).float()
            toks.append(nxt)
            hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
            acts = torch.cat([acts[:, 1:], future[:, j:j + 1]], 1)
            if model.state_dim:
                ns = model.predict_next_state(feats, states).float()
                sts.append(ns)
                states = torch.cat([states[:, 1:], ns[:, None]], 1)
    return torch.stack(toks, 1), (torch.stack(sts, 1) if sts else None)


def eval_world_model(model, eps, dt, a, rng):
    W, H = HISTORY_FRAMES, [max(1, round(h / dt)) for h in a.horizons_sec]
    T = max(H)
    starts = [(e, k) for e, ep in enumerate(eps) for k in range(W - 1, len(ep["tokens"]) - T)]
    if not starts:
        print(f"  no episode is long enough for a {T}-step rollout")
        return {}
    if len(starts) > a.max_starts:
        starts = [starts[i] for i in rng.choice(len(starts), a.max_starts, replace=False)]
    th_err = {h: [] for h in H}; nc_err = {h: [] for h in H}; cv_err = {h: [] for h in H}
    tok_err = {h: [] for h in H}; copy_err = {h: [] for h in H}
    for b in range(0, len(starts), a.batch):
        chunk = starts[b:b + a.batch]
        hist = torch.from_numpy(np.stack([eps[e]["tokens"][k - W + 1:k + 1] for e, k in chunk])).to(DEVICE).float()
        acts = torch.from_numpy(np.stack([eps[e]["actions"][k - W + 1:k + 1] for e, k in chunk])).to(DEVICE)
        fut = torch.from_numpy(np.stack([eps[e]["actions"][k + 1:k + 1 + T] if k + 1 + T <= len(eps[e]["actions"])
                                         else np.pad(eps[e]["actions"][k + 1:], (0, k + 1 + T - len(eps[e]["actions"])))
                                         for e, k in chunk])).to(DEVICE)
        st = (torch.from_numpy(np.stack([proprio(eps[e]["theta"][k - W + 1:k + 1], eps[e]["omega"][k - W + 1:k + 1],
                                                 model.state_dim) for e, k in chunk])).to(DEVICE)
              if model.state_dim else None)
        ptok, pst = rollout(model, hist, acts, fut, st)
        for h in H:
            true_tok = torch.from_numpy(np.stack([eps[e]["tokens"][k + h] for e, k in chunk])).to(DEVICE).float()
            tok_err[h] += ((ptok[:, h - 1] - true_tok) ** 2).mean((1, 2)).tolist()
            copy_err[h] += ((hist[:, -1] - true_tok) ** 2).mean((1, 2)).tolist()
            th_true = np.array([eps[e]["theta"][k + h] for e, k in chunk])
            th0 = np.array([eps[e]["theta"][k] for e, k in chunk])
            om0 = np.array([eps[e]["omega"][k] for e, k in chunk])
            nc_err[h] += np.abs(th0 - th_true).tolist()
            cv_err[h] += np.abs(th0 + om0 * h * dt - th_true).tolist()
            if pst is not None:
                th_err[h] += np.abs(pst[:, h - 1, 0].cpu().numpy() - th_true).tolist()
    out = {"n_starts": len(starts)}
    print(f"\n1. World model, open loop with the recorded actions ({len(starts)} start windows)")
    print("   |theta error| [rad]: mean (90th percentile). 'moving' = windows where theta really changed by")
    print(f"   > {a.moving:g} rad over the horizon (still windows make every predictor look perfect).")
    print(f"   {'horizon':>8} {'':6} {'model':>15} {'no change':>15} {'const vel':>15} {'n':>6}   token MSE / copy-last")
    for h, hs in zip(H, a.horizons_sec):
        nc, cv = np.array(nc_err[h]), np.array(cv_err[h])
        md = np.array(th_err[h]) if th_err[h] else None
        moving = nc > a.moving
        row = {"steps": h, "token_mse_ratio": float(np.mean(tok_err[h]) / max(np.mean(copy_err[h]), 1e-12)),
               "frac_moving": float(moving.mean())}
        for tag, sel in (("all", np.ones_like(moving)), ("moving", moving)):
            if not sel.any():
                continue
            f = lambda x: {"mean": float(x[sel].mean()), "p90": float(np.percentile(x[sel], 90))}
            row[tag] = {"model": f(md) if md is not None else None, "no_change": f(nc), "const_vel": f(cv),
                        "n": int(sel.sum())}
            r = row[tag]
            ms = f"{r['model']['mean']:.3f} ({r['model']['p90']:.3f})" if r["model"] else "n/a"
            print(f"   {hs:7.2f}s {tag:>6} {ms:>15} "
                  f"{r['no_change']['mean']:.3f} ({r['no_change']['p90']:.3f}) "
                  f"{r['const_vel']['mean']:.3f} ({r['const_vel']['p90']:.3f}) {r['n']:6d}"
                  + (f"   {row['token_mse_ratio']:.2f}" if tag == "all" else ""))
        out[f"{hs:.2f}s"] = row
    print("   model should beat both baselines, above all on 'moving'; token ratio < 1 = better than repeating the last frame")
    return out


@torch.no_grad()
def eval_margin_value(model, margin, actor, critic, eps, dt, a):
    W = HISTORY_FRAMES
    n_safe = max(1, round(a.safe_sec / dt))
    L, V, safe, theta, ttf, stayed = [], [], [], [], [], []
    for ep in eps:
        if len(ep["tokens"]) < W:
            continue
        st = proprio(ep["theta"], ep["omega"], model.state_dim) if model.state_dim else None
        z = episode_states(model, ep["tokens"], ep["actions"], DEVICE, a.batch, st).to(DEVICE)   # frames W-1..
        L.append(margin(z).cpu().numpy())
        V.append(safety_value(actor, critic, z).cpu().numpy())
        s = ep["safe"][W - 1:]
        n = len(s)
        fail_idx = np.where(~ep["safe"])[0]
        for j in range(n):
            k = j + W - 1
            later = fail_idx[fail_idx >= k]
            ttf.append((later[0] - k) * dt if len(later) else np.inf)
            # stayed safe for n_safe frames AND the recording is long enough to know it
            stayed.append(bool((k + n_safe < len(ep["safe"])) and ep["safe"][k:k + n_safe + 1].all()))
        safe.append(s); theta.append(ep["theta"][W - 1:])
    L, V, safe, theta = map(np.concatenate, (L, V, safe, theta))
    ttf, stayed = np.array(ttf), np.array(stayed)

    pred_safe = L > 0
    band = np.abs(np.abs(theta) - a.fail_angle) <= a.band
    m = {"n_frames": int(len(L)), "frac_failed": float((~safe).mean()),
         "acc": float((pred_safe == safe).mean()),
         "unsafe_called_safe": float((pred_safe & ~safe).sum() / max((~safe).sum(), 1)),
         "safe_called_unsafe": float((~pred_safe & safe).sum() / max(safe.sum(), 1)),
         "band_acc": float((pred_safe[band] == safe[band]).mean()) if band.any() else None,
         "band_frames": int(band.sum())}
    print(f"\n2. Margin l(z) on {len(L)} frames ({m['frac_failed']:.1%} failed)")
    print(f"   accuracy {m['acc']:.3f}   unsafe called safe {m['unsafe_called_safe']:.3f} (dangerous)   "
          f"safe called unsafe {m['safe_called_unsafe']:.3f}")
    if m["band_acc"] is not None:
        print(f"   near the boundary (|theta| within {a.band} of {a.fail_angle}, {m['band_frames']} frames): "
              f"accuracy {m['band_acc']:.3f}")

    bins = [(0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, np.inf)]
    v = {"failed_but_V_pos": float((V[~safe] > 0).mean()) if (~safe).any() else None,
         "stayed_safe_but_V_neg": float((V[stayed] < 0).mean()) if stayed.any() else None,
         "n_stayed_safe": int(stayed.sum()), "V_above_l": float((V > L + 1e-3).mean()),
         "V_by_time_to_failure": {}}
    print(f"\n3. Value V(z) = Q(z, pi_safe(z))")
    if v["failed_but_V_pos"] is not None:
        print(f"   already failed but V > 0: {v['failed_but_V_pos']:.3f}   (dangerous; should be ~0)")
    if v["stayed_safe_but_V_neg"] is not None:
        print(f"   stayed safe >= {a.safe_sec:g} s but V < 0: {v['stayed_safe_but_V_neg']:.3f}   "
              f"(conservative; {v['n_stayed_safe']} frames)")
    print(f"   V above l: {v['V_above_l']:.3f}   (V should never exceed l)")
    print("   mean V by time until the recording failed (should increase):")
    for lo, hi in bins:
        sel = safe & (ttf >= lo) & (ttf < hi)
        if sel.any():
            key = f"{lo:g}-{hi:g}s" if np.isfinite(hi) else f">{lo:g}s / never"
            v["V_by_time_to_failure"][key] = {"mean_V": float(V[sel].mean()), "frac_V_neg": float((V[sel] < 0).mean()),
                                              "n": int(sel.sum())}
            print(f"     {key:>14}: mean V {V[sel].mean():+.3f}   V<0 {(V[sel] < 0).mean():.2f}   ({sel.sum()} frames)")
    return m, v, (L, V, safe, theta, ttf)


def main():
    a = parse_args()
    rng = np.random.default_rng(a.seed)
    if os.path.normpath(a.tokens_dir) == os.path.normpath("data/real/dino_tokens"):
        print("WARNING: evaluating on the training data (data/real/dino_tokens): numbers are optimistic. "
              "See the docstring for a held-out set.")
    eps, dt = load_episodes(a.tokens_dir)
    print(f"{len(eps)} episodes, dt {dt:.4f} s, models: {a.wm_path}, {a.margin}, {a.value_prefix}_*")

    model = load_wm(a.wm_path, DEVICE)
    D = model.total_dim
    margin = Margin(latent_size=D, hidden_size=a.margin_hidden, bound=a.margin_bound)
    margin.load_state_dict(torch.load(a.margin, weights_only=True, map_location=DEVICE))
    margin.to(DEVICE).eval()
    actor = load_actor(f"{a.value_prefix}_actor.pt", latent_size=D, device=DEVICE)
    critic = load_critic(f"{a.value_prefix}_critic.pt", latent_size=D, device=DEVICE)

    wm = eval_world_model(model, eps, dt, a, rng)
    m, v, arrays = eval_margin_value(model, margin, actor, critic, eps, dt, a)

    if a.run_name:
        os.makedirs("data/runs", exist_ok=True)
        path = f"data/runs/eval_{a.run_name}.json"
        json.dump({"config": vars(a), "world_model": wm, "margin": m, "value": v}, open(path, "w"), indent=2)
        print(f"\nsaved {path}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        L, V, safe, theta, ttf = arrays
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].scatter(theta, L, s=2, c=np.where(safe, "tab:blue", "tab:red"))
        ax[0].axhline(0, c="k", lw=.5); ax[0].axvline(a.fail_angle, ls="--", c="gray"); ax[0].axvline(-a.fail_angle, ls="--", c="gray")
        ax[0].set_xlabel("theta (encoder) [rad]"); ax[0].set_ylabel("margin l(z)"); ax[0].set_title("margin vs angle (red = failed)")
        ax[1].scatter(theta, V, s=2, c=np.where(safe, "tab:blue", "tab:red"))
        ax[1].axhline(0, c="k", lw=.5); ax[1].axvline(a.fail_angle, ls="--", c="gray"); ax[1].axvline(-a.fail_angle, ls="--", c="gray")
        ax[1].set_xlabel("theta [rad]"); ax[1].set_ylabel("V(z)"); ax[1].set_title("value vs angle")
        fin = np.isfinite(ttf) & safe
        ax[2].scatter(ttf[fin], V[fin], s=2)
        ax[2].axhline(0, c="k", lw=.5); ax[2].set_xlabel("time until the recording failed [s]"); ax[2].set_ylabel("V(z)")
        ax[2].set_title("value vs time to failure (safe frames)")
        for x in ax:
            x.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(a.plot, dpi=100)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
