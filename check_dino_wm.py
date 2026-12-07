"""Does the token-level DINO-WM get the pendulum's physics right? DINO-WM version of the dynamics check.

DINO tokens have no decoder, so theta is read from a (256, 384) token grid by nearest neighbour: the
closest real frame in the cached token bank (data/dino_tokens), excluding the episode being tested, and
its true theta. Nothing is fitted, so the reader cannot hide a bad model. Its own error on real frames
is reported as the "reader floor".

1. Zero-torque fall (the self-righting bug). Start tilted at rest, u = 0 in the real sim and in the model.
   The real pole falls; a self-righting model drifts back toward 0.
2. Open-loop error on recorded data. From random dataset points, roll the model forward with the recorded
   actions; report |theta_pred - theta_true| and token MSE per horizon, next to a "no change" baseline
   (keep predicting the last real frame). Note: train_dynamics.py trains on all episodes (no val split),
   so this test is in-sample.
3. Torque response (the bug behind value_wm_h8: imagined torque had ~38% of its real effect). From dataset
   states, hold +A_MAX and -A_MAX for H steps; compare theta(+) - theta(-) in the model with the real physics.
   A usable model has a ratio near 1 and the same sign almost everywhere.

Models with proprioception (state_dim > 0, see dino_wm.py) get the true (theta, omega) of the history frames
and roll their own predicted state forward; for them theta is also reported from the state head ("state"),
next to the token readout ("tokens").

Indexing follows train_dynamics.py: window tokens[t-3:t] with actions[t-3:t] predicts tokens[t]
(the last action in the window is the one applied at the last frame).

Usage:
    python3 check_dino_wm.py --run-name wm_check --save data/runs/dyn_wm_check.png
"""
import argparse
import json
import os

import numpy as np
import torch

from enviornment import Environment, dataset_config, FAIL_ANGLE, MAX_RENDER_ANGLE, DT, PHYSICS_SUBSTEPS
from data_collectionINVP import available_policies
from dino_wm import HISTORY_FRAMES, A_MAX, load_wm
from ground_truth import step_batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="data/models/dynamics_wm.pt")
    p.add_argument("--tokens-dir", default="data/dino_tokens")
    p.add_argument("--data-dir", default="data/trajectories", help="for timing (dt, substeps)")
    p.add_argument("--thetas", type=float, nargs="+", default=[0.05, 0.1, 0.15, -0.1])
    p.add_argument("--fall-sec", type=float, default=1.2)
    p.add_argument("--horizons-sec", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--n-starts", type=int, default=200)
    p.add_argument("--torque-steps", type=int, nargs="+", default=[4, 8], help="horizons of the torque test")
    p.add_argument("--batch", type=int, default=50, help="rollouts per transformer batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default=None, help="save the zero-torque plot here (otherwise shown)")
    p.add_argument("--run-name", default=None, help="writes data/runs/dyn_<name>.json")
    return p.parse_args()


class Bank:
    """All real token frames on the GPU, with true theta and episode id, for nearest-neighbour readout."""

    def __init__(self, tokens_dir, policies):
        toks, th, om, ep, self.episodes = [], [], [], [], []
        n_frames = 0
        for name in policies:
            d = np.load(os.path.join(tokens_dir, f"{name}_policy.npz"))
            t, theta, fs, as_ = d["tokens"], d["theta"], d["episode_starts"], d["action_starts"]
            act = d["actions"].reshape(len(d["actions"]), -1)[:, 0].astype(np.float32)
            toks.append(torch.from_numpy(t).flatten(1))
            th.append(theta)
            om.append(d["omega"])
            e = np.full(len(t), -1)
            for i in range(len(fs) - 1):
                eid = len(self.episodes)
                e[fs[i]:fs[i + 1]] = eid
                self.episodes.append({"f0": n_frames + int(fs[i]), "f1": n_frames + int(fs[i + 1]),
                                      "actions": act[as_[i]:as_[i + 1]]})
            ep.append(e)
            n_frames += len(t)
            del d, t
        self.tok = torch.cat(toks).to(DEVICE)                        # (N, 256*384) fp16
        del toks
        self.sq = torch.cat([(self.tok[s:s + 2048].float() ** 2).sum(1) for s in range(0, len(self.tok), 2048)])
        self.theta = torch.from_numpy(np.concatenate(th)).float().to(DEVICE)
        self.omega = torch.from_numpy(np.concatenate(om)).float().to(DEVICE)
        self.ep = torch.from_numpy(np.concatenate(ep)).to(DEVICE)

    def frames(self, idx):
        return self.tok[idx].view(-1, 256, 384)

    def states(self, idx, state_dim):
        """(theta, omega)[:state_dim] of frames idx -> (..., state_dim)"""
        return torch.stack([self.theta[idx], self.omega[idx]], -1)[..., :state_dim]

    @torch.no_grad()
    def read_theta(self, q, exclude_ep=None):
        """q (n, 256, 384) -> theta of the nearest real frame (n,). exclude_ep (n,) masks that episode."""
        q = q.reshape(len(q), -1).float()
        best = torch.full((len(q),), float("inf"), device=DEVICE)
        arg = torch.zeros(len(q), dtype=torch.long, device=DEVICE)
        for s in range(0, len(self.tok), 2048):
            b = self.tok[s:s + 2048].float()
            d = self.sq[s:s + 2048][None] - 2 * q @ b.T              # + |q|^2, constant per row
            if exclude_ep is not None:
                d[self.ep[s:s + 2048][None] == exclude_ep[:, None]] = float("inf")
            m, i = d.min(1)
            upd = m < best
            best[upd], arg[upd] = m[upd], i[upd] + s
        return self.theta[arg]


@torch.no_grad()
def rollout(model, hist, acts, future_actions, states=None):
    """hist (B, 3, 256, 384), acts (B, 3), future_actions (B, T), states (B, 3, S) or None
    -> (predicted tokens (B, T, 256, 384), predicted states (B, T, S) or None).
    Step k predicts frame k+1 from the window ending at frame k; future_actions[:, k] is the action
    applied at predicted frame k (used for the step after it)."""
    preds, spreds = [], []
    T = future_actions.shape[1]
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        for k in range(T):
            feats = model.forward_features(hist, acts, states)
            nxt = model.predict_next_tokens(feats).to(hist.dtype)
            preds.append(nxt)
            hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
            acts = torch.cat([acts[:, 1:], future_actions[:, k:k + 1]], 1)
            if model.state_dim:
                ns = model.predict_next_state(feats, states).float()
                spreds.append(ns)
                states = torch.cat([states[:, 1:], ns[:, None]], 1)
    return torch.stack(preds, 1), (torch.stack(spreds, 1) if spreds else None)


@torch.no_grad()
def zero_torque_test(env, encoder, model, bank, thetas, seconds):
    T = max(1, round(seconds / env.delta_time))
    out = []
    for th0 in thetas:
        env.reset(options={"theta0": th0, "omega0": 0.0})
        frames = [env.render()]
        real = []
        for _ in range(T):
            obs, *_ = env.step([0.0])
            real.append(float(env.state[0]))
            frames.append(obs)
        tok = encoder.encode_tokens(torch.from_numpy(np.stack(frames))).half()   # (T+1, 256, 384)
        real_read = bank.read_theta(tok[1:]).cpu().numpy()
        hist = tok[:1].expand(HISTORY_FRAMES, -1, -1)[None].contiguous()          # at rest: 3 identical frames
        st = (torch.tensor([th0, 0.0], device=DEVICE)[:model.state_dim].expand(1, HISTORY_FRAMES, -1)
              if model.state_dim else None)
        pred_tok, pred_st = rollout(model, hist, torch.zeros(1, HISTORY_FRAMES, device=DEVICE),
                                    torch.zeros(1, T, device=DEVICE), st)
        pred = bank.read_theta(pred_tok[0]).cpu().numpy()
        r = {"theta0": th0, "t": (np.arange(1, T + 1) * env.delta_time).tolist(), "real": real,
             "real_read": real_read.tolist(), "pred": pred.tolist()}
        if pred_st is not None:
            r["pred_state"] = pred_st[0, :, 0].cpu().numpy().tolist()
        out.append(r)
    return out


def first_crossing(t, th, level):
    return next((ti for ti, x in zip(t, th) if abs(x) > level), None)


def verdict(r):
    th0, real, pred = r["theta0"], np.array(r["real"]), np.array(r["pred"])
    k = int((np.abs(real) < MAX_RENDER_ANGLE).sum()) - 1
    if k < 1:
        return "n/a", None
    ratio = (pred[k] - th0) / (real[k] - th0)
    if ratio < 0.1:
        label = "SELF-RIGHTS" if ratio < 0 else "STAYS PUT"
    elif ratio < 0.5:
        label = "TOO SLOW"
    else:
        label = "FALLS"
    return label, float(ratio)


@torch.no_grad()
def open_loop_test(model, bank, horizons_sec, dt, n_starts, batch, rng):
    W = HISTORY_FRAMES
    steps = sorted({max(1, round(h / dt)) for h in horizons_sec})
    H = steps[-1]
    th_all = bank.theta.cpu().numpy()
    starts = []                                       # (episode id, t): window frames [t-W, t), predict t..t+H-1
    tries = 0
    while len(starts) < n_starts and tries < 100 * n_starts:
        tries += 1
        e = int(rng.integers(len(bank.episodes)))
        ep = bank.episodes[e]
        n = ep["f1"] - ep["f0"]
        if n < W + H + 1:                             # n frames, n - 1 actions; need actions[t-W : t+H]
            continue
        t = int(rng.integers(W, n - H))
        if np.any(np.abs(th_all[ep["f0"] + t - 1:ep["f0"] + t + H]) > MAX_RENDER_ANGLE):
            continue
        starts.append((e, t))
    th_err = {s: [] for s in steps}
    st_err = {s: [] for s in steps}
    tok_mse = {s: [] for s in steps}
    base_th, base_mse, floor = {s: [] for s in steps}, {s: [] for s in steps}, []
    for b0 in range(0, len(starts), batch):
        chunk = starts[b0:b0 + batch]
        f0 = torch.tensor([bank.episodes[e]["f0"] + t for e, t in chunk], device=DEVICE)   # first predicted frame
        ep_ids = torch.tensor([e for e, _ in chunk], device=DEVICE)
        hist = torch.stack([bank.frames(f0 - W + i) for i in range(W)], 1)
        acts = torch.tensor(np.stack([bank.episodes[e]["actions"][t - W:t + H] for e, t in chunk]), device=DEVICE)
        st = (torch.stack([bank.states(f0 - W + i, model.state_dim) for i in range(W)], 1)
              if model.state_dim else None)
        pred, pred_st = rollout(model, hist, acts[:, :W], acts[:, W:], st)  # (B, H, 256, 384)
        last_real = hist[:, -1].float()
        floor.append((bank.read_theta(bank.frames(f0), ep_ids) - bank.theta[f0]).abs())
        base_read = bank.read_theta(hist[:, -1], ep_ids)
        for s in steps:
            idx = f0 + s - 1
            true_tok = bank.frames(idx).float()
            th_err[s].append((bank.read_theta(pred[:, s - 1], ep_ids) - bank.theta[idx]).abs())
            if pred_st is not None:
                st_err[s].append((pred_st[:, s - 1, 0] - bank.theta[idx]).abs())
            tok_mse[s].append(((pred[:, s - 1].float() - true_tok) ** 2).mean((1, 2)))
            base_th[s].append((base_read - bank.theta[idx]).abs())
            base_mse[s].append(((last_real - true_tok) ** 2).mean((1, 2)))
    m = lambda xs: float(torch.cat(xs).mean())
    rows = {f"{s * dt:.2f}s ({s} steps)": {"theta_err": m(th_err[s]), "token_mse": m(tok_mse[s]),
                                           "no_change_theta_err": m(base_th[s]),
                                           "no_change_token_mse": m(base_mse[s]),
                                           "state_theta_err": m(st_err[s]) if st_err[s] else None}
            for s in steps}
    return rows, m(floor), len(starts)


@torch.no_grad()
def torque_test(model, bank, env, steps_list, n_starts, batch, rng):
    """Hold +A_MAX vs -A_MAX for H steps from dataset states; theta(+) - theta(-) in the model vs real physics."""
    W, H = HISTORY_FRAMES, max(steps_list)
    th_all = bank.theta.cpu().numpy()
    starts = []                                       # (episode, t): window frames [t-W, t); the held torque
    tries = 0                                         # starts at frame t-1 (the last action slot)
    while len(starts) < n_starts and tries < 100 * n_starts:
        tries += 1
        e = int(rng.integers(len(bank.episodes)))
        ep = bank.episodes[e]
        n = ep["f1"] - ep["f0"]
        if n < W + 1:
            continue
        t = int(rng.integers(W, n))
        if np.any(np.abs(th_all[ep["f0"] + t - W:ep["f0"] + t]) > 0.3):
            continue
        starts.append((e, t))
    res = {h: {"real": [], "tokens": [], "state": []} for h in steps_list}
    for b0 in range(0, len(starts), batch):
        chunk = starts[b0:b0 + batch]
        f_last = torch.tensor([bank.episodes[e]["f0"] + t - 1 for e, t in chunk], device=DEVICE)
        hist = torch.stack([bank.frames(f_last - W + 1 + i) for i in range(W)], 1)
        prev = torch.tensor(np.stack([bank.episodes[e]["actions"][t - W:t - 1] for e, t in chunk]), device=DEVICE)
        st = (torch.stack([bank.states(f_last - W + 1 + i, model.state_dim) for i in range(W)], 1)
              if model.state_dim else None)
        th0, om0 = bank.theta[f_last].cpu().numpy(), bank.omega[f_last].cpu().numpy()
        out = {}
        for sign in (1.0, -1.0):
            a = torch.full((len(chunk), 1), sign * A_MAX, device=DEVICE)
            toks, sts = rollout(model, hist, torch.cat([prev, a], 1), a.expand(-1, H), st)
            th, om, real = th0.copy(), om0.copy(), []
            for _ in range(H):
                th, om = step_batch(th, om, sign * A_MAX, env)
                real.append(th)
            out[sign] = (toks, sts, np.stack(real, 1))
        for h in steps_list:
            res[h]["real"].append(out[1.0][2][:, h - 1] - out[-1.0][2][:, h - 1])
            res[h]["tokens"].append((bank.read_theta(out[1.0][0][:, h - 1])
                                     - bank.read_theta(out[-1.0][0][:, h - 1])).cpu().numpy())
            if model.state_dim:
                res[h]["state"].append((out[1.0][1][:, h - 1, 0] - out[-1.0][1][:, h - 1, 0]).cpu().numpy())
    rows = {}
    for h in steps_list:
        real = np.concatenate(res[h]["real"])
        row = {"real": float(real.mean())}
        for src in ("tokens", "state"):
            if res[h][src]:
                x = np.concatenate(res[h][src])
                row[src] = {"mean": float(x.mean()), "ratio": float(x.mean() / real.mean()),
                            "same_sign": float(np.mean(np.sign(x) == np.sign(real)))}
        rows[f"{h * env.delta_time:.2f}s ({h} steps)"] = row
    return rows, len(starts)


def torque_verdict(x):
    if x["ratio"] < 0:
        return "WRONG SIGN"
    return "OK" if 0.7 <= x["ratio"] <= 1.3 and x["same_sign"] >= 0.9 else "WEAK" if x["ratio"] < 0.7 else "TOO STRONG"


def plot(results, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.5), squeeze=False)
    for ax, r in zip(axes[0], results):
        ax.plot(r["t"], r["real"], "k-", label="real (true state)")
        ax.plot(r["t"], r["real_read"], "k:", label="real (NN readout)")
        ax.plot(r["t"], r["pred"], "r-", label="DINO-WM (tokens)")
        if "pred_state" in r:
            ax.plot(r["t"], r["pred_state"], "b--", label="DINO-WM (state head)")
        for s in (1, -1):
            ax.axhline(s * FAIL_ANGLE, color="gray", lw=0.8, ls="--")
        ax.set_ylim(-MAX_RENDER_ANGLE - 0.05, MAX_RENDER_ANGLE + 0.05)
        ax.set_title(f"θ0 = {r['theta0']:+.2f}, u = 0  →  {verdict(r)[0]}")
        ax.set_xlabel("t (s)")
    axes[0][0].set_ylabel("θ (rad)")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
        print(f"plot saved to {path}")
    else:
        plt.show()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    cfg = dataset_config(args.data_dir) or {"dt": DT, "substeps": PHYSICS_SUBSTEPS, "action_delay": 0}
    env = Environment(dt=cfg["dt"], substeps=cfg["substeps"], action_delay=0)

    model = load_wm(args.model, DEVICE)

    from dino_encoder import DinoEncoder
    encoder = DinoEncoder(device=DEVICE)
    print(f"model: {args.model} (action encoder {model.action_encoder_type}, proprio dims {model.state_dim})   timing: dt {cfg['dt']:.4f} s, {cfg['substeps']} substeps   device {DEVICE}")
    print("loading token bank ...", flush=True)
    bank = Bank(args.tokens_dir, available_policies(args.data_dir))
    print(f"  {len(bank.tok)} frames, {len(bank.episodes)} episodes")

    print("\n1. Zero-torque fall (u = 0 from rest). Real pole should fall; model should follow.")
    res = zero_torque_test(env, encoder, model, bank, args.thetas, args.fall_sec)
    print(f"   {'θ0':>6} | {'real |θ|>0.4 at':>16} | {'model |θ|>0.4 at':>17} | {'model/real motion':>17} | verdict")
    summary = []
    fmt = lambda x: f"{x:.2f} s" if x is not None else "never"
    for r in res:
        label, ratio = verdict(r)
        tr, tp = first_crossing(r["t"], r["real"], FAIL_ANGLE), first_crossing(r["t"], r["pred"], FAIL_ANGLE)
        ts = first_crossing(r["t"], r["pred_state"], FAIL_ANGLE) if "pred_state" in r else None
        print(f"   {r['theta0']:+6.2f} | {fmt(tr):>16} | {fmt(tp):>17} | "
              f"{ratio if ratio is not None else float('nan'):17.2f} | {label}"
              + (f"   (state head: |θ|>0.4 at {fmt(ts)})" if "pred_state" in r else ""))
        summary.append({"theta0": r["theta0"], "real_fail_t": tr, "model_fail_t": tp, "motion_ratio": ratio,
                        "verdict": label, "state_fail_t": ts})
    read_err = float(np.mean([abs(a - b) for r in res for a, b in zip(r["real"], r["real_read"])
                              if abs(a) < MAX_RENDER_ANGLE]))
    print(f"   (NN reader error on real sim frames: {read_err:.3f} rad)")

    print("\n2. Open-loop error on recorded data, recorded actions (in-sample: WM saw these episodes).")
    rows, floor, n = open_loop_test(model, bank, args.horizons_sec, cfg["dt"], args.n_starts, args.batch, rng)
    print(f"   {'horizon':>16} | {'θ err':>7} | {'no-change θ err':>15} | {'token MSE':>9} | {'no-change MSE':>13}"
          + (f" | {'state-head θ err':>16}" if model.state_dim else ""))
    for k, v in rows.items():
        print(f"   {k:>16} | {v['theta_err']:7.3f} | {v['no_change_theta_err']:15.3f} | "
              f"{v['token_mse']:9.4f} | {v['no_change_token_mse']:13.4f}"
              + (f" | {v['state_theta_err']:16.3f}" if v["state_theta_err"] is not None else ""))
    print(f"   NN reader floor on real dataset frames (own episode excluded): {floor:.3f} rad   [{n} starts]")

    print(f"\n3. Torque response: θ(+{A_MAX:.0f}) − θ(−{A_MAX:.0f}) after holding the torque (ratio = model / real)")
    trows, tn = torque_test(model, bank, env, args.torque_steps, args.n_starts, args.batch, rng)
    for k, v in trows.items():
        line = f"   {k:>16} | real {v['real']:+.3f} rad"
        for src in ("tokens", "state"):
            if src in v:
                x = v[src]
                line += (f" | {src}: {x['mean']:+.3f} (ratio {x['ratio']:.2f}, same sign {x['same_sign']:.0%}) "
                         f"{torque_verdict(x)}")
        print(line)
    print(f"   [{tn} dataset starts with |θ| <= 0.3; value_wm_h8's model: ratio 0.38, same sign 79% at 8 steps]")

    if args.run_name:
        path = f"data/runs/dyn_{args.run_name}.json"
        with open(path, "w") as f:
            json.dump({"config": vars(args), "timing": cfg, "model": {"action_encoder": model.action_encoder_type,
                       "state_dim": model.state_dim}, "zero_torque": summary, "reader_error": read_err,
                       "open_loop": rows, "reader_floor": floor, "torque": trows}, f, indent=1)
        print(f"\nwrote {path}")
    plot(res, args.save)


if __name__ == "__main__":
    main()
