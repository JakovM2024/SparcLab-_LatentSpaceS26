"""Does the learned world model get the pendulum's physics right? Two numerical checks.

The pole angle is read straight off the images: the weighted centroid of the red (pole) pixels, seen
from the pivot, gives theta. The same reader is applied to the real frames, so its own error shows up
in the "real" column instead of being blamed on the model. No probe is fitted, so nothing is learned
here that could hide a bad model.

1. Zero-torque fall (the self-righting bug). Start tilted at rest, apply u = 0 in both the real sim
   and the world model, and compare theta over time. The real pole falls (theta = 0.1 reaches 0.4
   in ~0.8 s). A self-righting model drifts back toward 0.
2. Open-loop error on recorded data. From random points in the dataset, roll the model forward with
   the recorded actions and measure |theta_pred - theta_true| at several horizons. "decoder floor" is
   the error of just encoding and decoding the true frame: the best any dynamics model can do here.

Usage (from the repo root):
    python3 check_dynamics.py                                   # current models + data/trajectories
    python3 check_dynamics.py --models-dir data/models_base50hz --data-dir data/trajectories_base50hz \
        --run-name base50hz --save data/runs/dyn_base50hz.png
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from enviornment import Environment, dataset_config, FAIL_ANGLE, MAX_RENDER_ANGLE, IMG_SIZE, DT, PHYSICS_SUBSTEPS
from latent_encoder import Encoder, Decoder, Dynamics
from data_collectionINVP import available_policies

LATENT_SIZE = 16
PIVOT = (IMG_SIZE // 2, IMG_SIZE - 10)   # (x, y), same as Environment.render


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models-dir", default="data/models", help="reads encoder.pt, decoder.pt, dynamics.pt")
    p.add_argument("--data-dir", default="data/trajectories", help="dataset for test 2; its dt is used throughout")
    p.add_argument("--thetas", type=float, nargs="+", default=[0.05, 0.1, 0.15, -0.1],
                   help="start angles for the zero-torque test (rad, at rest)")
    p.add_argument("--fall-sec", type=float, default=1.2, help="length of the zero-torque test (s)")
    p.add_argument("--horizons-sec", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0],
                   help="open-loop horizons for test 2 (s)")
    p.add_argument("--n-starts", type=int, default=200, help="random start points for test 2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default=None, help="save the zero-torque plot here (otherwise it is shown)")
    p.add_argument("--run-name", default=None, help="writes data/runs/dyn_<name>.json")
    return p.parse_args()


def load(module, path):
    module.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return module.eval()


def theta_from_image(img):
    """Pole angle from an (84, 84, 3) image in [0, 1]. NaN if no pole pixels are visible."""
    r, g = img[..., 0], img[..., 1]
    w = np.clip((r - g) - 0.2, 0, None)          # pole is (255, 80, 80); pivot (gray) and background drop out
    if w.sum() < 1.0:
        return float("nan")
    ys, xs = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    xc, yc = (w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()
    return math.atan2(xc - PIVOT[0], PIVOT[1] - yc)


@torch.no_grad()
def rollout(dynamics, decoder, z_window, actions):
    """Open-loop: z_window (W, L) of real latents, actions (T,) -> decoded predicted thetas (T,)."""
    thetas = []
    for a in actions:
        z = dynamics(z_window.unsqueeze(0), torch.tensor([[float(a)]])).squeeze(0)
        z_window = torch.cat([z_window[1:], z.unsqueeze(0)])
        thetas.append(theta_from_image(decoder(z.unsqueeze(0))[0].numpy()))
    return np.array(thetas)


@torch.no_grad()
def zero_torque_test(env, encoder, decoder, dynamics, thetas, seconds):
    dt, W = env.delta_time, dynamics.window
    T = max(1, round(seconds / dt))
    results = []
    for th0 in thetas:
        env.reset(options={"theta0": th0, "omega0": 0.0})
        window = encoder(torch.from_numpy(np.stack([env.render()] * W)))   # at rest: W identical frames
        real, real_read = [], []
        for _ in range(T):
            obs, *_ = env.step([0.0])
            real.append(float(env.state[0]))
            real_read.append(theta_from_image(obs / 255.0))
        pred = rollout(dynamics, decoder, window, np.zeros(T))
        results.append({"theta0": th0, "t": (np.arange(1, T + 1) * dt).tolist(),
                        "real": real, "real_read": real_read, "pred": pred.tolist()})
    return results


def first_crossing(t, th, level):
    for ti, x in zip(t, th):
        if abs(x) > level:
            return ti
    return None


def verdict(r):
    """FALLS / TOO SLOW / SELF-RIGHTS, from the direction and size of the imagined motion."""
    th0 = r["theta0"]
    t, real, pred = np.array(r["t"]), np.array(r["real"]), np.array(r["pred"])
    visible = np.abs(real) < MAX_RENDER_ANGLE        # past this the pole leaves the frame
    k = int(visible.sum()) - 1                       # last step where the real pole is still in view
    if k < 1:
        return "n/a", None
    real_move = real[k] - th0
    pred_move = pred[k] - th0 if np.isfinite(pred[k]) else float("nan")
    ratio = pred_move / real_move
    if not np.isfinite(ratio) or ratio < 0.1:
        label = "SELF-RIGHTS" if (np.isfinite(ratio) and ratio < 0) else "STAYS PUT"
    elif ratio < 0.5:
        label = "TOO SLOW"
    else:
        label = "FALLS"
    return label, float(ratio)


@torch.no_grad()
def open_loop_test(data_dir, encoder, decoder, dynamics, horizons_sec, dt, n_starts, rng):
    W = dynamics.window
    steps = sorted({max(1, round(h / dt)) for h in horizons_sec})
    H = steps[-1]
    eps = []
    for name in available_policies(data_dir):
        with np.load(os.path.join(data_dir, f"{name}_policy.npz")) as d:   # each d[key] decompresses: read once
            obs, act, th, fs, as_ = d["obs"], d["actions"], d["theta"], d["episode_starts"], d["action_starts"]
        for i in range(len(fs) - 1):
            eps.append((obs[fs[i]:fs[i + 1]], act[as_[i]:as_[i + 1], 0], th[fs[i]:fs[i + 1]]))
    errs = {s: [] for s in steps}
    floor = []
    tries = 0
    while len(floor) < n_starts and tries < 50 * n_starts:
        tries += 1
        obs, act, th = eps[rng.integers(len(eps))]
        if len(obs) < W + H:
            continue
        t = int(rng.integers(W, len(obs) - H + 1))       # window = frames [t-W, t); predict t .. t+H-1
        if np.any(np.abs(th[t - 1:t + H]) > MAX_RENDER_ANGLE):
            continue                                    # theta can't be read off-frame
        window = encoder(torch.from_numpy(obs[t - W:t]))
        pred = rollout(dynamics, decoder, window, act[t - 1:t - 1 + H])
        for s in steps:
            errs[s].append(abs(pred[s - 1] - th[t + s - 1]))
        recon = decoder(encoder(torch.from_numpy(obs[t:t + 1])))[0].numpy()
        floor.append(abs(theta_from_image(recon) - th[t]))
    return {f"{s * dt:.2f}s ({s} steps)": float(np.nanmean(e)) for s, e in errs.items()}, float(np.nanmean(floor)), len(floor)


def plot(results, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.5), squeeze=False)
    for ax, r in zip(axes[0], results):
        ax.plot(r["t"], r["real"], "k-", label="real (true state)")
        ax.plot(r["t"], r["real_read"], "k:", label="real (read from image)")
        ax.plot(r["t"], r["pred"], "r-", label="world model")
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
    cfg = dataset_config(args.data_dir) or {"dt": DT, "substeps": PHYSICS_SUBSTEPS, "action_delay": 0}
    env = Environment(dt=cfg["dt"], substeps=cfg["substeps"], action_delay=0)
    encoder = load(Encoder(LATENT_SIZE), os.path.join(args.models_dir, "encoder.pt"))
    decoder = load(Decoder(LATENT_SIZE), os.path.join(args.models_dir, "decoder.pt"))
    dynamics = load(Dynamics(LATENT_SIZE), os.path.join(args.models_dir, "dynamics.pt"))
    print(f"models: {args.models_dir}   timing: dt {cfg['dt']:.4f} s, {cfg['substeps']} substeps   "
          f"window {dynamics.window}")

    print("\n1. Zero-torque fall (u = 0 from rest). Real pole should fall; model should follow.")
    res = zero_torque_test(env, encoder, decoder, dynamics, args.thetas, args.fall_sec)
    print(f"   {'θ0':>6} | {'real |θ|>0.4 at':>16} | {'model |θ|>0.4 at':>17} | {'model/real motion':>17} | verdict")
    summary = []
    for r in res:
        label, ratio = verdict(r)
        tr, tp = first_crossing(r["t"], r["real"], FAIL_ANGLE), first_crossing(r["t"], r["pred"], FAIL_ANGLE)
        fmt = lambda x: f"{x:.2f} s" if x is not None else "never"
        print(f"   {r['theta0']:+6.2f} | {fmt(tr):>16} | {fmt(tp):>17} | "
              f"{ratio if ratio is not None else float('nan'):17.2f} | {label}")
        summary.append({"theta0": r["theta0"], "real_fail_t": tr, "model_fail_t": tp, "motion_ratio": ratio,
                        "verdict": label})
    read_err = np.nanmean([abs(a - b) for r in res for a, b in zip(r["real"], r["real_read"])
                           if abs(a) < MAX_RENDER_ANGLE])
    print(f"   (image reader error on real frames: {read_err:.3f} rad)")

    print("\n2. Open-loop θ error on recorded data, recorded actions.")
    errs, floor, n = open_loop_test(args.data_dir, encoder, decoder, dynamics, args.horizons_sec, cfg["dt"],
                                    args.n_starts, rng)
    for k, v in errs.items():
        print(f"   after {k:>16}: {v:.3f} rad")
    print(f"   decoder floor (encode → decode, no dynamics): {floor:.3f} rad   [{n} starts]")

    if args.run_name:
        path = f"data/runs/dyn_{args.run_name}.json"
        with open(path, "w") as f:
            json.dump({"config": vars(args), "timing": cfg, "window": dynamics.window, "zero_torque": summary,
                       "reader_error": float(read_err), "open_loop_error": errs, "decoder_floor": floor},
                      f, indent=1)
        print(f"\nwrote {path}")
    plot(res, args.save)


if __name__ == "__main__":
    main()
