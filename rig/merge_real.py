"""Turn raw rig episodes (collect_real.py) into the sim dataset format, one <policy>_policy.npz per
policy, so data_utils.load_split and the training scripts read them like sim data.

Labels: for episodes recorded with the encoder (teleop_collect.py), theta comes from the encoder log
(zeroed upright, counts_per_rev from the file) interpolated to each frame's capture time, and omega
is its smoothed derivative. Older episodes fall back to the IMU angle (/pendulum/angle), which is
unreliable on this rig. safe = |theta| <= --fail-angle.
Actions: the rig's duty u in [-1, 1] is saved as actions = u * --action-scale (default 10 = the sim's
A_MAX), so every training script works unchanged; actions_duty keeps the raw u. At deployment send
u = action / action_scale.

    python3 rig/merge_real.py data/real/raw/* --out-dir data/real/trajectories --action-delay 0
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image


def encoder_theta_omega(z, t_frames, rate=200.0, win_s=0.06, enc_sign=None):
    """theta, omega at the frame times from the encoder log (t, counts, counts_per_s).
    enc_sign overrides the sign stored in the episode (the sign is a rig constant)."""
    log = z["enc_log"]
    sign = float(z["enc_sign"]) if enc_sign is None else float(enc_sign)
    k = sign * 2 * np.pi / float(z["counts_per_rev"])
    tg = np.arange(log[0, 0], log[-1, 0], 1.0 / rate)                  # uniform grid
    if "zero_mode" in z.files and str(z["zero_mode"]) == "hanging":     # zeroed hanging: theta = pi there
        th = (np.interp(tg, log[:, 0], log[:, 1]) - float(z["enc_hang"])) * k + np.pi
    else:                                                               # older: zeroed upright
        th = (np.interp(tg, log[:, 0], log[:, 1]) - float(z["enc_zero"])) * k
    n = max(5, int(round(win_s * rate)) | 1)                            # odd window, ~60 ms
    # local linear fit = smoothed derivative (Savitzky-Golay, order 1)
    w = np.arange(n) - n // 2
    om = np.convolve(th, w[::-1] / (w ** 2).sum() * rate, mode="same")
    om[: n // 2] = om[n // 2]; om[-(n // 2):] = om[-(n // 2) - 1]
    theta = np.interp(t_frames, tg, th)
    theta = (theta + np.pi) % (2 * np.pi) - np.pi
    return theta, np.interp(t_frames, tg, om)

p = argparse.ArgumentParser()
p.add_argument("raw_dirs", nargs="+")
p.add_argument("--out-dir", default="data/real/trajectories")
p.add_argument("--fail-angle", type=float, default=0.4, help="rad; must exceed what the motor can hold")
p.add_argument("--obs-size", type=int, default=84, help="'obs' size for the CNN pipeline (sim: 84)")
p.add_argument("--keep-full", action="store_true", help="also store the full-size frames as obs_full")
p.add_argument("--action-delay", type=int, default=0, help="measured latency in frames")
p.add_argument("--include-dry-run", action="store_true")
p.add_argument("--action-scale", type=float, default=10.0, help="actions = duty * this (sim A_MAX = 10)")
p.add_argument("--enc-sign", type=float, default=-1.0,
               help="encoder direction for ALL encoder episodes (rig constant: -1 = positive u -> theta up). "
                    "Overrides the value saved in each episode, so sessions recorded with the old +1 line up.")
p.add_argument("--require-check", action="store_true",
               help="only use sessions with a PASSED end-of-session check (skip ones without check.json)")
p.add_argument("--ignore-check", action="store_true",
               help="also use sessions whose end-of-session encoder check failed")
a = p.parse_args()

by_policy = defaultdict(list)
for d in a.raw_dirs:
    check = os.path.join(d, "check.json")
    if glob.glob(os.path.join(d, "ep*_teleop.npz")):
        if os.path.exists(check):
            c = json.load(open(check))
            if not c["ok"] and not a.ignore_check:
                print(f"skip session {d}: end check failed ({c['error_counts']:+.0f} counts)")
                continue
        elif a.require_check:
            print(f"skip session {d}: no end-of-session check (check.json)")
            continue
        else:
            print(f"warning: {d} has no end-of-session check (check.json); using it anyway")
    for f in sorted(glob.glob(os.path.join(d, "ep*.npz"))):
        z = np.load(f)
        if bool(z["dry_run"]) and not a.include_dry_run:
            continue
        by_policy[str(z["policy"])].append(f)

os.makedirs(a.out_dir, exist_ok=True)
for name, files in by_policy.items():
    obs, full, acts, theta, omega, episode_starts, action_starts, dts = [], [], [], [], [], [0], [0], []
    for f in files:
        z = np.load(f)
        t = z["frame_t"]
        use_enc = "theta_source" in z.files and str(z["theta_source"]) == "encoder"
        log = z["enc_log"] if use_enc else z["angle_log"]
        if len(log) < 10 or t[0] < log[0, 0] - 0.05 or t[-1] > log[-1, 0] + 0.05:
            print(f"  skip {f}: {'encoder' if use_enc else 'angle'} log does not cover the frames")
            continue
        if use_enc:
            th, om = encoder_theta_omega(z, t, enc_sign=a.enc_sign)
        else:
            th = np.interp(t, log[:, 0], log[:, 1])
            om = np.interp(t, log[:, 0], log[:, 2])
        frames = z["obs"]
        obs.extend(np.asarray(Image.fromarray(im).resize((a.obs_size, a.obs_size), Image.BILINEAR)) for im in frames)
        if a.keep_full:
            full.extend(frames)
        acts.append(z["actions"])
        theta.append(th); omega.append(om)
        dts.append(np.diff(t))
        episode_starts.append(episode_starts[-1] + len(frames))
        action_starts.append(action_starts[-1] + len(z["actions"]))

    if len(episode_starts) == 1:
        continue
    theta = np.concatenate(theta).astype(np.float32)
    actions_duty = np.concatenate(acts).astype(np.float32)
    actions = actions_duty * a.action_scale
    dt_all = np.concatenate(dts)
    safe = np.abs(theta) <= a.fail_angle
    extra = {"obs_full": np.array(full, np.uint8)} if a.keep_full else {}
    path = os.path.join(a.out_dir, f"{name}_policy.npz")
    np.savez_compressed(
        path, obs=np.array(obs, np.uint8), actions=actions, actions_applied=actions.copy(), actions_duty=actions_duty,
        theta=theta, omega=np.concatenate(omega).astype(np.float32), safe=safe,
        episode_starts=np.array(episode_starts), action_starts=np.array(action_starts),
        dt=float(dt_all.mean()), substeps=10,          # substeps: only used if the sim env is rebuilt from this
        action_delay=a.action_delay, a_max=a.action_scale, action_scale=a.action_scale, source="real", **extra)
    print(f"{name:>15}: {len(episode_starts) - 1} episodes, {len(theta)} frames, {(~safe).mean():.1%} failed, "
          f"dt {dt_all.mean() * 1e3:.2f} ms (max {dt_all.max() * 1e3:.1f}) -> {path}")
