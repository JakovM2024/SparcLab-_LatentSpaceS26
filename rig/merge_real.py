"""Turn raw rig episodes (collect_real.py) into the sim dataset format, one <policy>_policy.npz per
policy, so data_utils.load_split and the training scripts read them like sim data.

Labels: theta/omega are /pendulum/angle (IMU, zeroed upright) interpolated to each frame's capture
time. safe = |theta| <= --fail-angle. Actions are duty u in [-1, 1] (saved as a_max = 1): the sim's
A_MAX is 10, so set A_MAX from the dataset's a_max before training on real data.

    python3 rig/merge_real.py data/real/raw/* --out-dir data/real/trajectories --action-delay 0
"""
import argparse
import glob
import os
from collections import defaultdict

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("raw_dirs", nargs="+")
p.add_argument("--out-dir", default="data/real/trajectories")
p.add_argument("--fail-angle", type=float, default=0.4, help="rad; must exceed what the motor can hold")
p.add_argument("--obs-size", type=int, default=84, help="'obs' size for the CNN pipeline (sim: 84)")
p.add_argument("--keep-full", action="store_true", help="also store the full-size frames as obs_full")
p.add_argument("--action-delay", type=int, default=0, help="measured latency in frames")
p.add_argument("--include-dry-run", action="store_true")
a = p.parse_args()

by_policy = defaultdict(list)
for d in a.raw_dirs:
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
        log = z["angle_log"]
        if len(log) < 2 or t[0] < log[0, 0] - 0.05 or t[-1] > log[-1, 0] + 0.05:
            print(f"  skip {f}: angle log does not cover the frames")
            continue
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
    actions = np.concatenate(acts).astype(np.float32)
    dt_all = np.concatenate(dts)
    safe = np.abs(theta) <= a.fail_angle
    extra = {"obs_full": np.array(full, np.uint8)} if a.keep_full else {}
    path = os.path.join(a.out_dir, f"{name}_policy.npz")
    np.savez_compressed(
        path, obs=np.array(obs, np.uint8), actions=actions, actions_applied=actions.copy(),
        theta=theta, omega=np.concatenate(omega).astype(np.float32), safe=safe,
        episode_starts=np.array(episode_starts), action_starts=np.array(action_starts),
        dt=float(dt_all.mean()), substeps=10,          # substeps: only used if the sim env is rebuilt from this
        action_delay=a.action_delay, a_max=1.0, source="real", **extra)
    print(f"{name:>15}: {len(episode_starts) - 1} episodes, {len(theta)} frames, {(~safe).mean():.1%} failed, "
          f"dt {dt_all.mean() * 1e3:.2f} ms (max {dt_all.max() * 1e3:.1f}) -> {path}")
