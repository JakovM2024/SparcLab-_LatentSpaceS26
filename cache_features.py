"""Cache frozen DINO patch tokens for every frame in the trajectory datasets.

The DINO encoder is expensive (~20 ms/frame on GPU) but completely frozen, so we encode
each frame once and save the tokens to disk. All downstream training loads these cached
tensors instead of raw images.

Output: data/dino_tokens/<policy>_policy.npz
  - tokens: (N_frames, 256, 384) float16   (~4 GB total for 20K frames)

Usage:
    python3 cache_features.py
"""
import argparse
import os
import numpy as np
import torch
from dino_encoder import DinoEncoder, DINO_EMBED_DIM
from data_collectionINVP import available_policies

ENCODE_BATCH = 64


def parse_args():
    p = argparse.ArgumentParser(description="Cache DINO patch tokens for trajectory datasets.")
    p.add_argument("--data-dir", default="data/trajectories", help="source dataset directory")
    p.add_argument("--out-dir", default="data/dino_tokens", help="output directory")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--obs-key", default="obs",
                   help="image array to encode; real rig data: obs_full (256 px) when merged with --keep-full")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    encoder = DinoEncoder(device=args.device)
    policies = available_policies(args.data_dir)

    print(f"Caching DINO patch tokens (256x{DINO_EMBED_DIM} float16) "
          f"for {len(policies)} policies → {args.out_dir}/")

    for name in policies:
        src = os.path.join(args.data_dir, f"{name}_policy.npz")
        data = np.load(src)
        obs_key = args.obs_key if args.obs_key in data.files else "obs"
        obs = data[obs_key]
        n_frames = len(obs)

        tokens = torch.empty(n_frames, 256, DINO_EMBED_DIM, dtype=torch.float16)
        for i in range(0, n_frames, ENCODE_BATCH):
            batch = torch.from_numpy(obs[i:i + ENCODE_BATCH])
            tokens[i:i + len(batch)] = encoder.encode_tokens(batch).cpu().half()

        out = {"tokens": tokens.numpy()}
        out.update({
            "actions": data["actions"],
            "theta": data["theta"],
            "omega": data["omega"],
            "safe": data["safe"],
            "episode_starts": data["episode_starts"],
            "action_starts": data["action_starts"],
        })
        for key in ("dt", "substeps", "action_delay"):
            if key in data:
                out[key] = data[key]

        dst = os.path.join(args.out_dir, f"{name}_policy.npz")
        np.savez(dst, **out)
        sz_mb = os.path.getsize(dst) / 1e6
        print(f"  {name:20s}  {n_frames:6d} frames ({obs_key}, {obs.shape[1]} px)  → {dst}  ({sz_mb:.0f} MB)")

    print("Done.")


if __name__ == "__main__":
    main()
