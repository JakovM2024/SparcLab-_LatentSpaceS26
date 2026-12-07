"""Train the VideoTransformer world model on cached DINO patch tokens.

Loss: 1-step teacher-forced prediction + ar_weight x the mean over steps 2..K of an autoregressive rollout
(each step feeds the model its own predicted tokens and state, with the recorded actions; gradients flow
through the whole rollout, as in the paper's code). The paper uses K = 2. A torque only changes theta by
~0.001 rad in one frame at 30 Hz, so with K = 2 the loss barely depends on the action; K = 8 (~0.27 s) lets
the action's effect (~0.07 rad) show up in the loss.

With --proprio, the model also gets the pendulum's measured state ((theta) or (theta, omega), what an IMU
gives) at every frame and predicts the next one (state loss, normalised units, weight --state-weight).
--proprio-noise adds Gaussian noise to the input states only (targets stay clean), to mimic a real IMU.

Usage:
    python3 train_dynamics.py --run-name wm2 --out data/models/dynamics_wm2.pt
    python3 train_dynamics.py --proprio none --action-encoder linear --ar-steps 2   # the original model
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from data_collectionINVP import available_policies
from dino_wm import PendulumVideoTransformer, HISTORY_FRAMES, STATE_SCALE, proprio

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROPRIO_DIMS = {"none": 0, "theta": 1, "theta_omega": 2}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens-dir", default="data/dino_tokens", help="cached DINO tokens")
    p.add_argument("--wm-layers", type=int, default=4, help="VideoTransformer depth")
    p.add_argument("--wm-heads", type=int, default=6, help="VideoTransformer attention heads")
    p.add_argument("--wm-ffn", type=int, default=1536, help="VideoTransformer FFN dim")
    p.add_argument("--wm-action-dim", type=int, default=16, help="action embedding dim")
    p.add_argument("--action-encoder", choices=["linear", "mlp"], default="mlp",
                   help="linear = original Linear(1,16)+LayerNorm on raw torque (loses magnitude); "
                        "mlp = torque rescaled to [0, 1], Linear-ReLU-Linear-LayerNorm")
    p.add_argument("--proprio", choices=list(PROPRIO_DIMS), default="theta_omega",
                   help="measured state fed to the model at every frame (IMU: angle and gyro rate)")
    p.add_argument("--state-embed-dim", type=int, default=16)
    p.add_argument("--state-weight", type=float, default=1.0, help="weight of the next-state loss")
    p.add_argument("--proprio-noise", type=float, nargs=2, default=[0.0, 0.0], metavar=("THETA", "OMEGA"),
                   help="std of Gaussian noise on input theta (rad) and omega (rad/s)")
    p.add_argument("--wm-iters", type=int, default=50000, help="training iterations")
    p.add_argument("--wm-lr", type=float, default=5e-5, help="learning rate of the transformer and heads")
    p.add_argument("--wm-embed-lr", type=float, default=5e-4,
                   help="learning rate of the action/state encoders and position embeddings (paper: 10x)")
    p.add_argument("--wm-batch", type=int, default=32, help="batch size")
    p.add_argument("--ar-steps", type=int, default=8, help="rollout length K of the training loss (paper: 2)")
    p.add_argument("--ar-weight", type=float, default=0.5, help="weight of the mean loss over steps 2..K")
    p.add_argument("--out", default="data/models/dynamics_wm.pt", help="output path")
    p.add_argument("--run-name", default=None, help="save config+metrics to data/runs/dyn_<name>.json")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class TokenWindowDataset(Dataset):
    """Samples (window of W frames, K future frames) from per-episode token arrays.

    Sample for target frame t: tokens/actions/states of frames t-W..t-1 (actions[k] is applied at frame k,
    so the window's last action moves frame t-1 to t), then targets for frames t..t+K-1 and the actions
    applied at frames t..t+K-2. Steps past the episode end are padded and masked out.
    """

    def __init__(self, tokens_dir, window, ar_steps, state_dim):
        self.window, self.K, self.state_dim = window, ar_steps, state_dim
        self.episodes, self.index = [], []
        policies = available_policies(os.path.join(tokens_dir, "..", "trajectories"))
        for name in policies:
            d = np.load(os.path.join(tokens_dir, f"{name}_policy.npz"))
            tokens = d["tokens"]                                         # (N, 256, 384) float16
            actions = d["actions"].astype(np.float32).reshape(len(d["actions"]), -1)[:, 0]
            states = proprio(d["theta"], d["omega"], max(state_dim, 1))  # (N, S)
            ep_starts, ac_starts = d["episode_starts"], d["action_starts"]
            for i in range(len(ep_starts) - 1):
                f0, f1 = int(ep_starts[i]), int(ep_starts[i + 1])
                a0, a1 = int(ac_starts[i]), int(ac_starts[i + 1])
                ep_idx = len(self.episodes)
                self.episodes.append((tokens[f0:f1], actions[a0:a1], states[f0:f1]))
                for t in range(window, f1 - f0):
                    self.index.append((ep_idx, t))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ep_idx, t = self.index[idx]
        tokens, actions, states = self.episodes[ep_idx]
        w, K = self.window, self.K
        n = min(K, len(tokens) - t)                                      # valid future steps (>= 1)
        tgt = np.zeros((K,) + tokens.shape[1:], dtype=tokens.dtype)
        tgt[:n] = tokens[t:t + n]
        tgt_s = np.zeros((K, states.shape[1]), dtype=np.float32)
        tgt_s[:n] = states[t:t + n]
        fut_a = np.zeros(K - 1, dtype=np.float32)
        m = min(K - 1, len(actions) - t)
        fut_a[:max(m, 0)] = actions[t:t + max(m, 0)]
        mask = np.zeros(K, dtype=np.float32)
        mask[:n] = 1
        return (torch.from_numpy(np.ascontiguousarray(tokens[t - w:t])),
                torch.from_numpy(actions[t - w:t].copy()),
                torch.from_numpy(states[t - w:t].copy()),
                torch.from_numpy(tgt), torch.from_numpy(tgt_s), torch.from_numpy(fut_a), torch.from_numpy(mask))


def masked_mse(pred, target, mask):
    """Per-sample MSE averaged over the samples where mask = 1."""
    err = ((pred.float() - target.float()) ** 2).flatten(1).mean(1)
    return (err * mask).sum() / mask.sum().clamp_min(1)


def train(args):
    torch.manual_seed(args.seed)
    device = DEVICE
    state_dim = PROPRIO_DIMS[args.proprio]

    model = PendulumVideoTransformer(
        action_embed_dim=args.wm_action_dim, depth=args.wm_layers, heads=args.wm_heads,
        mlp_dim=args.wm_ffn, num_frames=HISTORY_FRAMES, action_encoder=args.action_encoder,
        state_dim=state_dim, state_embed_dim=args.state_embed_dim,
    ).to(device)
    model.grad_checkpoint = args.ar_steps > 2

    frozen = set(id(p) for p in model.failure_head.parameters())     # trained later by train_margin.py
    embed = [model.pos_embedding, model.temp_embedding, *model.action_encoder.parameters()]
    if state_dim:
        embed += list(model.state_encoder.parameters())
    embed_ids = set(id(p) for p in embed)
    rest = [p for p in model.parameters() if id(p) not in frozen and id(p) not in embed_ids]
    optimizer = optim.AdamW([{"params": rest, "lr": args.wm_lr},
                             {"params": embed, "lr": args.wm_embed_lr}], weight_decay=0.01)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    dataset = TokenWindowDataset(args.tokens_dir, HISTORY_FRAMES, args.ar_steps, state_dim)
    loader = DataLoader(dataset, batch_size=args.wm_batch, shuffle=True,
                        num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    loader_iter = iter(loader)
    noise = torch.tensor(args.proprio_noise[:max(state_dim, 1)], device=device)

    n_params = sum(p.numel() for p in rest + embed)
    print(f"PendulumVideoTransformer: {n_params/1e6:.1f}M trainable params "
          f"(failure_head frozen, {len(dataset)} samples)")
    print(f"  layers={args.wm_layers} heads={args.wm_heads} ffn={args.wm_ffn} action_dim={args.wm_action_dim} "
          f"action_encoder={args.action_encoder} proprio={args.proprio} total_dim={model.total_dim}")
    print(f"  iters={args.wm_iters} lr={args.wm_lr} embed_lr={args.wm_embed_lr} batch={args.wm_batch} "
          f"ar_steps={args.ar_steps} ar_weight={args.ar_weight} state_weight={args.state_weight} "
          f"proprio_noise={args.proprio_noise}", flush=True)

    model.train()
    sums = {"tf": 0.0, "ar": 0.0, "st": 0.0, "st_ar": 0.0}
    log_count, t0 = 0, time.time()
    scale = torch.tensor(STATE_SCALE[:max(state_dim, 1)], device=device)

    for step in range(1, args.wm_iters + 1):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)
        hist, acts, st_hist, tgt, tgt_s, fut_a, mask = [b.to(device, non_blocking=True) for b in batch]
        if state_dim:
            st_hist = st_hist + torch.randn_like(st_hist) * noise
        else:
            st_hist = None

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            tok_losses, st_losses = [], []
            for k in range(args.ar_steps):
                feats = model.forward_features(hist, acts, st_hist)
                pred = model.predict_next_tokens(feats)
                tok_losses.append(masked_mse(pred, tgt[:, k], mask[:, k]))
                if state_dim:
                    pred_s = model.predict_next_state(feats, st_hist)
                    st_losses.append(masked_mse(pred_s / scale, tgt_s[:, k] / scale, mask[:, k]))
                if k + 1 < args.ar_steps:
                    hist = torch.cat([hist[:, 1:], pred[:, None].to(hist.dtype)], 1)
                    acts = torch.cat([acts[:, 1:], fut_a[:, k:k + 1]], 1)
                    if state_dim:
                        st_hist = torch.cat([st_hist[:, 1:], pred_s[:, None].float()], 1)
            loss_tf = tok_losses[0]
            loss_ar = torch.stack(tok_losses[1:]).mean() if args.ar_steps > 1 else torch.zeros((), device=device)
            loss_st = st_losses[0] if state_dim else torch.zeros((), device=device)
            loss_st_ar = (torch.stack(st_losses[1:]).mean() if state_dim and args.ar_steps > 1
                          else torch.zeros((), device=device))
            loss = (loss_tf + args.ar_weight * loss_ar
                    + args.state_weight * (loss_st + args.ar_weight * loss_st_ar))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        for key, val in (("tf", loss_tf), ("ar", loss_ar), ("st", loss_st), ("st_ar", loss_st_ar)):
            sums[key] += val.item()
        log_count += 1
        if step % 1000 == 0 or step == 1:
            avg = {k: v / log_count for k, v in sums.items()}
            print(f"  step {step:6d}/{args.wm_iters}  tokens TF {avg['tf']:.5f} AR {avg['ar']:.5f}  "
                  f"state TF {avg['st']:.5f} AR {avg['st_ar']:.5f}   {time.time() - t0:.0f} s", flush=True)
            sums = {k: 0.0 for k in sums}
            log_count = 0

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"VideoTransformer saved to {args.out}")

    if args.run_name:
        run = {"config": {**vars(args), "total_dim": model.total_dim, "state_dim": state_dim},
               "final": {"tf_loss": avg["tf"], "ar_loss": avg["ar"], "state_tf_loss": avg["st"],
                         "state_ar_loss": avg["st_ar"], "train_sec": time.time() - t0}}
        run_path = f"data/runs/dyn_{args.run_name}.json"
        os.makedirs("data/runs", exist_ok=True)
        with open(run_path, "w") as f:
            json.dump(run, f, indent=2)
        print(f"Run config saved to {run_path}")


if __name__ == "__main__":
    train(parse_args())
