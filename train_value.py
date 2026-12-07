"""Stage 3: learn the safety value function and safety policy with actor-critic.

Critic target (Smooth LatentCBF, eq. 7):
    y = (1 - gamma) * l(z) + gamma * min{ l(z), Q_target(z', a') }
where l is the margin on the observation. y is then clamped to the margin's range
[-margin_bound, margin_bound]: the true fixed point always lies there, so the clamp only removes
bootstrapping drift. Single critic by default (as in the paper); --n-critics 2 gives TD3 twin
critics with the min in the target. Delayed actor updates, target networks and target-policy
smoothing are kept from TD3.

Replay data is mixed half and half (the paper's fix for distribution mismatch):
  * safety half:  rollouts imagined in the VideoTransformer world model, actions from pi_safe +
                  exploration noise, a' = pi_safe_target(z') at update time
  * nominal half: real transitions from the collected datasets, a and a' both from the policy that
                  collected them (or a' = pi_safe_target(z') with --nominal-next-action actor)
"""
import argparse
import copy
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from latent_encoder import Margin
from value_function import Actor, Critic, A_MAX, safety_value
from data_collectionINVP import available_policies
from enviornment import dataset_config, DT, steps_for
from dino_wm import load_wm, proprio, DINOWMRollouts, HISTORY_FRAMES, NUM_PATCHES, DINO_DIM, episode_states

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="Train the latent safety value function (Stage 3).")
    p.add_argument("--tokens-dir", default="data/dino_tokens", help="cached DINO tokens")
    p.add_argument("--wm-path", default="data/models/dynamics_wm.pt", help="trained VideoTransformer")
    p.add_argument("--latent-size", type=int, default=None, help="observation dimension; default: the world model's total_dim")
    p.add_argument("--margin", default="data/models/margin_wm.pt", help="margin weights")
    p.add_argument("--margin-bound", type=float, default=2.0, help="must match the margin's training")
    p.add_argument("--margin-hidden", type=int, default=128, help="margin MLP hidden size")
    p.add_argument("--net-arch", choices=["paper", "small"], default="paper",
                   help="actor/critic MLPs: paper = 3 hidden layers, LayerNorm + ReLU (LatentCBF); "
                        "small = 2 hidden layers, SiLU (runs before 2026-12-05)")
    p.add_argument("--actor-hidden", type=int, default=512)
    p.add_argument("--critic-hidden", type=int, default=512)
    p.add_argument("--steps", type=int, default=120_000, help="gradient steps (paper: 120k)")
    p.add_argument("--batch-size", type=int, default=512, help="paper: 512")
    p.add_argument("--no-amp", action="store_true",
                   help="run the frozen world model in fp32 instead of bf16 autocast (bf16 is ~2-3x faster)")
    p.add_argument("--nominal-fraction", type=float, default=0.5, help="share of each batch from real data")
    p.add_argument("--nominal-next-action", choices=["stored", "actor"], default="stored",
                   help="a' for nominal transitions: the policy's own next action (paper) or pi_safe")
    p.add_argument("--n-envs", type=int, default=64, help="parallel imagined rollouts")
    p.add_argument("--horizon-sec", type=float, default=1.0,
                   help="imagination horizon in seconds, converted to steps with the dataset's dt")
    p.add_argument("--horizon", type=int, default=None, help="imagined steps per rollout; overrides --horizon-sec")
    p.add_argument("--warmup-steps", type=int, default=20, help="env steps with uniform random actions")
    p.add_argument("--buffer-size", type=int, default=200_000)
    p.add_argument("--lookahead-sec", type=float, default=2.0,
                   help="discount lookahead tau in seconds: final gamma = 1 - dt / tau")
    p.add_argument("--gamma", type=float, default=None, help="final discount; overrides --lookahead-sec")
    p.add_argument("--gamma-start", type=float, default=0.9, help="annealed to --gamma over the first half")
    p.add_argument("--lr-actor", type=float, default=1e-4)
    p.add_argument("--lr-critic", type=float, default=3e-4)
    p.add_argument("--tau", type=float, default=0.005, help="target network soft-update rate")
    p.add_argument("--explore-std", type=float, default=0.2, help="exploration noise, fraction of A_MAX")
    p.add_argument("--target-noise", type=float, default=0.1, help="TD3 target smoothing, fraction of A_MAX")
    p.add_argument("--target-noise-clip", type=float, default=0.25, help="fraction of A_MAX")
    p.add_argument("--policy-delay", type=int, default=2)
    p.add_argument("--n-critics", type=int, choices=[1, 2], default=1,
                   help="1 = single critic (paper); 2 = TD3 twin critics, min in the target")
    p.add_argument("--no-target-clamp", action="store_true",
                   help="disable clamping the critic target to [-margin_bound, margin_bound]")
    p.add_argument("--data-dir", default="data/trajectories")
    p.add_argument("--out-prefix", default="data/models/value_wm",
                   help="saves <prefix>_actor.pt / _critic.pt")
    p.add_argument("--run-name", default=None, help="if set, write config + metrics to data/runs/value_<name>.json")
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = dataset_config(args.data_dir)
    args.dt = cfg["dt"] if cfg else DT
    if args.horizon is None:
        args.horizon = steps_for(args.horizon_sec, args.dt)
    if args.gamma is None:
        args.gamma = 1.0 - args.dt / args.lookahead_sec
    assert args.gamma_start <= args.gamma < 1.0, (args.gamma_start, args.gamma)
    return args


def load_frozen(module, path):
    module.load_state_dict(torch.load(path, weights_only=True, map_location=DEVICE))
    module.to(DEVICE).eval()
    for param in module.parameters():
        param.requires_grad_(False)
    return module


@torch.no_grad()
def build_nominal_transitions_wm(wm_model, margin, tokens_dir, batch_size=32, device="cpu", amp=False):
    """Nominal transitions and imagination start windows from cached tokens, via the frozen VideoTransformer.

    Uses the convention in dino_wm.py: the state at frame k is state_obs(frames k-2..k, a_{k-2}, a_{k-1}),
    and the transition (w_k, a_k, l(w_k), w_{k+1}, a_{k+1}) takes a_k, a_{k+1} from the recorded policy.
    """
    W = HISTORY_FRAMES
    S = wm_model.state_dim
    W_obs, A, W2_obs, A2, start_tokens, start_actions, start_states = [], [], [], [], [], [], []

    policies = available_policies(os.path.join(tokens_dir, "..", "trajectories"))
    if not policies:
        npz_files = sorted(f for f in os.listdir(tokens_dir) if f.endswith("_policy.npz"))
        policies = [f.replace("_policy.npz", "") for f in npz_files]

    for name in policies:
        d = np.load(os.path.join(tokens_dir, f"{name}_policy.npz"))
        tokens = d["tokens"]
        actions = d["actions"].astype(np.float32).reshape(len(d["actions"]), -1)[:, 0]
        prop = proprio(d["theta"], d["omega"], S) if S else None
        ep_starts = d["episode_starts"]
        ac_starts = d["action_starts"]

        for i in range(len(ep_starts) - 1):
            f0, f1 = int(ep_starts[i]), int(ep_starts[i + 1])
            a0, a1 = int(ac_starts[i]), int(ac_starts[i + 1])
            ep_tokens, ep_actions = tokens[f0:f1], actions[a0:a1]   # T+1 frames, T actions
            ep_prop = prop[f0:f1] if S else None
            if len(ep_tokens) < W + 2:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                states = episode_states(wm_model, ep_tokens, ep_actions, device, batch_size,
                                        ep_prop).float()     # frames W-1 .. T
            for k in range(W - 1, len(ep_tokens)):                   # every frame can start an imagined rollout
                start_tokens.append(torch.from_numpy(ep_tokens[k - W + 1:k + 1].copy()))
                start_actions.append(torch.from_numpy(ep_actions[k - W + 1:k].copy()))
                if S:
                    start_states.append(torch.from_numpy(ep_prop[k - W + 1:k + 1].copy()))
            for k in range(W - 1, len(ep_actions) - 1):              # needs a_k and a_{k+1}
                j = k - (W - 1)
                W_obs.append(states[j])
                W2_obs.append(states[j + 1])
                A.append(torch.tensor([ep_actions[k]]))
                A2.append(torch.tensor([ep_actions[k + 1]]))

    w = torch.stack(W_obs).unsqueeze(1).to(device)      # (N, 1, obs_dim) — window=1
    l = torch.cat([margin(w[s:s + 4096, 0]) for s in range(0, len(w), 4096)])
    nominal = {
        "w": w,
        "a": torch.stack(A).to(device),
        "l": l,
        "w2": torch.stack(W2_obs).unsqueeze(1).to(device),
        "a2": torch.stack(A2).to(device),
    }
    return (nominal, torch.stack(start_tokens), torch.stack(start_actions),
            torch.stack(start_states) if S else None)


class ReplayBuffer:
    def __init__(self, capacity, latent_size):
        self.capacity, self.ptr, self.size = capacity, 0, 0
        self.w = torch.zeros(capacity, 1, latent_size, device=DEVICE)
        self.a = torch.zeros(capacity, 1, device=DEVICE)
        self.l = torch.zeros(capacity, device=DEVICE)
        self.w2 = torch.zeros(capacity, 1, latent_size, device=DEVICE)

    def add(self, w, a, l, w2):
        idx = (self.ptr + torch.arange(len(w), device=DEVICE)) % self.capacity
        self.w[idx], self.a[idx], self.l[idx], self.w2[idx] = w, a, l, w2
        self.ptr = (self.ptr + len(w)) % self.capacity
        self.size = min(self.size + len(w), self.capacity)

    def sample(self, n):
        idx = torch.randint(self.size, (n,), device=DEVICE)
        return self.w[idx], self.a[idx], self.l[idx], self.w2[idx]


def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.mul_(1 - tau).add_(tau * sp)


def gamma_at(step, args):
    frac = min(1.0, step / max(1, args.steps // 2))
    return args.gamma_start + frac * (args.gamma - args.gamma_start)


def smoothed_target_action(actor_target, w2, args):
    a = actor_target(w2)
    noise = (torch.randn_like(a) * args.target_noise * A_MAX).clamp(
        -args.target_noise_clip * A_MAX, args.target_noise_clip * A_MAX)
    return (a + noise).clamp(-A_MAX, A_MAX)


@torch.no_grad()
def diagnostics(actor, critic, nominal):
    n = min(20_000, len(nominal["w"]))
    w, l = nominal["w"][:n], nominal["l"][:n]
    V = safety_value(actor, critic, w)
    return {
        "V_mean": float(V.mean()),
        "V_above_l": float(F.relu(V - l).mean()),
        "frac_V_neg": float((V < 0).float().mean()),
        "frac_l_neg": float((l < 0).float().mean()),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    wm_model = load_wm(args.wm_path, DEVICE)
    for p in wm_model.parameters():
        p.requires_grad_(False)
    if args.latent_size is None:
        args.latent_size = wm_model.total_dim
    assert args.latent_size == wm_model.total_dim, "latent size must match the world model"
    L = args.latent_size
    print(f"Device: {DEVICE}")
    print(f"world model {args.wm_path}: action encoder {wm_model.action_encoder_type}, proprio dims {wm_model.state_dim}")
    print(f"latent_size={L}")
    print(f"dt {args.dt:.4f} s: horizon {args.horizon} steps ({args.horizon * args.dt:.2f} s), "
          f"gamma {args.gamma:.4f} (lookahead {args.dt / (1 - args.gamma):.2f} s)")

    margin = load_frozen(
        Margin(latent_size=L, hidden_size=args.margin_hidden, bound=args.margin_bound),
        args.margin)

    use_amp = DEVICE.type == "cuda" and not args.no_amp
    print(f"World model precision: {'bf16 autocast' if use_amp else 'fp32'}")
    print("Building nominal transitions through frozen VideoTransformer...")
    nominal, start_tokens, start_actions, start_states = build_nominal_transitions_wm(
        wm_model, margin, args.tokens_dir, device=DEVICE, amp=use_amp)

    n_nominal = len(nominal["w"])
    print(f"{n_nominal} nominal transitions, "
          f"{(nominal['l'] < 0).float().mean():.1%} of nominal states have l < 0")

    actor = Actor(L, window=1, hidden=args.actor_hidden, arch=args.net_arch).to(DEVICE)
    critic = Critic(L, window=1, hidden=args.critic_hidden, n_heads=args.n_critics, arch=args.net_arch).to(DEVICE)
    actor_target, critic_target = copy.deepcopy(actor), copy.deepcopy(critic)
    for net in (actor_target, critic_target):
        for param in net.parameters():
            param.requires_grad_(False)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=args.lr_actor)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=args.lr_critic)

    buffer = ReplayBuffer(args.buffer_size, L)
    envs = DINOWMRollouts(
        wm_model, margin, start_tokens, start_actions,
        args.n_envs, args.horizon, DEVICE, amp=use_amp, start_states=start_states)

    for _ in range(args.warmup_steps):
        a = (torch.rand(args.n_envs, 1, device=DEVICE) * 2 - 1) * A_MAX
        transition, _ = envs.step(a)
        buffer.add(*transition)

    n_nom = int(round(args.batch_size * args.nominal_fraction))
    n_safe = args.batch_size - n_nom
    log = {"critic_loss": 0.0, "actor_loss": 0.0, "q": 0.0, "fail_rate": 0.0, "abs_a": 0.0}
    actor_updates = 0

    for step in range(1, args.steps + 1):
        with torch.no_grad():
            a_env = actor(envs.w)
            a_env = (a_env + torch.randn_like(a_env) * args.explore_std * A_MAX).clamp(-A_MAX, A_MAX)
        transition, fail_rate = envs.step(a_env)
        buffer.add(*transition)

        w_s, a_s, l_s, w2_s = buffer.sample(n_safe)
        idx = torch.randint(n_nominal, (n_nom,), device=DEVICE)
        w_n, a_n, l_n, w2_n, a2_n = (nominal[k][idx] for k in ("w", "a", "l", "w2", "a2"))

        gamma = gamma_at(step, args)
        with torch.no_grad():
            a2_s = smoothed_target_action(actor_target, w2_s, args)
            if args.nominal_next_action == "actor":
                a2_n = smoothed_target_action(actor_target, w2_n, args)
            w, a, l = torch.cat([w_s, w_n]), torch.cat([a_s, a_n]), torch.cat([l_s, l_n])
            w2, a2 = torch.cat([w2_s, w2_n]), torch.cat([a2_s, a2_n])
            q_next = critic_target.q_min(w2, a2)
            y = (1 - gamma) * l + gamma * torch.minimum(l, q_next)
            if not args.no_target_clamp:
                y = y.clamp(-args.margin_bound, args.margin_bound)

        qs = critic(w, a)
        critic_loss = sum(F.mse_loss(q, y) for q in qs)
        opt_critic.zero_grad()
        critic_loss.backward()
        opt_critic.step()

        if step % args.policy_delay == 0:
            actor_loss = -critic(w, actor(w))[0].mean()
            opt_actor.zero_grad()
            actor_loss.backward()
            opt_actor.step()
            soft_update(actor_target, actor, args.tau)
            soft_update(critic_target, critic, args.tau)
            log["actor_loss"] += actor_loss.item()
            actor_updates += 1

        log["critic_loss"] += critic_loss.item()
        log["q"] += qs[0].mean().item()
        log["fail_rate"] += fail_rate
        log["abs_a"] += a_env.abs().mean().item()

        if step % args.log_every == 0:
            d = diagnostics(actor, critic, nominal)
            print(f"step {step:>7}  gamma {gamma:.4f}  critic {log['critic_loss'] / args.log_every:.4f}  "
                  f"actor {log['actor_loss'] / max(1, actor_updates):.4f}  Q {log['q'] / args.log_every:+.3f}  "
                  f"imagined fail {log['fail_rate'] / args.log_every:.3f}  |a| {log['abs_a'] / args.log_every:.2f}  "
                  f"| real: V {d['V_mean']:+.3f}  V>l {d['V_above_l']:.4f}  "
                  f"V<0 {d['frac_V_neg']:.3f} (l<0 {d['frac_l_neg']:.3f})")
            log = {k: 0.0 for k in log}
            actor_updates = 0

    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    torch.save(actor.state_dict(), f"{args.out_prefix}_actor.pt")
    torch.save(critic.state_dict(), f"{args.out_prefix}_critic.pt")
    print(f"Saved {args.out_prefix}_actor.pt and {args.out_prefix}_critic.pt")

    if args.run_name:
        os.makedirs("data/runs", exist_ok=True)
        path = f"data/runs/value_{args.run_name}.json"
        with open(path, "w") as f:
            json.dump({"config": {k: v for k, v in vars(args).items()},
                       "final": diagnostics(actor, critic, nominal)}, f, indent=2)
        print(f"Metrics written to {path}")


if __name__ == "__main__":
    main()
