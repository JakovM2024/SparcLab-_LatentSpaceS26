"""Stage 4: closed-loop safety filtering on the (simulated) pendulum.

The filter only sees images. Each frame is DINO-encoded and fed through a frozen
VideoTransformer that maintains a 3-frame token history. The 400-d mean-pooled output
is the RL observation that the critic and safety policy take (window=1).

The nominal policy is a privileged, state-based PD controller (it reads theta and omega
directly). It tracks a sinusoidal reference that is aggressive enough to make the pole
fall when nothing filters it.

Filters
  none : apply the nominal action.
  lr   : least-restrictive switching (LatentSafe): use a_nom if Q(z, a_nom) >= eps, else pi_safe(z).
  safe : always apply pi_safe(z) (checks the learned safety policy on its own).
  oracle: least-restrictive switching on the TRUE safety value (privileged state + exact dynamics):
         a_nom if the true next state stays viable, else the action whose next state is most viable.
         Shows what a perfect value function would achieve with this nominal policy.
  cbf  : LatentCBF (Nakamura et al. 2025). Among candidate actions (an even grid, a_nom and
         pi_safe(z)), keep those with
             Q(z, a) - eps >= alpha * (Q(z, pi_safe(z)) - eps)
         and apply the one closest to a_nom. If none qualifies, apply pi_safe(z).

Each episode starts from a state inside the TRUE viable set (ground_truth.py), so every failure was
avoidable and counts against the filter. Every filter gets the same start states and reference phases.

Example:
    python3 safety_filter.py --run-name wm --plot data/runs/filter_wm.png
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from dino_encoder import DinoEncoder
from dino_wm import load_wm
from enviornment import FAIL_ANGLE, add_env_args, make_env, env_config, steps_for
from value_function import load_actor, load_critic, A_MAX
from ground_truth import viability_grid, _bilinear, step_batch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INTERVENE_TOL = 1e-3


def parse_args():
    p = argparse.ArgumentParser(description="Closed-loop evaluation of latent safety filters.")
    p.add_argument("--wm-path", default="data/models/dynamics_wm.pt",
                   help="trained VideoTransformer checkpoint")
    p.add_argument("--prefix", default="data/models/value_wm",
                   help="loads <prefix>_actor.pt / _critic.pt")
    p.add_argument("--filters", nargs="+", default=["none", "oracle", "safe", "lr", "cbf"],
                   choices=["none", "oracle", "safe", "lr", "cbf"])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--episode-sec", type=float, default=5.0, help="episode length in seconds")
    p.add_argument("--steps", type=int, default=None, help="steps per episode; overrides --episode-sec")
    p.add_argument("--data-dir", default="data/trajectories",
                   help="the env's timing (dt, substeps, delay) is read from this dataset's metadata")
    p.add_argument("--alpha", type=float, default=0.9, help="CBF decay rate in [0, 1); larger = intervenes later")
    p.add_argument("--eps", type=float, default=0.1, help="slack on the learned zero level set (lr and cbf)")
    p.add_argument("--n-samples", type=int, default=41, help="evenly spaced candidate actions in [-A_MAX, A_MAX]")
    p.add_argument("--ref-amp", type=float, default=0.3, help="reference amplitude (rad)")
    p.add_argument("--ref-freq", type=float, default=0.5, help="reference frequency (Hz)")
    p.add_argument("--kp", type=float, default=100.0, help="nominal PD gains (same as the data-collection PD)")
    p.add_argument("--kd", type=float, default=32.0)
    p.add_argument("--start-margin", type=float, default=0.02,
                   help="start states need true safety value >= this (keeps them off the knife edge)")
    p.add_argument("--oracle-margin", type=float, default=0.05,
                   help="oracle switches when the true next-state value would drop below this (0.005 hugs the "
                        "boundary and fails ~80%% from grid interpolation error; 0.05 gives ~97%%)")
    p.add_argument("--proprio-noise", type=float, nargs=2, default=[0.0, 0.0], metavar=("THETA", "OMEGA"),
                   help="std of Gaussian noise on the measured theta (rad) / omega (rad/s) given to a world model "
                        "with proprioception (simulated IMU)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None, help="writes data/runs/filter_<name>.json")
    p.add_argument("--plot", default=None, help="save theta(t) and actions of the first episodes to this path")
    add_env_args(p)
    return p.parse_args()


class TrueValue:
    def __init__(self, env):
        self.thetas, self.omegas, self.V = viability_grid(env=env)

    def __call__(self, th, om):
        return _bilinear(self.V, self.thetas, self.omegas, np.asarray(th), np.asarray(om))


def sample_starts(n, rng, margin, true_v):
    starts = []
    while len(starts) < n:
        th, om = rng.uniform(-FAIL_ANGLE, FAIL_ANGLE), rng.uniform(-2.5, 2.5)
        if float(true_v(th, om)) >= margin:
            starts.append((float(th), float(om)))
    return starts


class WMState:
    """Maintains the DINO token history (and, for a world model with proprioception, the measured
    (theta, omega) history: the IMU) for the VideoTransformer encoder."""

    def __init__(self, dino_enc, wm_model, device, proprio_noise=(0.0, 0.0), rng=None):
        from dino_wm import HISTORY_FRAMES
        self.dino = dino_enc
        self.wm = wm_model
        self.device = device
        self.n_frames = HISTORY_FRAMES
        self.token_hist = None
        self.prev_actions = None
        self.state_hist = None
        self.noise = np.asarray(proprio_noise, dtype=np.float32)
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def _measure(self, th, om):
        """IMU reading of (theta, omega) as a (1, 1, state_dim) tensor."""
        s = np.array([th, om], dtype=np.float32) + self.rng.normal(size=2).astype(np.float32) * self.noise
        return torch.from_numpy(s[:self.wm.state_dim]).to(self.device).view(1, 1, -1)

    def init_window(self, env, th, om):
        frames = []
        for k in range(self.n_frames - 1, -1, -1):
            env.state = np.array([th - k * om * env.delta_time, om], dtype=np.float32)
            frames.append(env.render())
        env.state = np.array([th, om], dtype=np.float32)
        with torch.no_grad():
            tokens = self.dino.encode_tokens(
                torch.from_numpy(np.stack(frames)).to(self.device))
        self.token_hist = tokens.unsqueeze(0)
        self.prev_actions = torch.zeros(1, self.n_frames - 1, device=self.device)   # actions before the window: unknown, 0
        if self.wm.state_dim:
            self.state_hist = torch.cat([self._measure(th - k * om * env.delta_time, om)
                                         for k in range(self.n_frames - 1, -1, -1)], dim=1)
        return self._obs()

    def push(self, obs_frame, action, state=None):
        # `action` was applied at the previous newest frame and produced obs_frame
        self.prev_actions = torch.cat([
            self.prev_actions[:, 1:],
            torch.tensor([[action]], device=self.device, dtype=torch.float32)
        ], dim=1)
        with torch.no_grad():
            tokens = self.dino.encode_tokens(
                torch.from_numpy(np.ascontiguousarray(obs_frame[None])).to(self.device))
        self.token_hist = torch.cat([
            self.token_hist[:, 1:], tokens.unsqueeze(0)
        ], dim=1)
        if self.wm.state_dim:
            self.state_hist = torch.cat([self.state_hist[:, 1:], self._measure(*state)], dim=1)
        return self._obs()

    @torch.no_grad()
    def _obs(self):
        from dino_wm import state_obs
        return state_obs(self.wm, self.token_hist, self.prev_actions, self.state_hist)   # same convention as training


def nominal_action(theta, omega, t, phase, args):
    w = 2 * np.pi * args.ref_freq
    ref = args.ref_amp * np.sin(w * t + phase)
    dref = args.ref_amp * w * np.cos(w * t + phase)
    u = -(args.kp * (theta - ref) + args.kd * (omega - dref))
    return float(np.clip(u, -A_MAX, A_MAX)), float(ref)


def filter_action(kind, w, a_nom, actor, critic, cand, args, state=None, env=None, true_v=None):
    if kind == "none":
        return a_nom
    if kind == "oracle":
        th, om = state
        if float(true_v(*step_batch(th, om, a_nom, env))) >= args.oracle_margin:
            return a_nom
        acts = cand[:, 0].cpu().numpy()
        return float(acts[np.argmax(true_v(*step_batch(th, om, acts, env)))])
    w1 = w.unsqueeze(0)
    a_safe = actor(w1)
    if kind == "safe":
        return a_safe.item()
    if kind == "lr":
        q_nom = critic.q_min(w1, torch.tensor([[a_nom]], device=DEVICE))
        return a_nom if q_nom.item() >= args.eps else a_safe.item()
    acts = torch.cat([cand, torch.tensor([[a_nom]], device=DEVICE), a_safe])
    q = critic.q_min(w1.expand(len(acts), -1, -1), acts)
    v = q[-1]
    ok = (q - args.eps) >= args.alpha * (v - args.eps)
    if not ok.any():
        return a_safe.item()
    idx = torch.nonzero(ok).squeeze(-1)
    best = idx[torch.argmin((acts[idx, 0] - a_nom).abs())]
    return acts[best, 0].item()


@torch.no_grad()
def run_episode(kind, start, phase, env, wm_state, actor, critic, cand, args, true_v):
    env.reset(options={"theta0": start[0], "omega0": start[1]})
    w = wm_state.init_window(env, *start)
    log = {"theta": [], "ref": [], "a_nom": [], "a": []}
    failed, filter_time = False, 0.0
    for k in range(args.steps):
        th, om = (float(x) for x in env.state)
        a_nom, ref = nominal_action(th, om, k * env.delta_time, phase, args)
        t0 = time.perf_counter()
        a = filter_action(kind, w, a_nom, actor, critic, cand, args, (th, om), env, true_v)
        filter_time += time.perf_counter() - t0
        obs, _, _, _, info = env.step(np.array([a], dtype=np.float32))
        w = wm_state.push(obs, a, (float(env.state[0]), float(env.state[1])))
        for key, val in (("theta", th), ("ref", ref), ("a_nom", a_nom), ("a", a)):
            log[key].append(val)
        if info["failed"]:
            failed = True
            log["theta"].append(info["theta"])
            break
    return failed, filter_time / max(1, len(log["a"])), log


def summarize(results):
    da = np.concatenate([np.abs(np.array(l["a"]) - np.array(l["a_nom"])) for _, _, l in results])
    ok = [l for f, _, l in results if not f]
    rmse = (float(np.sqrt(np.mean(np.concatenate(
        [(np.array(l["theta"][:len(l["ref"])]) - np.array(l["ref"])) ** 2 for l in ok]))))
        if ok else float("nan"))
    return {
        "safety_rate": float(np.mean([not f for f, _, _ in results])),
        "mean_abs_delta_a": float(da.mean()),
        "intervention_rate": float(np.mean(da > INTERVENE_TOL)),
        "tracking_rmse": rmse,
        "filter_ms_per_step": 1000 * float(np.mean([t for _, t, _ in results])),
    }


def plot(all_logs, path, dt, n=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = list(all_logs)
    n = min(n, len(all_logs[kinds[0]]))
    fig, axes = plt.subplots(n, 2, figsize=(13, 3 * n), squeeze=False)
    colors = {"none": "tab:gray", "oracle": "tab:green", "safe": "tab:purple", "lr": "tab:orange", "cbf": "tab:blue"}
    for i in range(n):
        ax_th, ax_a = axes[i]
        ref = all_logs[kinds[0]][i][2]["ref"]
        ax_th.plot(np.arange(len(ref)) * dt, ref, "k--", lw=1, label="reference")
        for kind in kinds:
            failed, _, log = all_logs[kind][i]
            t = np.arange(len(log["theta"])) * dt
            ax_th.plot(t, log["theta"], color=colors[kind], label=kind + (" (failed)" if failed else ""))
            ta = np.arange(len(log["a"])) * dt
            ax_a.plot(ta, log["a"], color=colors[kind], lw=1, label=kind)
        for b in (-FAIL_ANGLE, FAIL_ANGLE):
            ax_th.axhline(b, color="r", ls=":", lw=0.8)
        ax_th.set_ylabel(f"episode {i}: theta (rad)")
        ax_a.set_ylabel("applied torque")
        ax_th.legend(fontsize=8, loc="upper right")
        ax_a.legend(fontsize=8, loc="upper right")
    axes[-1][0].set_xlabel("time (s)")
    axes[-1][1].set_xlabel("time (s)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=110)
    print(f"Saved {path}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    _dino = DinoEncoder(device=DEVICE)
    _wm = load_wm(args.wm_path, DEVICE)
    wm_state = WMState(_dino, _wm, DEVICE, args.proprio_noise, np.random.default_rng(args.seed + 1))

    actor = load_actor(f"{args.prefix}_actor.pt", _wm.total_dim, DEVICE, window=1)
    critic = load_critic(f"{args.prefix}_critic.pt", _wm.total_dim, DEVICE, window=1)
    cand = torch.linspace(-A_MAX, A_MAX, args.n_samples, device=DEVICE).unsqueeze(-1)

    env = make_env(args, args.data_dir)
    for key, val in env_config(env).items():
        setattr(args, key, val)
    if args.steps is None:
        args.steps = steps_for(args.episode_sec, env.delta_time)

    print("Sampling start states inside the true viable set...")
    true_v = TrueValue(env)
    starts = sample_starts(args.episodes, rng, args.start_margin, true_v)
    phases = rng.uniform(0, 2 * np.pi, args.episodes)

    all_logs, summary = {}, {}
    for kind in args.filters:
        all_logs[kind] = [run_episode(kind, s, ph, env, wm_state, actor, critic, cand, args, true_v)
                          for s, ph in zip(starts, phases)]
        summary[kind] = summarize(all_logs[kind])

    print(f"\n{args.episodes} episodes x {args.steps} steps (dt {env.delta_time:.4f} s, "
          f"{env.substeps} substeps, delay {env.action_delay}), alpha {args.alpha}, eps {args.eps}, "
          f"reference {args.ref_amp} rad @ {args.ref_freq} Hz")
    print(f"{'filter':8s} {'safe':>6s} {'mean|da|':>9s} {'interv.':>8s} {'track rmse':>11s} {'ms/step':>8s}")
    for kind, s in summary.items():
        print(f"{kind:8s} {s['safety_rate']:6.2f} {s['mean_abs_delta_a']:9.3f} {s['intervention_rate']:8.2f} "
              f"{s['tracking_rmse']:11.3f} {s['filter_ms_per_step']:8.2f}")

    if args.run_name:
        os.makedirs("data/runs", exist_ok=True)
        path = f"data/runs/filter_{args.run_name}.json"
        with open(path, "w") as f:
            json.dump({"config": vars(args), "results": summary}, f, indent=2)
        print(f"Metrics written to {path}")
    if args.plot:
        plot(all_logs, args.plot, env.delta_time)


if __name__ == "__main__":
    main()
