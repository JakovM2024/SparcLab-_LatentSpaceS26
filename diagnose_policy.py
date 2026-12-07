"""Why does the learned safety policy fail in closed loop? Critic fooled vs actor not maximizing.

Runs pi_safe alone (the `safe` filter of safety_filter.py, same start states for the same --seed) on the
real sim pendulum and logs, at every step:
  - true state (theta, omega) and its ground-truth viability value V_gt (ground_truth.py),
  - learned V = Q(w, pi_safe(w)) and margin l(w),
  - Q(w, a) over an action grid, and the TRUE viability of the next state for each grid action,
  - an imagined H-step rollout under the actor from the current real token history (what the critic
    was trained on), with theta read from the imagined tokens by nearest neighbour in the token bank,
  - how many dataset states lie near the true (theta, omega) (is pi_safe off the data distribution?).

Per failed episode, the "fatal step" is the last step whose true state was still viable (V_gt >= 0)
before it became doomed. At that step:
  critic  : the action with the highest Q is itself doomed -> the critic ranks actions wrong.
  actor   : the highest-Q action is viable but pi_safe chose a doomed one -> the actor does not
            maximize Q (critic is fine there, actor training is the problem).

Aggregate numbers to read:
  - sign agreement of V on pi_safe's own states vs the 92% on dataset states (gt_wm_h8.json);
    a big drop means the critic is wrong exactly where the policy goes (off-distribution),
  - imagined vs real theta error over the horizon, compared with the dataset open-loop error
    (dyn_wm_check.json); large here = the world model is wrong on these states,
  - whether imagination predicts the real failures within H steps (recall / false alarms).

Usage:
    python3 diagnose_policy.py --run-name wm_h8 --plot data/runs/diag_wm_h8.png
"""
import argparse
import json
import os

import numpy as np
import torch

from check_dino_wm import Bank
from data_collectionINVP import available_policies
from dino_encoder import DinoEncoder
from dino_wm import load_wm, state_obs, predict_next
from enviornment import FAIL_ANGLE, add_env_args, make_env, env_config, steps_for
from ground_truth import step_batch
from latent_encoder import Margin
from safety_filter import TrueValue, WMState, sample_starts
from value_function import load_actor, load_critic, A_MAX

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wm-path", default="data/models/dynamics_wm.pt")
    p.add_argument("--prefix", default="data/models/value_wm_h8", help="loads <prefix>_actor.pt / _critic.pt")
    p.add_argument("--margin", default="data/models/margin_wm.pt")
    p.add_argument("--margin-hidden", type=int, default=128)
    p.add_argument("--margin-bound", type=float, default=2.0)
    p.add_argument("--tokens-dir", default="data/dino_tokens", help="token bank for reading theta")
    p.add_argument("--data-dir", default="data/trajectories")
    p.add_argument("--episodes", type=int, default=20,
                   help="the first N start states of safety_filter.py with the same --seed")
    p.add_argument("--episode-sec", type=float, default=5.0)
    p.add_argument("--horizon", type=int, default=8, help="imagination steps (value_wm_h8 trained with 8)")
    p.add_argument("--n-samples", type=int, default=41, help="action grid in [-A_MAX, A_MAX]")
    p.add_argument("--start-margin", type=float, default=0.02, help="same as safety_filter.py")
    p.add_argument("--cov-dtheta", type=float, default=0.02, help="coverage box half-width in theta (rad)")
    p.add_argument("--cov-domega", type=float, default=0.1, help="coverage box half-width in omega (rad/s)")
    p.add_argument("--batch", type=int, default=32, help="imagined rollouts per transformer batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None, help="writes data/runs/diag_<name>.json")
    p.add_argument("--plot", default=None, help="save per-episode diagnostics of the first episodes here")
    add_env_args(p)
    return p.parse_args()


class Coverage:
    """How well the dataset covers a TRUE state (theta, omega). Single frames are no use here: the 84x84
    renders quantize the angle, so most closed-loop frames are pixel-identical to some dataset frame.
    What can be new is the combination of angle and velocity, so coverage is measured in (theta, omega):
    the number of dataset states within a box of +-dth, +-dom."""

    def __init__(self, data_dir, policies, dth, dom):
        th, om = [], []
        for name in policies:
            d = np.load(os.path.join(data_dir, f"{name}_policy.npz"))
            th.append(d["theta"]), om.append(d["omega"])
        th, om = np.concatenate(th), np.concatenate(om)
        keep = np.abs(th) <= FAIL_ANGLE
        self.dth, self.dom = dth, dom
        self.pts = torch.tensor(np.stack([th[keep] / dth, om[keep] / dom], 1), dtype=torch.float32, device=DEVICE)

    @torch.no_grad()
    def count(self, th, om):
        q = torch.tensor(np.stack([np.asarray(th) / self.dth, np.asarray(om) / self.dom], 1), dtype=torch.float32, device=DEVICE)
        return self._count(q)

    def _count(self, q):
        out = []
        for s in range(0, len(q), 256):
            diff = (q[s:s + 256, None] - self.pts[None]).abs()
            out.append(((diff <= 1).all(-1)).sum(1))
        return torch.cat(out).cpu().numpy()

    def floor(self, n, rng):
        """Coverage of dataset states themselves (minus the point itself): the in-distribution scale."""
        idx = rng.choice(len(self.pts), n, replace=False)
        return self._count(self.pts[idx]) - 1


@torch.no_grad()
def run_episode(start, env, wm_state, actor, critic, margin, cand, true_v, steps):
    env.reset(options={"theta0": start[0], "omega0": start[1]})
    w = wm_state.init_window(env, *start)
    acts_np = cand[:, 0].cpu().numpy()
    log = {k: [] for k in ("theta", "omega", "v_gt", "V", "l", "a", "q_grid", "tv_grid", "tv_a")}
    hists, prevs, sts, failed = [], [], [], False
    for _ in range(steps):
        th, om = (float(x) for x in env.state)
        w1 = w.unsqueeze(0)                                            # (1, 1, 400)
        a = actor(w1)                                                  # (1, 1)
        q_grid = critic.q_min(w1.expand(len(cand), -1, -1), cand)
        tv_grid = true_v(*step_batch(th, om, acts_np, env))
        for key, val in (("theta", th), ("omega", om), ("v_gt", float(true_v(th, om))),
                         ("V", critic.q_min(w1, a).item()), ("l", margin(w).item()), ("a", a.item()),
                         ("q_grid", q_grid.cpu().numpy()), ("tv_grid", tv_grid),
                         ("tv_a", float(true_v(*step_batch(th, om, a.item(), env))))):
            log[key].append(val)
        hists.append(wm_state.token_hist[0].half())
        prevs.append(wm_state.prev_actions[0].clone())
        if wm_state.state_hist is not None:
            sts.append(wm_state.state_hist[0].clone())
        obs, _, _, _, info = env.step(np.array([a.item()], dtype=np.float32))
        w = wm_state.push(obs, a.item(), (float(env.state[0]), float(env.state[1])))
        if info["failed"]:
            failed = True
            break
    log = {k: np.array(v) for k, v in log.items()}
    log["theta_end"] = float(env.state[0])                             # state after the last action
    log["failed"] = failed
    return log, torch.stack(hists), torch.stack(prevs), (torch.stack(sts) if sts else None)


@torch.no_grad()
def imagine(model, actor, margin, hists, prevs, sts, horizon, bank, batch):
    """Imagined rollouts under the actor from every logged step. Returns l (n, H+1), theta (n, H), a (n, H)."""
    amp = DEVICE.type == "cuda"
    L, TH, A = [], [], []
    for s in range(0, len(hists), batch):
        hist, prev = hists[s:s + batch].float(), prevs[s:s + batch]
        st = sts[s:s + batch] if sts is not None else None
        ls, toks, acts = [], [], []
        for _ in range(horizon):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                w = state_obs(model, hist, prev, st).float()
            ls.append(margin(w))
            a = actor(w.unsqueeze(1)).reshape(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                nxt, nst = predict_next(model, hist, prev, a, st)
            nxt = nxt.float()
            hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
            prev = torch.cat([prev[:, 1:], a[:, None]], 1)
            if st is not None:
                st = torch.cat([st[:, 1:], nst.float()[:, None]], 1)
            toks.append(nxt)
            acts.append(a)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            w = state_obs(model, hist, prev, st).float()
        ls.append(margin(w))
        th = bank.read_theta(torch.stack(toks, 1).flatten(0, 1))
        L.append(torch.stack(ls, 1).cpu())
        TH.append(th.view(-1, horizon).cpu())
        A.append(torch.stack(acts, 1).cpu())
    return torch.cat(L).numpy(), torch.cat(TH).numpy(), torch.cat(A).numpy()


@torch.no_grad()
def action_sensitivity(model, bank, hists, prevs, sts, states, env, horizon, batch):
    """Does imagination respond to torque like the real pole? From each logged state, hold +A_MAX and -A_MAX
    for `horizon` steps; compare theta(+) - theta(-) in imagination (read from tokens) with the real physics."""
    amp = DEVICE.type == "cuda"
    out = {"imag": [], "real": []}
    for s in range(0, len(hists), batch):
        res = []
        for sign in (1.0, -1.0):
            hist, prev = hists[s:s + batch].float(), prevs[s:s + batch]
            st = sts[s:s + batch] if sts is not None else None
            a = torch.full((len(hist),), sign * A_MAX, device=DEVICE)
            for _ in range(horizon):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    nxt, nst = predict_next(model, hist, prev, a, st)
                hist = torch.cat([hist[:, 1:], nxt.float()[:, None]], 1)
                prev = torch.cat([prev[:, 1:], a[:, None]], 1)
                if st is not None:
                    st = torch.cat([st[:, 1:], nst.float()[:, None]], 1)
            res.append(bank.read_theta(hist[:, -1]).cpu().numpy())
        out["imag"].append(res[0] - res[1])
        th, om = states[s:s + batch, 0], states[s:s + batch, 1]
        ends = []
        for sign in (1.0, -1.0):
            t, o = th.copy(), om.copy()
            for _ in range(horizon):
                t, o = step_batch(t, o, sign * A_MAX, env)
            ends.append(t)
        out["real"].append(ends[0] - ends[1])
    return np.concatenate(out["imag"]), np.concatenate(out["real"])


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def fatal_step(log):
    """Last viable step before the true state became doomed (V_gt < 0), or None."""
    doomed = np.nonzero(log["v_gt"] < 0)[0]
    if not len(doomed) or doomed[0] == 0:
        return None, (int(doomed[0]) if len(doomed) else None)
    return int(doomed[0]) - 1, int(doomed[0])


def analyse(logs, imag, acts_np, dt, horizon):
    rows, ep_rows = [], []
    for i, log in enumerate(logs):
        n = len(log["a"])
        th_real = np.append(log["theta"], log["theta_end"])           # theta at step 0..n
        l_im, th_im, _ = imag[i]
        f, k_doom = fatal_step(log)
        ep = {"episode": i, "failed": bool(log["failed"]), "steps": n, "fail_t": n * dt if log["failed"] else None,
              "doom_t": None if k_doom is None else k_doom * dt}
        if f is not None:
            qbest = int(np.argmax(log["q_grid"][f]))
            ep.update({
                "fatal_t": f * dt, "theta": float(log["theta"][f]), "omega": float(log["omega"][f]),
                "a_actor": float(log["a"][f]), "a_qbest": float(acts_np[qbest]),
                "a_truebest": float(acts_np[np.argmax(log["tv_grid"][f])]),
                "Q_actor": float(log["V"][f]), "Q_qbest": float(log["q_grid"][f][qbest]),
                "true_next_V_actor": float(log["tv_a"][f]),
                "true_next_V_qbest": float(log["tv_grid"][f][qbest]),
                "any_viable_action": bool(log["tv_grid"][f].max() >= 0),
                "imagined_min_l": float(l_im[f].min()),
                "V_after_doom_pos_frac": float(np.mean(log["V"][k_doom:] > 0)),
            })
            ep["blame"] = ("actor" if ep["true_next_V_qbest"] >= 0 and ep["true_next_V_actor"] < 0
                           else "critic")
        ep_rows.append(ep)
        for k in range(n):
            r = {"v_gt": log["v_gt"][k], "V": log["V"][k], "cov": log["cov"][k],
                 "gap": log["q_grid"][k].max() - log["V"][k],
                 "rank": spearman(log["q_grid"][k], log["tv_grid"][k]) if np.ptp(log["tv_grid"][k]) > 1e-3 else np.nan,
                 "fail_within_H": bool(log["failed"] and n - k <= horizon),
                 "im_fail": bool(l_im[k].min() < 0), "doomed": log["v_gt"][k] < 0}
            for h in (1, horizon // 2, horizon):
                r[f"err_h{h}"] = abs(th_im[k, h - 1] - th_real[k + h]) if k + h <= n and abs(th_real[k + h]) <= FAIL_ANGLE else np.nan
            rows.append(r)
    return rows, ep_rows


def summarize(rows, ep_rows, floor, horizon):
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    v_gt, V = col("v_gt"), col("V")
    fw, imf = col("fail_within_H").astype(bool), col("im_fail").astype(bool)
    fatal = [e for e in ep_rows if "blame" in e]
    s = {
        "episodes": len(ep_rows), "safety_rate": float(np.mean([not e["failed"] for e in ep_rows])),
        "steps": len(rows),
        "V_sign_agreement_closed_loop": float(np.mean((V >= 0) == (v_gt >= 0))),
        "unsafe_called_safe_closed_loop": float(np.mean((V >= 0) & (v_gt < 0))),
        "safe_called_unsafe_closed_loop": float(np.mean((V < 0) & (v_gt >= 0))),
        "V_pos_while_doomed": float(np.mean(V[v_gt < 0] >= 0)) if (v_gt < 0).any() else None,
        "actor_gap_mean": float(np.mean(col("gap"))), "actor_gap_p90": float(np.percentile(col("gap"), 90)),
        "q_vs_true_rank_corr": float(np.nanmean(col("rank"))),
        "coverage_closed_loop_median": float(np.median(col("cov"))),
        "coverage_dataset_median": float(np.median(floor)),
        "frac_steps_uncovered": float(np.mean(col("cov") == 0)),
        "frac_steps_below_dataset_p5": float(np.mean(col("cov") < np.percentile(floor, 5))),
        "V_sign_agreement_uncovered": (float(np.mean(((V >= 0) == (v_gt >= 0))[col("cov") == 0]))
                                       if (col("cov") == 0).any() else None),
        "V_sign_agreement_covered": (float(np.mean(((V >= 0) == (v_gt >= 0))[col("cov") > 0]))
                                     if (col("cov") > 0).any() else None),
        "imagination_recall": float(np.mean(imf[fw])) if fw.any() else None,
        "imagination_false_alarm": float(np.mean(imf[~fw])) if (~fw).any() else None,
        "blame_counts": {b: sum(e["blame"] == b for e in fatal) for b in ("critic", "actor")},
        "fatal_steps_found": len(fatal),
    }
    for h in sorted({1, horizon // 2, horizon}):
        s[f"imagined_theta_err_h{h}"] = float(np.nanmean(col(f"err_h{h}")))
    return s


def plot(logs, imag, acts_np, path, dt, horizon, n=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(n, len(logs))
    fig, axes = plt.subplots(n, 3, figsize=(17, 3.2 * n), squeeze=False)
    for i in range(n):
        log, (l_im, th_im, _) = logs[i], imag[i]
        t = np.arange(len(log["a"])) * dt
        f, k_doom = fatal_step(log)
        ax = axes[i][0]
        ax.plot(t, log["theta"], "k", label="real θ")
        ax.plot(t + horizon * dt, th_im[:, -1], "tab:red", lw=1, label=f"imagined θ at +{horizon} steps")
        ax.plot(t + dt, th_im[:, 0], "tab:orange", lw=1, label="imagined θ at +1 step")
        for b in (-FAIL_ANGLE, FAIL_ANGLE):
            ax.axhline(b, color="r", ls=":", lw=0.8)
        ax.set_ylabel(f"episode {i}: θ (rad)")
        ax = axes[i][1]
        ax.plot(t, log["V"], "tab:blue", label="learned V = Q(w, π_safe)")
        ax.plot(t, log["l"], "tab:cyan", lw=1, label="learned margin l")
        ax.plot(t, l_im.min(1), "tab:purple", lw=1, ls="--", label="min imagined l (H)")
        ax2 = ax.twinx()
        ax2.plot(t, log["v_gt"], "tab:green", label="true V_gt (rad)")
        ax2.axhline(0, color="tab:green", ls=":", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("learned (margin units)")
        ax2.set_ylabel("V_gt", color="tab:green")
        ax = axes[i][2]
        ax.plot(t, log["a"], "tab:purple", label="π_safe")
        ax.plot(t, acts_np[np.argmax(log["q_grid"], 1)], "tab:blue", lw=1, ls="--", label="argmax_a Q")
        ax.plot(t, acts_np[np.argmax(log["tv_grid"], 1)], "tab:green", lw=1, ls=":", label="true best a")
        ax.set_ylabel("torque")
        for a in axes[i]:
            if k_doom is not None:
                a.axvline(k_doom * dt, color="gray", ls="--", lw=0.8)
        if i == 0:
            axes[i][0].legend(fontsize=7, loc="upper right")
            axes[i][1].legend(fontsize=7, loc="upper right")
            ax2.legend(fontsize=7, loc="lower right")
            axes[i][2].legend(fontsize=7, loc="upper right")
    for a in axes[-1]:
        a.set_xlabel("time (s)   [gray dashed: true state becomes doomed]")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path, dpi=110)
    print(f"Saved {path}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    dino = DinoEncoder(device=DEVICE)
    wm = load_wm(args.wm_path, DEVICE)
    wm_state = WMState(dino, wm, DEVICE)
    actor = load_actor(f"{args.prefix}_actor.pt", wm.total_dim, DEVICE, window=1)
    critic = load_critic(f"{args.prefix}_critic.pt", wm.total_dim, DEVICE, window=1)
    margin = Margin(latent_size=wm.total_dim, hidden_size=args.margin_hidden, bound=args.margin_bound)
    margin.load_state_dict(torch.load(args.margin, weights_only=True, map_location=DEVICE))
    margin.to(DEVICE).eval()
    cand = torch.linspace(-A_MAX, A_MAX, args.n_samples, device=DEVICE).unsqueeze(-1)
    acts_np = cand[:, 0].cpu().numpy()

    env = make_env(args, args.data_dir)
    for key, val in env_config(env).items():
        setattr(args, key, val)
    steps = steps_for(args.episode_sec, env.delta_time)
    dt = env.delta_time

    print("Sampling start states inside the true viable set (same as safety_filter.py)...")
    true_v = TrueValue(env)
    starts = sample_starts(args.episodes, rng, args.start_margin, true_v)

    print("Loading token bank...", flush=True)
    policies = available_policies(args.data_dir)
    bank = Bank(args.tokens_dir, policies)
    cov = Coverage(args.data_dir, policies, args.cov_dtheta, args.cov_domega)
    floor = cov.floor(2000, np.random.default_rng(args.seed))

    logs, imag, sens = [], [], []
    for i, s in enumerate(starts):
        log, hists, prevs, sts = run_episode(s, env, wm_state, actor, critic, margin, cand, true_v, steps)
        log["cov"] = cov.count(log["theta"], log["omega"])
        imag.append(imagine(wm, actor, margin, hists, prevs, sts, args.horizon, bank, args.batch))
        sens.append(action_sensitivity(wm, bank, hists, prevs, sts, np.stack([log["theta"], log["omega"]], 1),
                                       env, args.horizon, args.batch))
        logs.append(log)
        print(f"  episode {i:3d}: {'FAILED' if log['failed'] else 'safe  '} after {len(log['a']) * dt:.2f} s",
              flush=True)

    rows, ep_rows = analyse(logs, imag, acts_np, dt, args.horizon)
    s = summarize(rows, ep_rows, floor, args.horizon)

    print(f"\npi_safe alone: {s['safety_rate']:.0%} safe over {s['episodes']} episodes ({s['steps']} steps)")
    print("\n1. Is the critic right on the policy's OWN states? (dataset states: 92% sign agreement, 2.0% dangerous)")
    print(f"   sign agreement {s['V_sign_agreement_closed_loop']:.1%}, unsafe-called-safe "
          f"{s['unsafe_called_safe_closed_loop']:.1%}, safe-called-unsafe {s['safe_called_unsafe_closed_loop']:.1%}")
    if s["V_pos_while_doomed"] is not None:
        print(f"   when truly doomed, learned V still >= 0 on {s['V_pos_while_doomed']:.1%} of steps")
    print(f"   Q ranks actions like the truth? mean Spearman(Q(w,·), V_gt(next)) = {s['q_vs_true_rank_corr']:+.2f}")
    print("\n2. Does the actor maximize Q?")
    print(f"   max_grid Q - Q(w, π_safe): mean {s['actor_gap_mean']:.3f}, p90 {s['actor_gap_p90']:.3f}")
    print("\n3. Is the world model right on these states?")
    for h in sorted({1, args.horizon // 2, args.horizon}):
        print(f"   imagined θ error at +{h} steps ({h * dt:.2f} s): {s[f'imagined_theta_err_h{h}']:.3f} rad")
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"
    print(f"   imagination predicts a real failure within {args.horizon} steps: recall "
          f"{pct(s['imagination_recall'])}, false alarms {pct(s['imagination_false_alarm'])}")
    print(f"   dataset states within ±{args.cov_dtheta} rad, ±{args.cov_domega} rad/s: closed-loop median "
          f"{s['coverage_closed_loop_median']:.0f} vs dataset median {s['coverage_dataset_median']:.0f}; "
          f"{s['frac_steps_uncovered']:.0%} of steps have none, {s['frac_steps_below_dataset_p5']:.0%} below dataset p5")
    print(f"   V sign agreement on covered steps {pct(s['V_sign_agreement_covered'])}, "
          f"uncovered steps {pct(s['V_sign_agreement_uncovered'])}")
    print(f"\n4. Fatal step (last viable state before doom), {s['fatal_steps_found']} episodes: blame {s['blame_counts']}")
    print(f"   {'ep':>3} {'t':>5} {'θ':>6} {'ω':>6} | {'a_π':>6} {'a_Qmax':>6} {'a_true':>6} | "
          f"{'Q(π)':>6} {'Qmax':>6} | {'Vgt→π':>6} {'Vgt→Qmax':>8} | {'min l_im':>8} | blame")
    for e in ep_rows:
        if "blame" in e:
            print(f"   {e['episode']:3d} {e['fatal_t']:5.2f} {e['theta']:+6.2f} {e['omega']:+6.2f} | "
                  f"{e['a_actor']:+6.1f} {e['a_qbest']:+6.1f} {e['a_truebest']:+6.1f} | "
                  f"{e['Q_actor']:+6.2f} {e['Q_qbest']:+6.2f} | {e['true_next_V_actor']:+6.3f} "
                  f"{e['true_next_V_qbest']:+8.3f} | {e['imagined_min_l']:+8.2f} | {e['blame']}")

    si = np.concatenate([x[0] for x in sens])
    sr = np.concatenate([x[1] for x in sens])
    om_all = np.concatenate([l["omega"] for l in logs])
    a_all = np.concatenate([l["a"] for l in logs])
    best_all = np.concatenate([acts_np[np.argmax(l["tv_grid"], 1)] for l in logs])
    qbest_all = np.concatenate([acts_np[np.argmax(l["q_grid"], 1)] for l in logs])
    moving = np.abs(om_all) > 0.2
    s["action_effect_real_mean"] = float(sr.mean())
    s["action_effect_imagined_mean"] = float(si.mean())
    s["action_effect_ratio"] = float(si.mean() / sr.mean())
    s["action_effect_sign_agreement"] = float(np.mean(np.sign(si) == np.sign(sr)))
    s["frac_push_with_velocity_actor"] = float(np.mean(np.sign(a_all[moving]) == np.sign(om_all[moving])))
    s["frac_push_with_velocity_Qmax"] = float(np.mean(np.sign(qbest_all[moving]) == np.sign(om_all[moving])))
    s["frac_push_with_velocity_truebest"] = float(np.mean(np.sign(best_all[moving]) == np.sign(om_all[moving])))
    print(f"\n5. Does imagination respond to torque? theta(+{A_MAX:.0f}) - theta(-{A_MAX:.0f}) after {args.horizon} steps")
    print(f"   real {s['action_effect_real_mean']:+.3f} rad, imagined {s['action_effect_imagined_mean']:+.3f} rad "
          f"(ratio {s['action_effect_ratio']:.2f}), same sign on {s['action_effect_sign_agreement']:.0%} of states")
    print(f"   steps with |ω| > 0.2 where the action pushes WITH the velocity: π_safe "
          f"{s['frac_push_with_velocity_actor']:.0%}, argmax Q {s['frac_push_with_velocity_Qmax']:.0%}, "
          f"true best {s['frac_push_with_velocity_truebest']:.0%}")

    if args.run_name:
        os.makedirs("data/runs", exist_ok=True)
        path = f"data/runs/diag_{args.run_name}.json"
        with open(path, "w") as f:
            json.dump({"config": vars(args), "summary": s, "episodes": ep_rows}, f, indent=1)
        print(f"\nMetrics written to {path}")
    if args.plot:
        plot(logs, imag, acts_np, args.plot, dt, args.horizon)


if __name__ == "__main__":
    main()
