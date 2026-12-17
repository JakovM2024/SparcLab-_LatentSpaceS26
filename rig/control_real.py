"""Control the real pendulum with the trained models: the LatentCBF safety filter on the rig.
Runs on the GPU machine (camera + gamepad plugged in, Pi running collect.launch.py).

Every camera frame (dt = 1/30 s):
  frame -> DINO tokens -> world model (3-frame history + last 2 actions + encoder theta/omega)
        -> z  ->  margin l(z), pi_safe(z), Q(z, a)  ->  filter(nominal action)  ->  /motor/command
This is exactly the state the models were trained on (same camera settings, same encoder theta with
the hanging zero and enc_sign -1, actions in sim units = duty * 10, see rig/merge_real.py).

Nominal action (what you or a simple controller want):
  --nominal teleop   left stick (same expo curve as teleop_collect.py)
  --nominal pd       u = -(kp theta + kd omega)
  --nominal zero     u = 0 (the filter alone has to keep the rod up)

Filter (--filter; Y toggles between it and monitor):
  monitor  computes everything and logs it, but SENDS THE NOMINAL ACTION   <- start here (ROADMAP ladder step 1)
  cbf      LatentCBF: among candidates (even grid, nominal, pi_safe) keep a with
               Q(z,a) - eps >= alpha (Q(z,pi_safe(z)) - eps)
           and send the one closest to the nominal; none -> pi_safe. Same rule as safety_filter.py.
  lr       least-restrictive: nominal if Q(z, a_nom) >= eps, else pi_safe(z)
  safe     always pi_safe(z)

Controls: RB (hold) dead-man switch: no motion without it, in every mode
          left stick  nominal (teleop)       Y  toggle filter <-> monitor
          BACK        zero theta with the rod HANGING STILL (required before anything moves)
          Start       quit (saves the log)
Hard stops (independent of the models): u = 0 without RB, past --theta-max, when encoder data is stale;
motor_node's 0.2 s watchdog stops the motor if this script dies.

Log: data/real/deploy/<time>.npz, one row per frame (theta, omega, l, V, nominal, pi_safe, sent, latency, ...).

    source /opt/ros/jazzy/setup.bash && source ~/rig_ws/install/setup.bash && export ROS_DOMAIN_ID=42
    venv/bin/python rig/control_real.py --name real                    # monitor, teleop nominal
    venv/bin/python rig/control_real.py --name real --filter cbf --u-max 0.5
"""
import argparse
import os
import sys
import threading
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))        # repo root: dino_wm, value_function, ...
sys.path.insert(0, HERE)                          # rig/: oak, teleop_collect

import numpy as np
import torch

FILTERS = ["monitor", "cbf", "lr", "safe"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="real", help="models: data/models/{dynamics,margin,value}_<name>*")
    p.add_argument("--margin-hidden", type=int, default=512)
    p.add_argument("--margin-bound", type=float, default=1.0)
    p.add_argument("--filter", choices=FILTERS, default="monitor")
    p.add_argument("--nominal", choices=["teleop", "pd", "zero"], default="teleop")
    p.add_argument("--alpha", type=float, default=0.9, help="CBF decay rate in [0, 1); larger = intervenes later")
    p.add_argument("--eps", type=float, default=0.1, help="slack on the learned zero level set")
    p.add_argument("--n-samples", type=int, default=25, help="evenly spaced candidate actions")
    p.add_argument("--action-scale", type=float, default=10.0, help="model action = duty * this (merge_real.py)")
    p.add_argument("--u-max", type=float, default=1.0, help="duty limit actually sent (lower it for first tests)")
    p.add_argument("--expo", type=float, default=2.0, help="stick curve (teleop nominal)")
    p.add_argument("--kp", type=float, default=5.1, help="pd nominal, duty units")
    p.add_argument("--kd", type=float, default=0.536)
    # rig: must match the data the models were trained on
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--cam-size", type=int, default=256)
    p.add_argument("--roi", type=int, nargs=3, default=None, metavar=("X", "Y", "SIZE"))
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--exposure-us", type=int, default=3000)
    p.add_argument("--iso", type=int, default=800)
    p.add_argument("--counts-per-rev", type=float, default=500.0)
    p.add_argument("--enc-sign", type=float, default=-1.0)
    p.add_argument("--theta-max", type=float, default=1.2, help="always coast past this [rad]")
    p.add_argument("--stale-ms", type=float, default=30.0)
    p.add_argument("--log-dir", default="data/real/deploy")
    p.add_argument("--save-frames", action="store_true", help="also log the camera frames (~6 MB/s of RAM)")
    return p.parse_args()


@torch.no_grad()
def choose_action(kind, z, a_nom, actor, critic, cand, eps, alpha):
    """-> (action to apply, pi_safe(z), V(z) = Q(z, pi_safe), Q(z, a_nom)), all in model units.
    kind: monitor | cbf | lr | safe. Mirrors safety_filter.filter_action."""
    a_safe = actor(z)                                                    # (1, 1)
    acts = torch.cat([cand, torch.tensor([[a_nom]], device=z.device, dtype=z.dtype), a_safe])
    q = critic.q_min(z.expand(len(acts), -1), acts)
    v, q_nom = q[-1], q[-2]
    if kind == "monitor":
        a = a_nom
    elif kind == "safe":
        a = a_safe.item()
    elif kind == "lr":
        a = a_nom if q_nom.item() >= eps else a_safe.item()
    else:   # cbf
        ok = (q - eps) >= alpha * (v - eps)
        if not ok.any():
            a = a_safe.item()
        else:
            idx = torch.nonzero(ok).squeeze(-1)
            a = acts[idx[torch.argmin((acts[idx, 0] - a_nom).abs())], 0].item()
    return float(a), float(a_safe.item()), float(v.item()), float(q_nom.item())


def main():
    a = parse_args()
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from me130_interfaces.msg import EncoderState, MotorCommand
    from oak import OakCamera
    from teleop_collect import Pad
    from dino_encoder import DinoEncoder
    from dino_wm import load_wm, state_obs, HISTORY_FRAMES
    from latent_encoder import Margin
    from value_function import load_actor, load_critic

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        print("WARNING: no GPU; this will be far too slow for 30 Hz")
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")

    # ---- models
    wm = load_wm(f"data/models/dynamics_{a.name}.pt", dev)
    D = wm.total_dim
    margin = Margin(latent_size=D, hidden_size=a.margin_hidden, bound=a.margin_bound)
    margin.load_state_dict(torch.load(f"data/models/margin_{a.name}.pt", weights_only=True, map_location=dev))
    margin.to(dev).eval()
    actor = load_actor(f"data/models/value_{a.name}_actor.pt", latent_size=D, device=dev)
    critic = load_critic(f"data/models/value_{a.name}_critic.pt", latent_size=D, device=dev)
    dino = DinoEncoder(device=dev)
    A = a.action_scale
    cand = torch.linspace(-A, A, a.n_samples, device=dev).unsqueeze(-1)
    print(f"[control] models '{a.name}': world model state_dim {wm.state_dim}, latent {D}; "
          f"filter {a.filter}, nominal {a.nominal}, alpha {a.alpha}, eps {a.eps}, u_max {a.u_max}")

    def encode(img):   # full precision, as cache_features.py made the training tokens
        return dino.encode_tokens(torch.from_numpy(img[None]).to(dev)).float()           # (1, 256, 384)

    def latent(tok_hist, prev_a, st_hist):
        toks = torch.cat(list(tok_hist)).unsqueeze(0)                                     # (1, 3, 256, 384)
        prev = torch.tensor([list(prev_a)], device=dev, dtype=torch.float32)             # (1, 2)
        st = (torch.tensor([list(st_hist)], device=dev, dtype=torch.float32)[..., :wm.state_dim]
              if wm.state_dim else None)                                                  # (1, 3, S)
        with torch.no_grad(), torch.autocast(**amp):
            z = state_obs(wm, toks, prev, st)
        return z.float()                                                                  # (1, D)

    # warm-up (first CUDA calls are slow)
    dummy = np.zeros((a.img_size, a.img_size, 3), np.uint8)
    for _ in range(3):
        t0 = encode(dummy)
        z0 = latent(deque([t0] * HISTORY_FRAMES), [0.0, 0.0], [[0.0, 0.0]] * HISTORY_FRAMES)
        margin(z0); choose_action("cbf", z0, 0.0, actor, critic, cand, a.eps, a.alpha)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    # ---- rig I/O
    class RigIO(Node):
        def __init__(self):
            super().__init__("control_real")
            self.lock = threading.Lock()
            self.enc_hist = deque(maxlen=12)
            self.create_subscription(EncoderState, "/encoder/state", self._on_enc, qos_profile_sensor_data)
            self.pub = self.create_publisher(MotorCommand, "/motor/command", 10)

        def _on_enc(self, m):
            with self.lock:
                self.enc_hist.append((time.monotonic(), float(m.counts)))

        def latest_encoder(self):
            with self.lock:
                h = np.array(self.enc_hist)
            if len(h) < 3:
                return None
            tt = h[:, 0] - h[-1, 0]
            return h[-1, 0], h[-1, 1], (np.polyfit(tt, h[:, 1], 1)[0] if np.ptp(tt) > 0 else 0.0)

        def send(self, u, mode):
            m = MotorCommand()
            m.header.stamp = self.get_clock().now().to_msg()
            m.u, m.mode = float(u), mode
            self.pub.publish(m)

    pad = Pad()
    rclpy.init()
    io = RigIO()
    threading.Thread(target=rclpy.spin, args=(io,), daemon=True).start()
    cam = OakCamera(fps=a.fps, cam_size=a.cam_size, out_size=a.img_size, roi=a.roi,
                    exposure_us=a.exposure_us, iso=a.iso)

    k_rad = a.enc_sign * 2 * np.pi / a.counts_per_rev
    stale = a.stale_ms / 1e3
    enc_hang = None
    filter_on = a.filter != "monitor"
    tok_hist, st_hist = deque(maxlen=HISTORY_FRAMES), deque(maxlen=HISTORY_FRAMES)
    prev_a = deque([0.0] * (HISTORY_FRAMES - 1), maxlen=HISTORY_FRAMES - 1)
    log = {k: [] for k in ("t", "seq", "theta", "omega", "l", "V", "q_nom", "a_nom", "a_safe", "a_filter",
                           "u_sent", "enabled", "filter_on", "intervened", "latency_ms", "stick")}
    frames = []
    n_late = 0
    os.makedirs(a.log_dir, exist_ok=True)
    log_path = os.path.join(a.log_dir, time.strftime("%Y%m%d_%H%M%S") + f"_{a.filter}_{a.nominal}.npz")
    print("[control] FIRST: let the rod HANG STILL and press BACK. Hold RB to allow motion. "
          f"Y toggles {a.filter if a.filter != 'monitor' else 'cbf'} <-> monitor. Start quits.")

    try:
        while True:
            img, t, seq = cam.get()
            stick, held, pressed, connected = pad.read()
            if "START" in pressed:
                break
            if "Y" in pressed:
                filter_on = not filter_on
                print(f"\n[control] filter {'ON' if filter_on else 'OFF (monitor)'}")

            enc = io.latest_encoder()
            if enc is None or time.monotonic() - enc[0] > stale or not connected:
                io.send(0.0, "coast")
                tok_hist.clear(); st_hist.clear()
                print("\r[control] waiting for encoder / gamepad ...        ", end="", flush=True)
                continue
            if "BACK" in pressed:
                if abs(enc[2]) > 2.0:
                    print(f"\n[control] rod still moving: let it settle, press BACK again")
                else:
                    enc_hang = enc[1]
                    print(f"\n[control] theta zeroed (hanging = {enc_hang:.0f} counts)")
            if enc_hang is None:
                io.send(0.0, "coast")
                print(f"\r[control] not zeroed: let the rod hang still, press BACK   ", end="", flush=True)
                continue
            theta = ((enc[1] - enc_hang) * k_rad + np.pi + np.pi) % (2 * np.pi) - np.pi
            omega = enc[2] * k_rad

            # ---- model state for this frame
            tok_hist.append(encode(img))
            st_hist.append([theta, omega])
            if len(tok_hist) < HISTORY_FRAMES:
                io.send(0.0, "coast")
                prev_a.append(0.0)
                continue
            z = latent(tok_hist, prev_a, st_hist)

            # ---- nominal (model units = duty * A)
            if a.nominal == "teleop":
                u_nom = np.sign(stick) * abs(stick) ** a.expo * a.u_max
            elif a.nominal == "pd":
                u_nom = -(a.kp * theta + a.kd * omega)
            else:
                u_nom = 0.0
            a_nom = float(np.clip(u_nom, -a.u_max, a.u_max)) * A

            kind = (a.filter if a.filter != "monitor" else "cbf") if filter_on else "monitor"
            a_cmd, a_safe, V, q_nom = choose_action(kind, z, a_nom, actor, critic, cand, a.eps, a.alpha)
            a_filter = a_cmd if kind != "monitor" else choose_action(
                a.filter if a.filter != "monitor" else "cbf", z, a_nom, actor, critic, cand, a.eps, a.alpha)[0]
            l = float(margin(z).item())

            enabled = "RB" in held and abs(theta) <= a.theta_max
            u = float(np.clip(a_cmd / A, -a.u_max, a.u_max)) if enabled else 0.0
            io.send(u, ("filter" if filter_on else "teleop") if enabled else "coast")
            prev_a.append(u * A)                        # the action actually applied at this frame
            latency = (time.monotonic() - t) * 1e3
            n_late += latency > 1e3 / a.fps

            intervened = filter_on and abs(a_cmd - a_nom) > 1e-3
            for key, val in (("t", t), ("seq", seq), ("theta", theta), ("omega", omega), ("l", l), ("V", V),
                             ("q_nom", q_nom), ("a_nom", a_nom), ("a_safe", a_safe), ("a_filter", a_filter),
                             ("u_sent", u), ("enabled", enabled), ("filter_on", filter_on),
                             ("intervened", intervened), ("latency_ms", latency), ("stick", stick)):
                log[key].append(val)
            if a.save_frames:
                frames.append(img)
            print(f"\r[control] {'FILTER' if filter_on else 'monitor'}  theta {theta:+.2f}  l {l:+.2f}  V {V:+.2f}  "
                  f"nom {a_nom / A:+.2f} -> sent {u:+.2f} {'INTERVENE' if intervened else '         '}  "
                  f"RB {'on ' if enabled else 'off'}  {latency:4.0f} ms", end="", flush=True)
    except KeyboardInterrupt:
        print("\n[control] stopped by user")
    finally:
        for _ in range(5):
            io.send(0.0, "coast")
            time.sleep(0.01)
        cam.close()
        io.destroy_node()
        rclpy.shutdown()
        if log["t"]:
            out = {k: np.array(v) for k, v in log.items()}
            if frames:
                out["frames"] = np.array(frames, np.uint8)
            np.savez_compressed(log_path, **out, config=str(vars(a)), enc_hang=enc_hang)
            lat = out["latency_ms"]
            print(f"\n[control] {len(lat)} frames logged -> {log_path}")
            print(f"[control] latency capture->command: median {np.median(lat):.1f} ms, "
                  f"95% {np.percentile(lat, 95):.1f} ms, over one frame period: {n_late} frames")


if __name__ == "__main__":
    main()
