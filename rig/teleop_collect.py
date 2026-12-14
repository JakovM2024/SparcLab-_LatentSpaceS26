"""Collect real pendulum episodes by teleoperation with a gamepad (Logitech F310/F710 in "X" mode).
Runs on the GPU machine, with the gamepad plugged into it. Same output format as collect_real.py
(data/real/raw/<session>/epXXXX_teleop.npz), so merge_real.py turns it into teleop_policy.npz.

One camera frame = one control step (dt = 1/fps). Every frame: read the stick, send u, record.
u is the lab's pre-deadband duty in [-1, 1]; the RECORDED action is exactly the u that was sent.

theta comes from the motor ENCODER (the IMU angle drifts and is wrong even at rest on this rig).
Zero reference = the rod HANGING STILL (gravity makes it repeatable to ~1 count; holding it upright
by hand is off by a degree or two each session):
    theta = wrap(enc_sign * (counts - counts_hanging) * 2 pi / counts_per_rev + pi)   -> 0 at upright
measured 500 counts per pendulum turn. Press BACK with the rod hanging still; nothing moves until you do.
End-of-session check: on quit you are asked to let it hang still and press BACK again. The error
(counts off from the start) is saved in <session>/check.json; merge_real.py skips sessions that fail
(more than --check-tol counts, i.e. the encoder slipped). The IMU angle is still logged, not used.

Controls (X mode):
  RB (hold)     dead-man switch: motor only gets commands while held; released -> u = 0
  left stick X  u = sign(stick) * |stick|^expo * --u-max   (expo > 1: finer control near center)
  Y             toggle PD assist: u = PD + stick * u_max (helps hold the rod near upright)
  BACK          zero theta: let the rod HANG STILL, then press (also used for the end-of-session check)
  A             start an episode (recording)
  B             end and SAVE the episode
  X             end and DISCARD the episode
  Start         quit
An episode also ends (and is saved) when |theta| >= --theta-stop or after --max-sec.

Safety, on top of motor_node's watchdog: u = 0 when RB is released, past --theta-max, when the angle
data is stale or the gamepad disconnects; Ctrl+C / Start send u = 0.

    python3 rig/teleop_collect.py --test-pad          # check buttons/axes, no ROS, no camera
    python3 rig/teleop_collect.py --dry-run           # everything except moving the motor
    python3 rig/teleop_collect.py                     # live
"""
import argparse
import json
import os
import threading
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # no window needed (works over SSH)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from collections import deque

import numpy as np
import pygame

# X-mode (xpad) layout on Linux
BTN = {"A": 0, "B": 1, "X": 2, "Y": 3, "LB": 4, "RB": 5, "BACK": 6, "START": 7}
AXIS_STEER = 0          # left stick horizontal


class Pad:
    def __init__(self, deadzone=0.05):
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise SystemExit("no gamepad found: plug it into the GPU machine (switch on the back to X)")
        self.js = pygame.joystick.Joystick(0)
        self.js.init()
        self.deadzone = deadzone
        self.prev = {}
        print(f"[pad] {self.js.get_name()}: {self.js.get_numaxes()} axes, {self.js.get_numbuttons()} buttons")

    def read(self):
        """Returns (stick in [-1, 1], held buttons set, newly pressed buttons set, connected)."""
        pygame.event.pump()
        if pygame.joystick.get_count() == 0:
            return 0.0, set(), set(), False
        x = self.js.get_axis(AXIS_STEER)
        x = 0.0 if abs(x) < self.deadzone else float(np.clip(x, -1, 1))
        held = {k for k, i in BTN.items() if i < self.js.get_numbuttons() and self.js.get_button(i)}
        pressed = {k for k in held if not self.prev.get(k)}
        self.prev = {k: (k in held) for k in BTN}
        return x, held, pressed, True


def test_pad():
    pad = Pad()
    print("move the left stick and press buttons; Ctrl+C to stop")
    try:
        while True:
            x, held, pressed, ok = pad.read()
            if pressed:
                print(f"pressed {sorted(pressed)}")
            print(f"\rstick {x:+.2f}  held {sorted(held)}          ", end="", flush=True)
            time.sleep(0.03)
    except KeyboardInterrupt:
        print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-pad", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="record, but always send u = 0")
    p.add_argument("--out-dir", default="data/real/raw")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--cam-size", type=int, default=256)
    p.add_argument("--roi", type=int, nargs=3, default=None, metavar=("X", "Y", "SIZE"))
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--exposure-us", type=int, default=3000)
    p.add_argument("--iso", type=int, default=800)
    p.add_argument("--u-max", type=float, default=1.0)
    p.add_argument("--expo", type=float, default=2.0,
                   help="stick curve: u = sign(s)|s|^expo * u_max (1 = linear, 2 = half stick -> 25%%, 3 = 12.5%%)")
    p.add_argument("--kp", type=float, default=5.1, help="PD assist: u = -(kp theta + kd omega)")
    p.add_argument("--kd", type=float, default=0.536)
    p.add_argument("--assist", action="store_true", help="start with PD assist on (Y toggles)")
    p.add_argument("--theta-stop", type=float, default=0.6, help="episode ends here [rad]")
    p.add_argument("--theta-max", type=float, default=1.2, help="always coast past this [rad]")
    p.add_argument("--max-sec", type=float, default=15.0)
    p.add_argument("--stale-ms", type=float, default=30.0)
    p.add_argument("--counts-per-rev", type=float, default=500.0, help="encoder counts per pendulum turn")
    p.add_argument("--enc-sign", type=float, default=-1.0,
                   help="rig constant: -1 makes positive u -> theta up (sim convention), checked 2026-12-14")
    p.add_argument("--check-tol", type=float, default=3.0, help="end check: max |error| in counts")
    a = p.parse_args()

    if a.test_pad:
        return test_pad()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from me130_interfaces.msg import EncoderState, MotorCommand, PendulumAngle
    from oak import OakCamera

    class RigIO(Node):
        def __init__(self):
            super().__init__("teleop_collector")
            self.lock = threading.Lock()
            self.angle, self.recording = None, False
            self.enc_hist = deque(maxlen=12)      # last ~60 ms of (t, counts) for omega
            self.angle_log, self.enc_log = [], []
            self.create_subscription(PendulumAngle, "/pendulum/angle", self._on_angle, qos_profile_sensor_data)
            self.create_subscription(EncoderState, "/encoder/state", self._on_enc, qos_profile_sensor_data)
            self.pub = self.create_publisher(MotorCommand, "/motor/command", 10)

        def _on_angle(self, m):
            t = time.monotonic()
            with self.lock:
                self.angle = (t, m.theta_rad, m.theta_dot_rad_s)
                if self.recording:
                    self.angle_log.append((t, m.theta_rad, m.theta_dot_rad_s))

        def _on_enc(self, m):
            t = time.monotonic()
            with self.lock:
                self.enc_hist.append((t, float(m.counts)))
                if self.recording:
                    self.enc_log.append((t, float(m.counts), m.counts_per_sec))

        def latest_angle(self):
            with self.lock:
                return self.angle

        def latest_encoder(self):
            """(t_recv, counts, counts_per_s) from a least-squares slope over the last ~60 ms."""
            with self.lock:
                h = np.array(self.enc_hist)
            if len(h) < 3:
                return None
            tt = h[:, 0] - h[-1, 0]
            slope = np.polyfit(tt, h[:, 1], 1)[0] if np.ptp(tt) > 0 else 0.0
            return h[-1, 0], h[-1, 1], slope

        def start_logs(self):
            with self.lock:
                self.angle_log, self.enc_log, self.recording = [], [], True

        def stop_logs(self):
            with self.lock:
                self.recording = False
                return (np.array(self.angle_log, np.float64).reshape(-1, 3),
                        np.array(self.enc_log, np.float64).reshape(-1, 3))

        def send(self, u, mode):
            m = MotorCommand()
            m.header.stamp = self.get_clock().now().to_msg()
            m.u, m.mode = float(u), mode
            self.pub.publish(m)

    pad = Pad()
    session = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(a.out_dir, session)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(a), "mode": "teleop"}, f, indent=2)

    rclpy.init()
    io = RigIO()
    threading.Thread(target=rclpy.spin, args=(io,), daemon=True).start()
    cam = OakCamera(fps=a.fps, cam_size=a.cam_size, out_size=a.img_size, roi=a.roi,
                    exposure_us=a.exposure_us, iso=a.iso)

    max_steps = int(round(a.max_sec * a.fps))
    stale = a.stale_ms / 1e3
    assist = a.assist
    enc_hang = None            # encoder counts with the rod hanging still (theta = pi)
    k_rad = a.enc_sign * 2 * np.pi / a.counts_per_rev
    ep, ep_idx, saved, discarded, last_seq = None, 0, 0, 0, None
    print(f"[teleop] session {out_dir}  {'DRY RUN' if a.dry_run else 'LIVE'}  assist {'ON' if assist else 'OFF'}")
    print("[teleop] hold RB to drive, left stick = u, A start, B save, X discard, Y assist, Start quit")
    print("[teleop] FIRST: let the rod HANG STILL, press BACK to zero theta")

    def end_check():
        """Rod hanging still again: how far is the encoder from the start-of-session zero?"""
        print("\n[teleop] END CHECK: motor off. Let the rod HANG STILL and press BACK "
              "(Ctrl+C to skip)")
        while True:
            io.send(0.0, "coast")
            _, _, pressed, _ = pad.read()
            enc = io.latest_encoder()
            if enc is not None:
                err = (enc[1] - enc_hang + a.counts_per_rev / 2) % a.counts_per_rev - a.counts_per_rev / 2
                print(f"\r[teleop] counts {enc[1]:.0f}  off from start {err:+.0f}   ", end="", flush=True)
                if "BACK" in pressed and abs(enc[2]) <= 2.0:
                    ok = bool(abs(err) <= a.check_tol)
                    with open(os.path.join(out_dir, "check.json"), "w") as f:
                        json.dump({"error_counts": float(err), "error_rad": float(err * abs(k_rad)),
                                   "tol_counts": a.check_tol, "ok": ok, "episodes_saved": saved}, f, indent=2)
                    print(f"\n[teleop] end check: {err:+.0f} counts ({np.degrees(err * abs(k_rad)):+.1f} deg) -> "
                          f"{'OK' if ok else 'FAILED: encoder slipped, merge_real will skip this session'}")
                    return
            time.sleep(0.03)

    def end_episode(keep, why, img, t, seq, theta, omega):
        nonlocal ep, ep_idx, saved, discarded
        angle_log, enc_log = io.stop_logs()
        ep["obs"].append(img); ep["t"].append(t); ep["seq"].append(seq)
        ep["theta"].append(theta); ep["omega"].append(omega)
        T = len(ep["actions"])
        if not keep or ep["bad"] or T == 0:
            discarded += 1
            print(f"\n[teleop] episode {ep_idx} DISCARDED ({ep['bad'] or why or 'empty'})")
        else:
            np.savez_compressed(
                os.path.join(out_dir, f"ep{ep_idx:04d}_teleop.npz"),
                obs=np.array(ep["obs"], np.uint8), frame_t=np.array(ep["t"]), frame_seq=np.array(ep["seq"]),
                theta_live=np.array(ep["theta"], np.float32), omega_live=np.array(ep["omega"], np.float32),
                actions=np.array(ep["actions"], np.float32).reshape(-1, 1),
                stick=np.array(ep["stick"], np.float32), enabled=np.array(ep["enabled"], bool),
                assist=np.array(ep["assist"], bool), angle_log=angle_log, enc_log=enc_log,
                policy="teleop", fps=a.fps, u_max=a.u_max, dry_run=a.dry_run,
                enc_hang=enc_hang, counts_per_rev=a.counts_per_rev, enc_sign=a.enc_sign,
                theta_source="encoder", zero_mode="hanging")
            saved += 1
            print(f"\n[teleop] episode {ep_idx} saved ({why}): {T} steps, final |theta| {abs(theta):.2f}")
        ep_idx += 1
        ep = None

    try:
        while True:
            img, t, seq = cam.get()
            dropped = last_seq is not None and seq != last_seq + 1
            last_seq = seq
            stick, held, pressed, connected = pad.read()

            if "START" in pressed:
                if ep is not None:
                    end_episode(True, "quit", img, t, seq, np.nan, np.nan)
                break
            if "Y" in pressed:
                assist = not assist
                print(f"\n[teleop] PD assist {'ON' if assist else 'OFF'}")

            enc = io.latest_encoder()
            if enc is None or time.monotonic() - enc[0] > stale or not connected:
                io.send(0.0, "coast")
                if ep is not None:
                    ep["bad"] = "encoder data stale" if connected else "gamepad disconnected"
                    end_episode(False, "", img, t, seq, np.nan, np.nan)
                continue
            if "BACK" in pressed and ep is None:
                if abs(enc[2]) > 2.0:
                    print(f"\n[teleop] rod is still moving ({enc[2]:.0f} counts/s): let it settle, press BACK again")
                else:
                    if enc_hang is not None:
                        print(f"\n[teleop] re-zeroed: hanging moved by {enc[1] - enc_hang:+.0f} counts")
                    enc_hang = enc[1]
                    with open(os.path.join(out_dir, "zero.json"), "w") as f:
                        json.dump({"enc_hang": enc_hang, "counts_per_rev": a.counts_per_rev,
                                   "enc_sign": a.enc_sign, "time": time.time()}, f, indent=2)
                    print(f"\n[teleop] theta zeroed (hanging = {enc_hang:.0f} counts)")
            if enc_hang is None:
                io.send(0.0, "coast")
                print(f"\r[teleop] not zeroed: let the rod hang still, press BACK   counts {enc[1]:.0f}   ",
                      end="", flush=True)
                continue
            theta = (enc[1] - enc_hang) * k_rad + np.pi
            theta = (theta + np.pi) % (2 * np.pi) - np.pi          # wrap to [-pi, pi)
            omega = enc[2] * k_rad

            enabled = "RB" in held and abs(theta) <= a.theta_max and not a.dry_run
            u = np.sign(stick) * abs(stick) ** a.expo * a.u_max
            if assist:
                u += -(a.kp * theta + a.kd * omega)
            u = float(np.clip(u, -a.u_max, a.u_max)) if enabled else 0.0

            if ep is None and "A" in pressed:
                ep = dict(obs=[], t=[], seq=[], theta=[], omega=[], actions=[], stick=[], enabled=[],
                          assist=[], bad=None)
                io.start_logs()
                print(f"\n[teleop] episode {ep_idx} recording")
            if ep is not None:
                if dropped:
                    ep["bad"] = "camera dropped a frame"
                step = len(ep["actions"])
                if "X" in pressed:
                    end_episode(False, "discarded by you", img, t, seq, theta, omega)
                elif "B" in pressed:
                    end_episode(True, "B pressed", img, t, seq, theta, omega)
                elif abs(theta) >= a.theta_stop:
                    end_episode(True, "fell past theta-stop", img, t, seq, theta, omega)
                    u = 0.0
                elif step >= max_steps:
                    end_episode(True, "max length", img, t, seq, theta, omega)
                else:
                    ep["obs"].append(img); ep["t"].append(t); ep["seq"].append(seq)
                    ep["theta"].append(theta); ep["omega"].append(omega); ep["actions"].append(u)
                    ep["stick"].append(stick); ep["enabled"].append(enabled); ep["assist"].append(assist)

            io.send(u, "teleop" if enabled else "coast")
            rec = f"REC {len(ep['actions']):4d}" if ep is not None else "idle    "
            print(f"\r[teleop] {rec}  theta {theta:+.2f}  u {u:+.2f}  RB {'on ' if enabled else 'off'}  "
                  f"assist {'on ' if assist else 'off'}  saved {saved}", end="", flush=True)
    except KeyboardInterrupt:
        print("\n[teleop] stopped by user")
    finally:
        for _ in range(5):
            io.send(0.0, "coast")
            time.sleep(0.01)
        if enc_hang is not None:
            try:
                end_check()
            except KeyboardInterrupt:
                print("\n[teleop] end check skipped -> session marked unchecked")
        cam.close()
        io.destroy_node()
        rclpy.shutdown()
        pygame.quit()
        print(f"\n[teleop] saved {saved}, discarded {discarded} -> {out_dir}")


if __name__ == "__main__":
    main()
