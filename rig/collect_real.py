"""Collect real pendulum episodes on the OAK-1 rig. Runs on the GPU machine.

One camera frame = one control step (dt = 1/fps). For every frame the loop reads the latest
/pendulum/angle from the Pi, picks u for the current phase, and publishes /motor/command.
u is the lab's pre-deadband duty in [-1, 1]; motor_node adds the deadband and motor sign.

Episode cycle (you only lift the pendulum back up when it has fallen):
  WAIT     u = 0. Hold the rod upright and still -> after --settle-sec it starts.
  PD_HOLD  lab PD balances for --hold-sec (not recorded).
  KICK     random constant u for 0..--kick-frames frames (not recorded): random start state,
           like the sim's random (theta0, omega0).
  REC      the episode's policy for up to --episode-sec, or until |theta| >= --theta-stop.
           Saves T+1 frames and T actions, same indexing as data_collectionINVP.py.
  then back to WAIT (if the rod is still up, the next episode starts by itself).

Safety (on top of motor_node's watchdog and max_duty): u = 0 whenever |theta| > --theta-max,
the angle data is older than --stale-ms, or the camera drops frames. Ctrl+C sends u = 0.

    source /opt/ros/jazzy/setup.bash && source ~/rig_ws/install/setup.bash && source ~/rigenv/bin/activate
    python3 rig/collect_real.py --dry-run                      # everything except moving the motor
    python3 rig/collect_real.py --policies pd --episodes 5     # first real test, hand near the rod
    python3 rig/collect_real.py --episodes 100                 # cycles through all policies
"""
import argparse
import json
import os
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from me130_interfaces.msg import EncoderState, MotorCommand, PendulumAngle

from oak import OakCamera

POLICIES = ["pd", "noisy_pd", "random", "pd_then_random", "passive"]


class RigIO(Node):
    """ROS side: latest angle/encoder (timestamped with the GPU machine's monotonic clock on arrival)
    plus a log of every message while an episode is recording."""

    def __init__(self):
        super().__init__("collector_node")
        self.lock = threading.Lock()
        self.angle = None          # (t_recv, theta, omega)
        self.recording = False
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
            if self.recording:
                self.enc_log.append((t, float(m.counts), m.counts_per_sec))

    def latest_angle(self):
        with self.lock:
            return self.angle

    def start_logs(self):
        with self.lock:
            self.angle_log, self.enc_log, self.recording = [], [], True

    def stop_logs(self):
        with self.lock:
            self.recording = False
            return np.array(self.angle_log, np.float64).reshape(-1, 3), np.array(self.enc_log, np.float64).reshape(-1, 3)

    def send(self, u, mode="collect"):
        m = MotorCommand()
        m.header.stamp = self.get_clock().now().to_msg()
        m.u = float(u)
        m.mode = mode
        self.pub.publish(m)


def policy_u(name, theta, omega, rng, step, switch_step, a):
    pd = -(a.kp * theta + a.kd * omega)
    if name == "pd":
        u = pd
    elif name == "noisy_pd":
        u = pd + rng.normal(0, a.noise_frac * a.u_max)
    elif name == "random":
        u = rng.uniform(-a.u_max, a.u_max)
    elif name == "pd_then_random":
        u = pd if step < switch_step else rng.uniform(-a.u_max, a.u_max)
    elif name == "passive":
        u = rng.uniform(-a.passive_frac * a.u_max, a.passive_frac * a.u_max)
    else:
        raise ValueError(name)
    return float(np.clip(u, -a.u_max, a.u_max))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    p.add_argument("--episodes", type=int, default=10, help="total episodes, cycling through --policies")
    p.add_argument("--out-dir", default="data/real/raw")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="compute and record, but always send u = 0")
    # timing / camera
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--cam-size", type=int, default=256)
    p.add_argument("--roi", type=int, nargs=3, default=None, metavar=("X", "Y", "SIZE"))
    p.add_argument("--img-size", type=int, default=256, help="saved image size (DINO input)")
    p.add_argument("--exposure-us", type=int, default=3000)
    p.add_argument("--iso", type=int, default=800)
    p.add_argument("--focus", type=int, default=None)
    # control (duty units, lab convention: u = -(kp theta + kd omega))
    p.add_argument("--kp", type=float, default=5.1)
    p.add_argument("--kd", type=float, default=0.536)
    p.add_argument("--u-max", type=float, default=1.0)
    p.add_argument("--noise-frac", type=float, default=0.3, help="noisy_pd noise std / u_max (sim: 3/10)")
    p.add_argument("--passive-frac", type=float, default=0.2, help="passive |u| bound / u_max (sim: 2/10)")
    # episode structure
    p.add_argument("--episode-sec", type=float, default=4.0)
    p.add_argument("--theta-stop", type=float, default=0.6, help="end the episode here [rad]")
    p.add_argument("--theta-max", type=float, default=1.2, help="always coast past this [rad]")
    p.add_argument("--arm-deg", type=float, default=5.0, help="WAIT: |theta| below this to start")
    p.add_argument("--settle-sec", type=float, default=0.3)
    p.add_argument("--hold-sec", type=float, default=1.0)
    p.add_argument("--kick-frames", type=int, default=8)
    p.add_argument("--stale-ms", type=float, default=30.0)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    session = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(a.out_dir, session)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    rclpy.init()
    io = RigIO()
    spin = threading.Thread(target=rclpy.spin, args=(io,), daemon=True)
    spin.start()

    cam = OakCamera(fps=a.fps, cam_size=a.cam_size, out_size=a.img_size,
                    roi=a.roi, exposure_us=a.exposure_us, iso=a.iso, focus=a.focus)

    horizon = int(round(a.episode_sec * a.fps))
    settle_n, hold_n = int(round(a.settle_sec * a.fps)), int(round(a.hold_sec * a.fps))
    arm = np.deg2rad(a.arm_deg)
    stale = a.stale_ms / 1e3

    state, n = "WAIT", 0
    ep_idx, saved, discarded = 0, 0, 0
    last_seq = None
    ep = None
    print(f"[collect] session {out_dir}  horizon {horizon} frames  {'DRY RUN' if a.dry_run else 'LIVE'}")
    print("[collect] hold the rod upright and still to start")

    def finish_episode(final_img, final_t, final_seq, theta, omega):
        nonlocal saved, discarded, ep_idx
        angle_log, enc_log = io.stop_logs()
        ep["obs"].append(final_img); ep["t"].append(final_t); ep["seq"].append(final_seq)
        ep["theta"].append(theta); ep["omega"].append(omega)
        name = ep["policy"]
        T = len(ep["actions"])
        if ep["bad"] or T == 0:
            discarded += 1
            print(f"[collect] episode {ep_idx} ({name}) DISCARDED: {ep['bad'] or 'empty'}")
        else:
            path = os.path.join(out_dir, f"ep{ep_idx:04d}_{name}.npz")
            np.savez_compressed(
                path, obs=np.array(ep["obs"], np.uint8), frame_t=np.array(ep["t"]), frame_seq=np.array(ep["seq"]),
                theta_live=np.array(ep["theta"], np.float32), omega_live=np.array(ep["omega"], np.float32),
                actions=np.array(ep["actions"], np.float32).reshape(-1, 1), angle_log=angle_log, enc_log=enc_log,
                policy=name, fps=a.fps, u_max=a.u_max, dry_run=a.dry_run)
            saved += 1
            print(f"[collect] episode {ep_idx} ({name}) saved: {T} steps, final |theta| {abs(theta):.2f}")
        ep_idx += 1

    try:
        while saved + discarded < a.episodes:
            img, t, seq = cam.get()
            dropped = last_seq is not None and seq != last_seq + 1
            last_seq = seq

            ang = io.latest_angle()
            if ang is None or time.monotonic() - ang[0] > stale:
                io.send(0.0, "coast")
                if state == "REC":
                    ep["bad"] = "angle data stale"
                    finish_episode(img, t, seq, np.nan, np.nan)
                state, n = "WAIT", 0
                continue
            _, theta, omega = ang

            if state == "REC" and dropped:
                ep["bad"] = "camera dropped a frame"

            u = 0.0
            if abs(theta) > a.theta_max:
                if state == "REC":
                    finish_episode(img, t, seq, theta, omega)
                state, n = "WAIT", 0
            elif state == "WAIT":
                n = n + 1 if (abs(theta) < arm and abs(omega) < 0.5) else 0
                if n >= settle_n:
                    state, n = "PD_HOLD", 0
            elif state == "PD_HOLD":
                u = float(np.clip(-(a.kp * theta + a.kd * omega), -a.u_max, a.u_max))
                n += 1
                if abs(theta) >= a.theta_stop:
                    state, n = "WAIT", 0
                elif n >= hold_n:
                    kick_n = int(rng.integers(0, a.kick_frames + 1))
                    kick_u = float(rng.uniform(-a.u_max, a.u_max))
                    state, n = "KICK", 0
            elif state == "KICK":
                if n < kick_n:
                    u, n = kick_u, n + 1
                else:
                    name = a.policies[ep_idx % len(a.policies)]
                    ep = dict(policy=name, switch=int(rng.integers(0, horizon)), obs=[], t=[], seq=[],
                              theta=[], omega=[], actions=[], bad=None)
                    io.start_logs()
                    state = "REC"
            if state == "REC":
                step = len(ep["actions"])
                if step >= horizon or abs(theta) >= a.theta_stop:
                    finish_episode(img, t, seq, theta, omega)
                    # still near upright (e.g. a pd episode): catch it with PD instead of letting it fall
                    if abs(theta) < 0.2:
                        state, n = "PD_HOLD", 0
                        u = float(np.clip(-(a.kp * theta + a.kd * omega), -a.u_max, a.u_max))
                    else:
                        state, n, u = "WAIT", 0, 0.0
                else:
                    u = policy_u(ep["policy"], theta, omega, rng, step, ep["switch"], a)
                    ep["obs"].append(img); ep["t"].append(t); ep["seq"].append(seq)
                    ep["theta"].append(theta); ep["omega"].append(omega); ep["actions"].append(u)

            io.send(0.0 if a.dry_run else u, "coast" if a.dry_run else "collect")
    except KeyboardInterrupt:
        print("\n[collect] stopped by user")
    finally:
        for _ in range(5):
            io.send(0.0, "coast")
            time.sleep(0.01)
        cam.close()
        io.destroy_node()
        rclpy.shutdown()
        print(f"[collect] saved {saved}, discarded {discarded} -> {out_dir}")


if __name__ == "__main__":
    main()
