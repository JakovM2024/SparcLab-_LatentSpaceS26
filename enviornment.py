import glob
import os
import warnings
from collections import deque
import gymnasium as gym
import numpy as np
import math
from PIL import Image, ImageDraw

IMG_SIZE = 84
POLE_LEN = 55            # pixels
FAIL_ANGLE = 0.4         # |theta| > FAIL_ANGLE is the failure set
MAX_RENDER_ANGLE = 0.62  # past this the tip ball starts leaving the 84px frame

# Timing. dt is the CONTROL period: one camera frame, one action. On hardware it must equal the
# camera frame period, and the whole loop (frame -> encoder -> filter -> command) must fit inside it.
#   default (since 2026-12-02): the OAK-1 rig, dt 1/30 (30 FPS), 10 substeps (physics at 300 Hz).
#     Set action_delay once the rig's latency is measured.
#   legacy 50 Hz: --dt 0.02 --substeps 1. Every dataset/model made before 2026-12-02 used this; datasets
#     without timing metadata are read as 50 Hz (dataset_config), so they still load correctly.
DT = 1 / 30              # control period (s)
PHYSICS_SUBSTEPS = 10    # physics integration steps per control step; torque is held constant across them
ACTION_DELAY = 0         # control steps between choosing an action and the motor applying it


class Environment(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, render_mode="rgb_array", dt=DT, substeps=PHYSICS_SUBSTEPS, action_delay=ACTION_DELAY):
        # Single source of truth for the actuator limit. With |u| <= 10 the pole
        # cannot be held from rest past roughly 0.2 rad, which is what makes the
        # safety problem non-trivial.
        self.action_space = gym.spaces.Box(low=-10, high=10, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8
        )
        self.render_mode = render_mode

        self.gravity = 9.8
        self.mass = 5
        self.pole_length = 1
        self.delta_time = float(dt)
        self.substeps = int(substeps)
        self.action_delay = int(action_delay)
        assert self.delta_time > 0 and self.substeps >= 1 and self.action_delay >= 0
        self.metadata = {**self.metadata, "render_fps": round(1 / self.delta_time)}
        self.damping = 0.1
        self._pending = deque([0.0] * self.action_delay)  # actions chosen but not yet applied
        self.last_applied = 0.0

        self.state = np.zeros(2, dtype=np.float32)

    def render(self):
        img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        draw = ImageDraw.Draw(img)

        cx, cy = IMG_SIZE // 2, IMG_SIZE - 10
        angle = float(self.state[0])
        tip_x = cx + int(POLE_LEN * math.sin(angle))
        tip_y = cy - int(POLE_LEN * math.cos(angle))

        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(180, 180, 180))
        draw.line([cx, cy, tip_x, tip_y], fill=(255, 80, 80), width=10)
        draw.ellipse([tip_x - 10, tip_y - 10, tip_x + 10, tip_y + 10], fill=(255, 80, 80))

        return np.array(img, dtype=np.uint8)

    def _get_obs(self):
        return self.render()

    def _get_info(self):
        theta, omega = self.state
        return {"theta": float(theta), "omega": float(omega), "failed": abs(theta) > FAIL_ANGLE}

    def reset(self, seed=None, options=None):
        """options: {"theta0": float, "omega0": float}. Defaults to upright at rest."""
        super().reset(seed=seed)
        options = options or {}
        self.state = np.array(
            [options.get("theta0", 0.0), options.get("omega0", 0.0)], dtype=np.float32
        )
        self._pending = deque([0.0] * self.action_delay)  # zero torque until the first action arrives
        self.last_applied = 0.0
        return self._get_obs(), self._get_info()

    def step(self, action):
        theta, omega = self.state
        # Actuator saturates here too, so the applied torque never exceeds the bound.
        u = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0],
                          self.action_space.low[0], self.action_space.high[0]))
        if self.action_delay:          # latency: apply the action chosen action_delay steps ago
            self._pending.append(u)
            u = self._pending.popleft()
        self.last_applied = u

        inertia = self.mass * self.pole_length ** 2
        h = self.delta_time / self.substeps
        # Semi-implicit Euler with the torque held constant over the control period (zero-order hold).
        # ground_truth.step_batch is a vectorized copy of this loop; keep the two in sync.
        for _ in range(self.substeps):
            # Convention: positive u is positive torque, so u = -(Kp*theta + Kd*omega) stabilizes.
            angular_acceleration = (self.gravity / self.pole_length) * math.sin(theta) \
                                   + u / inertia \
                                   - (self.damping / inertia) * omega
            omega = omega + angular_acceleration * h
            theta = theta + omega * h
        self.state = np.array([theta, omega], dtype=np.float32)

        info = self._get_info()
        terminated = info["failed"]   # failure flag; data collection keeps rolling past it
        reward = 0.0 if terminated else 0.5
        return self._get_obs(), reward, terminated, False, info


# ---------------------------------------------------------------------------------------------------
# Timing config shared by every script, so data, ground truth and evaluation use the same dt.

TIMING_KEYS = ("dt", "substeps", "action_delay")


def env_config(env):
    return {"dt": env.delta_time, "substeps": env.substeps, "action_delay": env.action_delay}


def dataset_config(data_dir):
    """Timing a dataset was collected with, from its .npz metadata. None if data_dir has no datasets.
    Datasets collected before the timing metadata existed are dt 0.02, 1 substep, no delay."""
    files = sorted(glob.glob(os.path.join(data_dir, "*_policy.npz")))
    if not files:
        return None
    configs = []
    for f in files:
        with np.load(f) as d:
            configs.append({"dt": float(d["dt"]) if "dt" in d else 0.02,
                            "substeps": int(d["substeps"]) if "substeps" in d else 1,
                            "action_delay": int(d["action_delay"]) if "action_delay" in d else 0})
    if any(c != configs[0] for c in configs):
        raise ValueError(f"datasets in {data_dir} were collected with different timing: {configs}")
    return configs[0]


def add_env_args(parser):
    """--dt / --substeps / --action-delay. Unset flags fall back to the dataset's timing, then the defaults."""
    g = parser.add_argument_group("timing (defaults: the dataset's own timing, else enviornment.py)")
    g.add_argument("--dt", type=float, default=None, help="control period = camera frame period (s)")
    g.add_argument("--substeps", type=int, default=None, help="physics steps per control step")
    g.add_argument("--action-delay", type=int, default=None, help="control steps of actuation latency")
    return parser


def make_env(args=None, data_dir=None):
    """Environment whose timing matches the dataset in data_dir, overridden by any explicit flags.
    Warns when the result differs from the dataset: the models trained on it assume its dt."""
    data_cfg = dataset_config(data_dir) if data_dir else None
    cfg = dict(data_cfg or {"dt": DT, "substeps": PHYSICS_SUBSTEPS, "action_delay": ACTION_DELAY})
    for key in TIMING_KEYS:
        val = getattr(args, key, None) if args is not None else None
        if val is not None:
            cfg[key] = val
    if data_cfg and any(cfg[k] != data_cfg[k] for k in ("dt", "substeps")):
        warnings.warn(f"env timing {cfg} differs from the dataset in {data_dir} ({data_cfg}); "
                      f"models trained on that dataset assume its timing")
    return Environment(dt=cfg["dt"], substeps=cfg["substeps"], action_delay=cfg["action_delay"])


def steps_for(seconds, dt):
    """Number of control steps covering `seconds` (at least 1)."""
    return max(1, int(round(seconds / dt)))
