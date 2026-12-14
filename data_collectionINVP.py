import argparse
import os
import numpy as np
from enviornment import Environment, FAIL_ANGLE, MAX_RENDER_ANGLE, add_env_args, make_env, env_config, steps_for

SEED = 0
N_EPISODES = 100
EPISODE_SEC = 4.0      # episode length in seconds (120 steps at the default dt 1/30, 200 at dt 0.02)
THETA_STOP = 0.6       # keep rolling past failure until here; must stay below MAX_RENDER_ANGLE
THETA0_RANGE = 0.4     # initial angle sampled uniformly over the whole safe set
OMEGA0_RANGE = 3.0     # free fall from 0 to 0.4 rad reaches about 1.2 rad/s
PD_NOISE_STD = 3.0
PASSIVE_U_MAX = 2.0         # "passive": small i.i.d. torque in [-2, 2], mean 0 (gravity term at 0.1 rad is ~4.9)
PASSIVE_OMEGA0_RANGE = 0.5  # "passive" starts close to rest, so the data shows the pole falling from near-still
PASSIVE_EPISODES = 400      # passive episodes are short (the pole falls in < 1 s); 100 was not enough
OUT_DIR = "data/trajectories"

# "passive" (added 2026-12-02): the PD policies always push back toward upright, so without it the data has
# almost no free falls and the world model learned to right itself (check_dynamics.py, zero-torque test).
POLICY_TYPES = ["pd", "noisy_pd", "random", "pd_then_random", "passive"]
# datasets from the physical rig (rig/merge_real.py); loaded like the sim ones, never generated here
REAL_POLICY_TYPES = ["teleop"]

assert THETA_STOP < MAX_RENDER_ANGLE


def policy(env, policy_type, rng, step, switch_step):
    theta, omega = env.state
    low, high = env.action_space.low[0], env.action_space.high[0]
    pd = -(100 * theta + 32 * omega)

    if policy_type == "pd":
        u = pd
    elif policy_type == "noisy_pd":
        u = pd + rng.normal(0, PD_NOISE_STD)
    elif policy_type == "random":
        u = rng.uniform(low, high)
    elif policy_type == "pd_then_random":
        u = pd if step < switch_step else rng.uniform(low, high)
    elif policy_type == "passive":
        u = rng.uniform(-PASSIVE_U_MAX, PASSIVE_U_MAX)
    else:
        raise ValueError(f"unknown policy type: {policy_type}")

    return np.float32(np.clip(u, low, high))


def get_data(policy_type, rng, n_episodes=N_EPISODES, horizon=None, out_dir=OUT_DIR, env=None):
    """env sets the timing (default: enviornment.py defaults); horizon defaults to EPISODE_SEC of steps.
    The timing is saved in the .npz so later scripts can rebuild the same env (enviornment.make_env).

    Each episode stores T+1 frames and T actions:
        obs[k], theta[k], omega[k], safe[k]  for frames  k in [episode_starts[i], episode_starts[i+1])
        actions[j]                            for actions j in [action_starts[i],  action_starts[i+1])
    actions[action_starts[i] + t] moves frame episode_starts[i] + t to frame episode_starts[i] + t + 1.
    With action_delay > 0, `actions` holds the COMMANDED actions (what a policy outputs, as on the
    real robot) and `actions_applied` the torques the motor actually applied during each step.
    """
    env = env if env is not None else Environment()
    horizon = horizon if horizon is not None else steps_for(EPISODE_SEC, env.delta_time)
    obs_list, act_list, applied_list, theta_list, omega_list = [], [], [], [], []
    episode_starts, action_starts = [0], [0]

    omega0_range = PASSIVE_OMEGA0_RANGE if policy_type == "passive" else OMEGA0_RANGE
    for _ in range(n_episodes):
        theta0 = rng.uniform(-THETA0_RANGE, THETA0_RANGE)
        omega0 = rng.uniform(-omega0_range, omega0_range)
        obs, info = env.reset(options={"theta0": theta0, "omega0": omega0})
        switch_step = rng.integers(0, horizon)

        for step in range(horizon):
            obs_list.append(obs)
            theta_list.append(info["theta"])
            omega_list.append(info["omega"])

            action = policy(env, policy_type, rng, step, switch_step)
            obs, _, _, _, info = env.step(action)
            act_list.append(action)
            applied_list.append(env.last_applied)

            if abs(info["theta"]) >= THETA_STOP:
                break

        # final frame of the episode
        obs_list.append(obs)
        theta_list.append(info["theta"])
        omega_list.append(info["omega"])

        episode_starts.append(len(obs_list))
        action_starts.append(len(act_list))

    theta = np.array(theta_list, dtype=np.float32)
    safe = np.abs(theta) <= FAIL_ANGLE   # label from the state, not from episode termination

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{policy_type}_policy.npz")
    np.savez_compressed(
        path,
        obs=np.array(obs_list, dtype=np.uint8),
        actions=np.array(act_list, dtype=np.float32).reshape(-1, 1),
        actions_applied=np.array(applied_list, dtype=np.float32).reshape(-1, 1),
        theta=theta,
        omega=np.array(omega_list, dtype=np.float32),
        safe=safe,
        episode_starts=np.array(episode_starts),
        action_starts=np.array(action_starts),
        **env_config(env),   # dt, substeps, action_delay
    )
    print(f"{policy_type:>15}: dt {env.delta_time:.4f}, {len(obs_list)} frames, {(~safe).sum()} failed "
          f"({(~safe).mean():.1%}), saved to {path}")


def available_policies(data_dir=OUT_DIR):
    """Policy types that have a dataset in data_dir. Lets older data folders (collected before a policy
    type was added) still load; training uses whatever is there."""
    found = [p for p in POLICY_TYPES + REAL_POLICY_TYPES if os.path.exists(os.path.join(data_dir, f"{p}_policy.npz"))]
    if not found:
        raise FileNotFoundError(f"no *_policy.npz datasets in {data_dir}")
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Collect pendulum trajectories for every policy type.")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--policies", nargs="+", choices=POLICY_TYPES, default=POLICY_TYPES,
                   help="which datasets to collect (default: all)")
    add_env_args(p)   # no data_dir here: unset flags use the enviornment.py defaults
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    for policy_type in args.policies:
        n = PASSIVE_EPISODES if policy_type == "passive" else N_EPISODES
        get_data(policy_type, rng, n_episodes=n, out_dir=args.out_dir, env=make_env(args))
