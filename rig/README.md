# rig/ — data collection on the physical pendulum (ROADMAP Phase 3)

```
OAK-1 ──USB3──► GPU machine (collect_real.py) ◄──Ethernet 192.168.50.x──► Pi (imu/encoder/motor nodes)
```
One camera frame = one control step (dt = 1/30). `controller_node` does NOT run during collection:
`collect_real.py` is the only publisher of `/motor/command`.

| File | Where | What |
|---|---|---|
| `pi/collect.launch.py` | Pi | imu + encoder + motor nodes only; motor watchdog 0.2 s |
| `oak.py` | GPU | OAK-1 wrapper (depthai v3), manual exposure, host-synced timestamps |
| `check_camera.py` | GPU | fps / dropped frames / latency + a sample frame |
| `collect_real.py` | GPU | frame-driven episodes (pd, noisy_pd, random, pd_then_random, passive) → `data/real/raw/<session>/` |
| `merge_real.py` | GPU | raw episodes → `data/real/trajectories/<policy>_policy.npz` (same format as sim) |

## Every session
GPU machine: plug the Pi's cable into the port, `sudo nmcli con up rig`. When done: `sudo nmcli con down rig`,
plug the Go2 back in (`sudo nmcli device connect enp128s31f6` if it doesn't reconnect).

Shell setup on the GPU machine:
```bash
source /opt/ros/jazzy/setup.bash && source ~/rig_ws/install/setup.bash && source ~/rigenv/bin/activate
export ROS_DOMAIN_ID=42
```

## First-time setup
1. GPU: `pip install opencv-python-headless pillow` (in `~/rigenv`).
2. Pi launch file (run on the GPU machine, from the repo root):
   ```bash
   scp rig/pi/collect.launch.py jakov@192.168.50.2:~/Inverted_pendulum/ros2_ws/src/me130_pendulum/launch/
   ssh jakov@192.168.50.2 'cd ~/Inverted_pendulum/ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build --packages-select me130_pendulum'
   ```

## Run
1. Camera: `python3 rig/check_camera.py --cam-size 512` → open `rig/sample_frame.png`. Want: whole swing
   range (±0.6 rad at least) in view, sharp rod, plain background. Pick `--roi X Y SIZE` around the
   pendulum if needed, and re-check with the same flags. Expect fps ≈ 30, 0 dropped gaps.
2. Pi: `ros2 launch me130_pendulum collect.launch.py` (pendulum attached, area clear).
3. Zero the angle while holding the rod upright: `ros2 service type /imu_node/zero`, then e.g.
   `ros2 service call /imu_node/zero std_srvs/srv/Trigger`.
4. Dry run (motor never moves): `python3 rig/collect_real.py --dry-run --episodes 3` and move the rod by hand.
5. First live test, hand next to the rod: `python3 rig/collect_real.py --policies pd --episodes 5`.
   If PD pushes the rod *away* from upright, Ctrl+C: sign convention differs from the lab controller.
6. Collection: `python3 rig/collect_real.py --episodes 100` (cycles through the policies; add
   the same `--roi`/`--cam-size` as in step 1). Lift the rod back up whenever it has fallen.
7. `python3 rig/merge_real.py data/real/raw/* --keep-full`

## Still to do before training on it
- Measure latency (frames between commanding u and the angle responding) → `--action-delay`.
- `a_max` = 1.0 for real data (duty), sim `A_MAX` = 10: make the training scripts read it from the dataset.
- `--fail-angle` (default 0.4 rad): must be larger than what the motor can hold (~15° per the lab).
