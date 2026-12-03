# pid_gravity_control (ROS 2)

Runs `ur7e_bench` controllers on the lab UR7e: `PID+g` by default, any velocity
controller of the benchmark factory from a tuned gains file (e.g. `MPC (feasible ref)`,
`PID+ModelFF (feasible ref)`), or `PPO` / `PPO residual` from an exported policy.
Plain `MPC` / `NMPC` are refused (use the feasible-ref versions). The node uses the same controller objects,
reference tasks and metrics as the simulation, so a row on the arm can be
compared directly with a row in sim. Equations: `docs/PID_GRAVITY.md`.

## Build (lab machine)

```bash
distrobox enter ros2
cd ~ && git clone <team repo> eecs106a-fa26-final-project
pip install --user mujoco scipy        # ur7e_bench needs MuJoCo for references and metrics (add osqp for MPC/NMPC)
mkdir -p ~/ros_workspaces/project/src && cd ~/ros_workspaces/project/src
ln -s ~/eecs106a-fa26-final-project/ros2/pid_gravity_control .
cd .. && colcon build --packages-select pid_gravity_control && source install/setup.bash
export UR7E_BENCH_ROOT=~/eecs106a-fa26-final-project
```

## Run (one partner on the E-stop the whole time)

```bash
ros2 run ur7e_utils enable_comms                          # terminal 1, leave running
# live runs start only within 0.3 rad of the reference start (HOME_Q, base may be one turn
# off as at tuck): bring the arm there first with the TA-approved staged move

ros2 launch pid_gravity_control hardware.launch.py        # dry run: computes and logs, sends nothing
ros2 launch pid_gravity_control hardware.launch.py dry_run:=false   # untuned PID+g from ROS params: NOT a benchmark run; use docs/HARDWARE_KIT.md
```

Benchmark runs (100 Hz, tuned gains; full procedure in docs/HARDWARE_KIT.md):

```bash
ros2 run pid_gravity_control hardware_node --ros-args -p dry_run:=false -p rate_hz:=100.0 \
  -p gains_file:=$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json -p tuning_seed:=0
```

What a live run does:
1. Moves to `ref.q[0]` with `scaled_joint_trajectory_controller`.
2. Switches to `forward_velocity_controller`.
3. Streams commands at rate_hz (100 Hz for every benchmark run).
4. Holds the end point for 1 s.
5. Sends zeros and switches back. The same stop sequence runs on Ctrl-C, on a tracking error over 0.15 rad (L-infinity over joints), on joint states older than 100 ms, or when the loop keeps running late.

Logs go to `~/ur7e_hw_logs/*.npz` (`t, q, qd, q_ref, qd_cmd, raw, compute_s`).
At the end the node prints the benchmark's `tracking_metrics`.

## Tests without ROS

```bash
cd ros2/pid_gravity_control && UR7E_BENCH_ROOT=../.. python3 -m pytest test -q
```

The node runs against a simulated servo that stands in for ROS. These tests skip automatically wherever real `rclpy` is installed.
