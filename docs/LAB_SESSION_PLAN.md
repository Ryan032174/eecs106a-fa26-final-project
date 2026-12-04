# Lab session plan (live hardware runs)

One page, in order. Assumes nothing about the lab PC since the last visit: the repo may be
old or missing, the node may be an old build, the policy files may not be there, and the
arm rests at the lab tuck pose. Details and background: `docs/HARDWARE_KIT.md`.

**Rules:** nothing that moves the arm without a TA in the room AND a second person with a
hand on the E-stop. Alone, do parts A-C only. Write the speed-slider value down for every run.

## A. Before leaving (laptop)

- [ ] `hardware\ppo_tracking_figure8_position_seed0.npz` and `hardware\residual_figure8_position_seed0.npz`
      exist (the rehearsal printed PPO and PPO residual "ok"). Copy both to a USB stick or Drive.
      Missing? `python scripts/export_policy.py --seed 0 --ppo-dir results\ppo_tracking_pilot --out hardware\ppo_tracking_figure8_position_seed0.npz`
      and `python scripts/export_policy.py --seed 0 --ppo-dir results\ppo_residual2_figure8`.
- [ ] `git log --oneline -1` on the laptop: note the commit; the lab PC must end up on the same one.

## B. Lab PC setup (no motion, alone is fine)

```bash
distrobox enter ros2                     # the container may be named `ros`
# only if the repo is not there yet:
cd ~ && git clone https://github.com/Ryan032174/eecs106a-fa26-final-project.git && cd eecs106a-fa26-final-project && git checkout integration
# only if the workspace is not set up yet:
pip install --user mujoco scipy osqp
mkdir -p ~/ros_workspaces/project/src && cd ~/ros_workspaces/project/src && ln -s ~/eecs106a-fa26-final-project/ros2/pid_gravity_control .
# always:
mkdir -p ~/eecs106a-fa26-final-project/hardware   # copy the two .npz files here
bash ~/eecs106a-fa26-final-project/scripts/lab_preflight.sh
```
- [ ] Preflight ends with **"All good"**: on integration at the laptop's commit, node rebuilt, node has
      the Dec 3 safety layer, both policy files present, rehearsal 5 of 5 ok, none TOO SLOW.
      Anything else: stop here, no motion, send the whole output.

## C. Dry runs (no motion, alone is fine)

In every terminal that runs the node:
```bash
source ~/ros_workspaces/project/install/setup.bash && export UR7E_BENCH_ROOT=~/eecs106a-fa26-final-project
```
```bash
ros2 run ur7e_utils enable_comms                                   # terminal 1
ros2 run pid_gravity_control hardware_node --ros-args -p rate_hz:=100.0 -p speed:=0.25 \
  -p gains_file:=$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json          # terminal 2, PID+g
ros2 run pid_gravity_control hardware_node --ros-args -p rate_hz:=100.0 -p speed:=0.25 \
  -p controller:=PPO -p policy_file:=$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz
```
- [ ] Both finish without ABORT; the far-from-start warning ("staged move") is expected at the tuck pose.
- [ ] `~/ur7e_hw_logs/`: loop dt median about 10 ms, p99 well under 25 ms.

## D. With the TA (partner on the E-stop)

1. [ ] **Start pose.** Show the TA the staged move tuck -> HOME_Q (arm up -> wrists -> forearm down,
       base kept at 4.725) and do it with the TA's OK. The node refuses live runs more than 0.3 rad away.
2. [ ] **Step tests (ask the TA whether they want them):** `scripts/hw_step_test.py` at 20 % slider, then 40 %.
3. [ ] **Live runs at 0.25x, 2 each, simplest first.** Add `-p dry_run:=false` to the dry-run command:
   ```bash
   ros2 run pid_gravity_control hardware_node --ros-args -p dry_run:=false -p rate_hz:=100.0 -p speed:=0.25 \
     -p gains_file:=$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json                       # PID+g
   ... same + -p "controller:=PID+ModelFF (feasible ref)"
   ... same + -p "controller:=MPC (feasible ref)"
   ... -p controller:=PPO -p policy_file:=$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz
   ... -p "controller:=PPO residual" -p policy_file:=$UR7E_BENCH_ROOT/hardware/residual_figure8_position_seed0.npz
   ```
   Expected (rehearsal, L2 position RMSE): PID+g 0.07 mm, PID+ModelFF 0.08, MPC 0.11-0.12,
   PPO 1.98, PPO residual 0.08. Real numbers will be larger (servo, slider, latency): that gap
   is the result, not a failure.
4. [ ] **Stop at the first surprise** and keep the log: an ABORT you don't understand, a
       "WATCHDOG" line (the loop stalled; the node already sent zeros), unexpected motion.
5. [ ] **0.4x: only if 0.25x was clean AND the TA agrees,** with `-p a_max:=6.0` (at the default 3.0
       every controller aborts on tracking error). Same order, 1-2 runs each.
6. [ ] Reverse the staged move back to tuck.

## E. Before leaving the lab

- [ ] Copy `~/ur7e_hw_logs/` to USB/Drive; note the slider value next to each file name.
- [ ] Send the logs plus the terminal output of any aborted run.
