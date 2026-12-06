# Tuck demo: MPC, PID+g and PPO on a figure-8 around the tuck pose

Every figure-8 run so far started with a TA-supervised staged move from the tuck pose (where the arm
rests) to HOME_Q. The tuck demo runs **the same figure-8** (same size, timing and tool-down orientation)
centred on the tool position **at the tuck pose**, so a run starts where the arm already is.

* Tuck pose: `ur7e_bench.model.TUCK_Q`, the r2d2 `/joint_states` reading of Dec 4 in model joint order
  (pan 4.728, lift -1.849, elbow -1.426, wrist 1 -1.405, wrist 2 1.582, wrist 3 -3.139 rad).
  The base keeps its measured 4.728 rad, so the node applies no whole-turn offset.
* Task: `figure8_tuck` (`references.figure_eight_tuck`). Tool at the tuck pose: (-0.12, -0.62, 0.29) m,
  pointing down, on the opposite side of the base from HOME_Q's (-0.13, +0.49, 0.35) m.
  Path: +-15 cm along world x and +-8 cm in z around that point, in the plane y = -0.62 m.
  The lowest tool point is 8 cm below its tuck height. Joint speeds stay under the limits at every speed
  (1.85 rad/s peak at 1.0x; 0.28 rad/s at 0.15x). The arm stays well away from singularities
  (smallest Jacobian singular value 0.17, HOME figure-8: 0.18).
* Like the HOME figure-8, the run ends at rest 14.5 cm along x from where it started, 0.21 rad from
  TUCK_Q in joint space. That is inside the node's 0.3 rad start tolerance, so the next run's own small
  move to the start brings the arm back to tuck.

## Simulated twin (run this first)

`scripts/tuck_demo.py` rehearses the three controllers through the hardware node's own code path
(`hw_rehearse.py`: node controller builder, `HardwareSession` safety layer, 100 Hz loop, node metrics).
`--slider` scales every command, as the pendant slider does on the arm. The Dec 4 step tests measured
speed / command = 0.20, 0.40 and 0.60 at 20, 40 and 60 %, with a 10-30 ms time constant.

```bash
python scripts/export_policy.py --seed 0 --ppo-dir <ppo dir> --out hardware/ppo_tracking_figure8_position_seed0.npz
python scripts/tuck_demo.py --compare-home                   # 0.15x, slider 0.6: numbers + results/videos/tuck_demo_0.15x_slider0.6.mp4
python scripts/tuck_demo.py --error-abort 10                 # sim only: lets PPO finish so its drift is visible
python scripts/hw_rehearse.py --all --task figure8_tuck      # the usual one-line-per-controller check
```

Twin at 0.15x, slider 0.6, node loop 100 Hz, a_max 3.0 (`results/tuck_demo/summary_0.15x_slider0.6.json`),
next to the real Dec 4 runs at HOME:

| Controller (gains / policy) | Tuck twin RMSE / peak [mm] | HOME twin RMSE [mm] | Dec 4 hardware, HOME [mm] |
|---|---|---|---|
| MPC (feasible ref), `tuned_gains_velocity_dr.json` | 0.19 / 0.71 | 0.20 | 0.14, 0.16 (0.15x); 0.10, 0.16 (0.1x) |
| PID+g, `hardware_variants/pidg_ki_quarter.json` | 0.21 / 0.56 | 0.22 | 0.22-0.35 (0.1x), audible buzz |
| PPO, published tracking checkpoint (700k)* | **stopped by the node** after 3.2 s (joint error 0.15 rad) | stopped after 0.8 s | 1.61-1.90 with the lab's `ppo_tracking_pilot` export |

\* With the abort lifted (sim only, `--error-abort 10`), this PPO finishes at tuck with 19.2 mm RMSE
(38 mm peak, 17 deg tool tilt), against 11.6 mm at HOME. The published 1 mm-bonus checkpoint gives
20.0 mm at tuck and 3.3 mm at HOME.

**Which controllers work at tuck** (twin, 0.15x, slider 0.6, RMSE in mm, tuck / HOME; the `trained_models/` checkpoints named here are on the `RL-models` branch):

| Controller | Gains / policy | Tuck | HOME |
|---|---|---|---|
| VelPID+FF, and its feasible-ref version | `tuned_gains_velocity_dr.json` | 0.16 | 0.17 |
| MPC (feasible ref) | `tuned_gains_velocity_dr.json` | 0.19 | 0.20 |
| PID+g | `hardware_variants/pidg_ki_quarter.json` | 0.21 | 0.22 |
| PID+g** | `tuned_gains_velocity_dr.json` | 0.09 | 0.10 |
| PID+g (feasible ref) | `tuned_gains_velocity_dr.json` | 0.14 | 0.15 |
| PID+ModelFF / (feasible ref) | `tuned_gains_velocity_dr.json` | 0.09 / 0.11 | 0.10 / 0.11 |
| PPO residual (published 200k snapshot) | export of `trained_models/residual_ppo/figure8_position_shaped` | 0.10 | 0.11 |
| PPO, tracking (700k) | export of `trained_models/ppo/figure8_position_tracking` | stopped at 3.2 s | stopped at 0.8 s |
| PPO, tracking + 1 mm bonus | export of `trained_models/ppo/figure8_position_tracking_1mm_bonus` | stopped at 2.5 s | stopped at 2.7 s |

\*\* Twin only: these original gains oscillated on the arm on Dec 4. Never run them on the arm.
No learned model was trained around tuck. Residual PPO works there because its embedded
PID+ModelFF does most of the work, and its learned correction is capped at 0.05 rad/s.
`python scripts/tuck_home_view.py` renders both figure-8s with two arms in one scene.

**Why PPO degrades at tuck.** Its observation includes the absolute joint angles, and every training
episode was a figure-8 around HOME_Q. At tuck the elbow, wrist 2 and wrist 3 sit about pi away from
anything seen in training, so it is outside its training distribution. MPC and PID+g act on the joint
error only and track the same as at HOME. The position-only reward also leaves the tool orientation free.
Its joint-space drift (wrist 1 and wrist 3 up to 0.2-0.4 rad) is what trips the node's 0.15 rad joint
abort, even when the tool position error is a few millimetres.

## On the arm

The full step-by-step session guide is [LAB_GUIDE_TUCK.md](LAB_GUIDE_TUCK.md). Below is the short version.

Follow the safety rules, people, filming and E-stop procedure of [LAB_GUIDE_NEXT.md](LAB_GUIDE_NEXT.md)
(steps 1-5: container, preflight, `enable_comms`, controller check, slider). Then, instead of its staged
move to HOME_Q:

1. **The arm must already be at tuck.** Check with
   `ros2 topic echo /joint_states --once`: pan 4.73, wrist 2 1.58, wrist 3 -3.14, wrist 1 -1.40, elbow -1.43,
   lift -1.85 (each within 0.3 rad).
2. **Clearance check (TA).** The tool sweeps +-15 cm along x and down to 8 cm below its tuck height. Make sure
   nothing (table, mount, cables) is within that box plus a margin.
3. **Dry run (no motion)** for each controller, slider 0.6, `speed:=0.15` (speed must stay at or below slider / 4):

```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:="MPC (feasible ref)" -p task:=figure8_tuck -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/tuned_gains_velocity_dr.json" -p dry_run:=true
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PID+g -p task:=figure8_tuck -p speed:=0.15 -p rate_hz:=100.0 -p tuning_seed:=0 -p gains_file:="$UR7E_BENCH_ROOT/results/hardware_variants/pidg_ki_quarter.json" -p dry_run:=true
```
   The dry run must **not** warn `arm is ... rad from the reference start`. If it does, the arm is not at tuck: stop.
4. **Live runs (MOTION, two people)**: the same commands with `-p dry_run:=false`, MPC first, then PID+g.
   Expected: about 24 s each, RMSE around 0.2 mm. Never use `tuned_gains_velocity_dr.json` for PID+g.
5. **PPO only if its twin passes.** Run
   `python scripts/tuck_demo.py --no-video --policy-file hardware/ppo_tracking_figure8_position_seed0.npz`
   on the lab PC with the lab's own policy file. Run PPO on the arm only if its tuck line says `ok`, not
   `ABORTED`. If it passes:
```bash
ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p task:=figure8_tuck -p speed:=0.15 -p rate_hz:=100.0 -p policy_file:="$UR7E_BENCH_ROOT/hardware/ppo_tracking_figure8_position_seed0.npz" -p dry_run:=true
```
   Then the same command with `dry_run:=false`. Expect a much larger error than at HOME (see the table). Ctrl-C
   at any wobble. The node stops it by itself at 0.15 rad joint error.
6. Log files are named `<controller>_figure8_tuck_x0.15_<dry|live>_<stamp>.npz` in `~/ur7e_hw_logs/`.

A tuck-centred PPO would need retraining with tuck-start figure-8s (or randomized start poses) in its
training distribution. Retraining is not part of this demo.
