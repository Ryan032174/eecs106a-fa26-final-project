# Lab session, Mon Nov 23 2026: raw data and results

These files come from the lab UR7e: a 2025 UR7e with a Robotiq Hand-E gripper. They were recorded with `docs/LAB_SESSION_2026-11-23.md`.

## Files

| File | What it is |
|---|---|
| `pose_1_joints.txt` … `pose_5_joints.txt` | `/joint_states` at 5 freedrive poses (`ros2 topic echo --once`) |
| `kinematics_poses.csv` | the 5 poses as `q1..q6` (`JOINT_ORDER`) with the matching `tf2_echo base_link wrist_3_link` pose, read from photos (3 decimals) |
| `topics.txt`, `nodes.txt`, `controllers.txt`, `hw_interfaces.txt`, `ur7e_utils.txt`, `traj_topic.txt` | the driver's topics, nodes, controllers and hardware interfaces |
| `services.txt`, `speed_scaling.txt`, `driver_version.txt` | ROS services; the speed slider reading; the `ur_robot_driver` version |

The 62 s still recording (`joint_states_still.txt`, 16 MB) is not committed because it is over the 10 MB limit. Its results are below.

## Results

**Kinematics.** Command:

```
python scripts/kinematics_check.py data/lab_2026-11-23/kinematics_poses.csv
```

- Result: PASS.
- Position residual: 0.41 mm RMS and 0.58 mm maximum (L2 norm per pose).
- Relative-angle error: 0.18° maximum.
- Flange offset: (0.1, 98.9, -0.4) mm.

`tf` is computed by the driver from the arm's own model file and the joint angles. So this check confirms that our model matches the robot's model. It does not independently measure the physical arm.

**Joint sensor noise, arm at rest.**

- Position standard deviation per joint: 1.48, 1.56, 1.75, 1.35, 1.40, 1.34 × 10⁻⁵ rad. The simulator uses 1.5e-5 rad (`env.MEASURED_JOINT_NOISE_STD`).
- Velocity reads exactly 0 at rest.

**`/joint_states` timing.**

- 31,021 messages in 62.2 s, which is 499 Hz.
- Median spacing is 2.0 ms.
- There were 6 gaps longer than 3 ms. The longest was 60 ms.

**Effort at rest.** The values were shoulder_lift 3.18 and elbow 2.11. Their units are unverified; they are probably motor current, not N·m.

**Controllers.**

- Active: `scaled_joint_trajectory_controller`, `joint_state_broadcaster`, `friction_model_controller` and the broadcasters.
- Inactive but available: `forward_velocity_controller`, `forward_position_controller`, `forward_effort_controller`, `passthrough_trajectory_controller`, `force_mode_controller`, `freedrive_mode_controller`.
- Effort command interfaces exist on all 6 joints.
- Using effort (torque) commands needs PolyScope 5.23 or newer. The version still has to be checked on the pendant.

**Speed slider: 20%.** `/speed_scaling_state_broadcaster/speed_scaling` read 20.0. Any test that moves the arm must record this value, and should run at 100% with staff approval. It probably also scales velocity commands; that is unverified. The static data above is unaffected.

**Driver and container.**

- `ur_robot_driver` is version 2.14.0, which includes the torque-control controllers.
- The container has NumPy 1.21.5, and `rclpy` imports.
- The `controller_manager_msgs/srv/SwitchController` fields are `activate_controllers`, `deactivate_controllers`, `strictness` (BEST_EFFORT = 1, STRICT = 2), `activate_asap` and `timeout`. They match `scripts/hw_step_test.py`.

**PolyScope version: assumed 5.22**, as staff stated on Nov 19. `/dashboard_client/get_polyscope_version` exists and only reads the version; it was not called. Confirm with staff.