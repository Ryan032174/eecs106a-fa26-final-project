#!/usr/bin/env python3
"""ROS 2 node: run a ur7e_bench controller (default PID+g) on the lab UR7e.

Same controller objects, references and metrics as the simulation benchmark
(ur7e_bench). A run on the arm is directly comparable with the same run in
scripts/hw_rehearse.py (same node code, 100 Hz loop, safety layer), not with the
simulation tables (those run each controller at its own tuned rate, without this layer).
Plumbing follows Lab 7 (visual_servoing/main.py):

  /joint_states (reordered by name)  ->  controller.act(obs, ref)
  -> shared safety layer (session.py) ->  /forward_velocity_controller/commands

Live runs start only if the arm is already within start_tolerance (0.3 rad) of ref.q[0],
up to whole turns per joint (the lab tuck pose has the base at HOME_Q + 2*pi): the arm is
first brought there with the TA-approved staged move, never in one large joint move here.
Whole turns are subtracted from every joint reading, so controllers see simulator-identical
angles. Before streaming it does the small final move to the start with the
scaled_joint_trajectory_controller action and switches controllers with `ros2 control switch_controllers`; on any
exit it sends zeros and switches back. A watchdog thread sends zeros if the loop stops
publishing for watchdog_s seconds while streaming (ROS parameter, default max(3 periods, 0.05 s);
e.g. a solver or the process stalls); Ctrl-C during the move to the start cancels that trajectory goal.

  ros2 run pid_gravity_control hardware_node --ros-args -p dry_run:=false -p rate_hz:=100.0 -p speed:=0.25 -p gains_file:=<repo>/results/tuned_gains_velocity_dr.json
  ros2 run pid_gravity_control hardware_node --ros-args -p controller:=PPO -p rate_hz:=100.0 \
      -p policy_file:=<repo>/hardware/ppo_tracking_figure8_position_seed0.npz -p speed:=0.25
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from pid_gravity_control.build import branch_offsets, hardware_metrics, make_controller
from pid_gravity_control.session import AbortRun, HardwareSession

JOINT_NAMES = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]
DEFAULT_CONTROLLER = "scaled_joint_trajectory_controller"
DEFAULT_BENCH_ROOT = os.environ.get("UR7E_BENCH_ROOT", str(Path.home() / "eecs106a-fa26-final-project"))
STOP_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP")


def import_bench(root: str):
    """Make the team repo importable (ur7e_bench is a plain package, not a ROS one)."""
    root = str(Path(root).expanduser())
    if not (Path(root) / "ur7e_bench").is_dir():
        raise RuntimeError(f"ur7e_bench not found under {root}; set -p bench_root:=<repo> or UR7E_BENCH_ROOT")
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import scipy.linalg  # noqa: F401  (controllers need it; fails when NumPy 2 shadows the lab's NumPy 1)
    except Exception as exc:  # noqa: BLE001
        import numpy
        raise RuntimeError(f"SciPy does not import ({exc}); NumPy {numpy.__version__} from {numpy.__file__}. "
                           "If that NumPy is 2.x under ~/.local: python3 -m pip uninstall -y numpy") from exc


def install_stop_signals(logger) -> None:
    """Ctrl-C (SIGINT), kill (SIGTERM) and closing the terminal (SIGHUP) all stop the node the same way:
    KeyboardInterrupt in the main thread, so the usual zeros / save / switch-back cleanup runs. Only the
    first signal interrupts; later ones are ignored so they cannot cut that cleanup short.
    Ctrl-Z (SIGTSTP) is ignored: a suspended process freezes the loop and the watchdog together while
    forward_velocity_controller keeps applying the last command."""
    state = {"stopping": False}

    def stop(signum, frame):
        if state["stopping"]:
            return
        state["stopping"] = True
        raise KeyboardInterrupt(signal.Signals(signum).name)

    for name in STOP_SIGNALS:
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)
    if hasattr(signal, "SIGTSTP"):
        signal.signal(signal.SIGTSTP, lambda signum, frame: logger.warn("Ctrl-Z ignored; use Ctrl-C to stop"))


def switch_controllers(activate: str, deactivate: str, logger) -> bool:
    """Same CLI call as Lab 7's switch_controllers()."""
    cmd = ["ros2", "control", "switch_controllers", "--deactivate", deactivate, "--activate", activate]
    logger.info(f"Switching controllers: {deactivate} -> {activate}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Controller switch failed: {exc}")
        return False
    if result.returncode != 0:
        logger.error(f"Controller switch failed: {result.stderr.strip()}")
        return False
    return True


class HardwareNode(Node):
    def __init__(self) -> None:
        super().__init__("pid_gravity_hardware")
        P = self.declare_parameter
        self.bench_root = P("bench_root", "").value or DEFAULT_BENCH_ROOT
        self.controller_name = P("controller", "PID+g").value     # any factory velocity name, PPO, PPO residual
        self.policy_file = P("policy_file", "").value              # PPO / PPO residual: exported .npz
        self.gains_file = P("gains_file", "").value                # e.g. <repo>/results/tuned_gains_velocity_dr.json
        self.tuning_seed = int(P("tuning_seed", 0).value)
        self.pid_params = {
            "kp": float(P("kp", 10.0).value),
            "ki": float(P("ki", 5.0).value),
            "kd": float(P("kd", 0.0).value),
            "i_limit": float(P("i_limit", 0.3).value),
            "alpha": float(P("alpha", 1.0).value),
        }
        self.task = P("task", "figure8").value                     # figure8 | wrist (references.TASKS)
        self.speed = float(P("speed", 0.25).value)
        self.rate_hz = float(P("rate_hz", 100.0).value)
        # stall threshold of the command watchdog (s); <= 0 means the default max(3 periods, 0.05 s)
        self.watchdog_s = float(P("watchdog_s", 0.0).value)
        if not self.watchdog_s > 0:
            self.watchdog_s = max(3.0 / self.rate_hz, 0.05)
        self.v_max = float(P("v_max", 1.0).value)
        self.a_max = float(P("a_max", 3.0).value)
        self.error_abort = float(P("error_abort", 0.15).value)
        self.js_timeout = float(P("joint_state_timeout", 0.1).value)
        self.start_tol = float(P("start_tolerance", 0.3).value)    # live runs: max rad from the start (mod 2*pi)
        self.dry_run = bool(P("dry_run", True).value)
        self.topic = P("velocity_topic", "/forward_velocity_controller/commands").value
        self.streaming_controller = P("velocity_controller", "forward_velocity_controller").value
        self.log_dir = Path(P("log_dir", str(Path.home() / "ur7e_hw_logs")).value).expanduser()

        import_bench(self.bench_root)

        self._lock = threading.Lock()
        self._q = self._qd = None
        self._js_time = 0.0
        self.create_subscription(JointState, "/joint_states", self._joint_state_cb, 10)
        self.cmd_pub = self.create_publisher(Float64MultiArray, self.topic, 10)
        self.traj_client = ActionClient(self, FollowJointTrajectory, f"/{DEFAULT_CONTROLLER}/follow_joint_trajectory")
        self.switched = False
        self.q_offset = np.zeros(6)
        self._streaming = False          # watchdog armed while the velocity controller is active
        self._last_pub = 0.0
        self._watchdog_tripped = False
        self._traj_handle = None
        threading.Thread(target=self._watchdog, daemon=True).start()

    # ---------------------------------------------------------------- inputs
    def _joint_state_cb(self, msg: JointState) -> None:
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in JOINT_NAMES):
            return
        q = np.array([msg.position[idx[n]] for n in JOINT_NAMES])
        qd = np.array([msg.velocity[idx[n]] for n in JOINT_NAMES]) if msg.velocity else np.zeros(6)
        with self._lock:
            self._q, self._qd, self._js_time = q, qd, time.perf_counter()

    def joint_state(self):
        with self._lock:
            if self._q is None:
                return None, None, np.inf
            return self._q.copy(), self._qd.copy(), time.perf_counter() - self._js_time

    def wait_for_joint_states(self, timeout: float = 10.0) -> np.ndarray:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            q, _, age = self.joint_state()
            if q is not None and age < 0.5:
                return q
            time.sleep(0.05)
        raise RuntimeError("no /joint_states - is enable_comms running?")

    # --------------------------------------------------------------- outputs
    def publish(self, u) -> None:
        u = np.asarray(u, dtype=float)
        if u.shape != (6,) or not np.all(np.isfinite(u)):
            raise AbortRun(f"refusing to publish a non-finite or malformed command: {u}")
        if self._watchdog_tripped and np.any(u):
            raise AbortRun("watchdog stopped the arm (control loop stalled)")
        self._last_pub = time.perf_counter()     # only a command that passed both checks counts
        if self.dry_run:
            return
        msg = Float64MultiArray()
        msg.data = [float(x) for x in u]
        self.cmd_pub.publish(msg)

    def _watchdog(self) -> None:
        """Send zeros if the streaming loop has not published for watchdog_s seconds (stalled solver,
        GC pause, hung process): forward_velocity_controller keeps the last command otherwise."""
        while True:
            period = 1.0 / self.rate_hz
            time.sleep(period / 2)
            if (self._streaming and not self.dry_run and not self._watchdog_tripped
                    and time.perf_counter() - self._last_pub > self.watchdog_s):
                self._watchdog_tripped = True
                msg = Float64MultiArray()
                msg.data = [0.0] * 6
                self.cmd_pub.publish(msg)
                self.get_logger().error(f"WATCHDOG: no command for {1e3 * self.watchdog_s:.0f} ms, sent zeros")

    def send_zero(self, repeats: int = 5) -> None:
        for _ in range(repeats):
            self.publish(np.zeros(6))
            time.sleep(0.02)

    def move_to(self, q_goal: np.ndarray, joint_speed: float = 0.3) -> None:
        q_now = self.wait_for_joint_states()
        dist = float(np.max(np.abs(q_goal - q_now)))
        if dist < 0.01:
            return
        T = max(3.0, dist / joint_speed)
        self.get_logger().info(f"Moving to the reference start ({dist:.2f} rad) over {T:.1f} s")
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in q_goal]
        pt.velocities = [0.0] * 6
        pt.time_from_start = Duration(sec=int(T), nanosec=int((T - int(T)) * 1e9))
        traj.points = [pt]
        if not self.traj_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"{DEFAULT_CONTROLLER} action server not available")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        handle = self._wait(self.traj_client.send_goal_async(goal), 5.0)
        if not handle.accepted:
            raise RuntimeError("move-to-start trajectory rejected")
        self._traj_handle = handle
        try:
            self._wait(handle.get_result_async(), T + 10.0)
        except BaseException:          # Ctrl-C or timeout: stop the move, don't just leave
            self.cancel_move()
            raise
        self._traj_handle = None
        if np.max(np.abs(self.wait_for_joint_states() - q_goal)) > 0.02:
            raise RuntimeError("did not reach the start pose")

    def cancel_move(self) -> None:
        handle, self._traj_handle = self._traj_handle, None
        if handle is not None:
            try:
                handle.cancel_goal_async()
                self.get_logger().warn("move to the start cancelled")
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"could not cancel the move to the start: {exc}")

    @staticmethod
    def _wait(future, timeout: float):
        t0 = time.perf_counter()
        while not future.done():
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError("timed out waiting for the action")
            time.sleep(0.01)
        return future.result()

    # ------------------------------------------------------------------- run
    def build_reference(self):
        from ur7e_bench.references import TASKS

        log = self.get_logger()
        log.info(f"Building reference {self.task} at speed {self.speed} (offline IK)...")
        ref = TASKS[self.task](speed=self.speed)
        peak = float(np.max(np.abs(ref.qd)))
        log.info(f"{ref.name}: {ref.duration:.1f} s, peak |qd_ref| {peak:.3f} rad/s, "
                 f"peak |qdd_ref| {float(np.max(np.abs(ref.qdd))):.2f} rad/s^2")
        if peak > self.v_max:
            raise RuntimeError(f"reference needs {peak:.2f} rad/s > v_max {self.v_max}; lower speed")
        peak_acc = float(np.max(np.abs(ref.qdd)))
        if peak_acc > 0.5 * self.a_max:
            log.warn(f"reference needs {peak_acc:.2f} rad/s^2, more than half of a_max {self.a_max}: the command "
                     "rate limit will bind often and the run may abort on tracking error (rehearse first; "
                     "HARDWARE_KIT uses a_max 6.0 for 0.4x)")
        return ref

    def run(self) -> None:
        log = self.get_logger()
        self.wait_for_joint_states()
        ref = self.build_reference()
        ctrl = make_controller(self.controller_name, self.gains_file, self.tuning_seed,
                               self.pid_params, self.rate_hz, log, self.policy_file)
        session = HardwareSession(ctrl, ref, rate_hz=self.rate_hz, v_max=self.v_max, a_max=self.a_max,
                                  error_abort=np.inf if self.dry_run else self.error_abort)
        log.info(f"controller={ctrl.name} ({ctrl.rate_hz:.0f} Hz decisions) task={ref.name} "
                 f"loop={self.rate_hz:.0f} Hz dry_run={self.dry_run} length {session.total_time:.1f} s "
                 f"watchdog={1e3 * self.watchdog_s:.0f} ms")

        q_now = self.wait_for_joint_states()
        self.q_offset, dist = branch_offsets(q_now, ref.q[0])
        if np.any(self.q_offset):
            log.info(f"joint readings shifted by whole turns {np.round(self.q_offset / (2 * np.pi)).astype(int).tolist()} "
                     "so controllers see the simulator's joint angles")
        if dist > self.start_tol:
            msg = (f"arm is {dist:.2f} rad from the reference start (up to whole turns); "
                   f"start_tolerance is {self.start_tol:.2f} rad: bring it to the start with the staged move first")
            if not self.dry_run:
                raise RuntimeError(msg)
            log.warn(msg + " (dry run: continuing, nothing is sent)")

        if not self.dry_run:
            self.move_to(ref.q[0] + self.q_offset)
            self.switched = True     # before the call: an interrupted switch may still have happened
            if not switch_controllers(self.streaming_controller, DEFAULT_CONTROLLER, log):
                raise RuntimeError("could not activate the streaming controller")

        period = 1.0 / self.rate_hz
        t0 = t_prev = next_tick = time.perf_counter()
        self._last_pub = t0
        self._streaming = True
        try:
            while rclpy.ok():
                now = time.perf_counter()
                t, dt = now - t0, max(now - t_prev, 1e-4)
                t_prev = now
                q, qd, age = self.joint_state()
                if age > self.js_timeout:
                    raise AbortRun(f"joint states stale ({1e3 * age:.0f} ms)")
                q = q - self.q_offset
                self.publish(session.step(t, q, qd, dt))
                if session.done(t):
                    break
                next_tick += period
                sleep = next_tick - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_tick = time.perf_counter()
            log.info("Run complete")
        except AbortRun as exc:
            log.error(f"ABORT: {exc}")
        finally:
            self._streaming = False
            self.send_zero()
            self.finish(session, ctrl, ref)

    def finish(self, session: HardwareSession, ctrl, ref) -> None:
        log = self.get_logger()
        data = session.arrays()
        if len(data["t"]) < 2:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = "dry" if self.dry_run else "live"
        name = ctrl.name.replace("+", "").replace(" ", "_")
        path = self.log_dir / f"{name}_{ref.name}_{tag}_{stamp}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data, controller=ctrl.name, reference=ref.name, rate_hz=self.rate_hz,
                            q_offset=getattr(self, "q_offset", np.zeros(6)),
                            interface="velocity (forward_velocity_controller)", speed=self.speed,
                            a_max=self.a_max, v_max=self.v_max, gains_file=str(self.gains_file),
                            policy_file=str(self.policy_file), tuning_seed=self.tuning_seed)
        log.info(f"Saved {path}")
        try:
            m = hardware_metrics(data, ref, ctrl.name, self.rate_hz)
            log.info("EE RMSE {ee_rmse_mm:.2f} mm, peak {ee_peak_mm:.2f} mm, ori RMS {ori_rms_deg:.2f} deg, "
                     "joint peak {joint_peak_rad:.4f} rad".format(**m))
        except Exception as exc:  # noqa: BLE001 - metrics must never block the stop sequence
            log.warn(f"metrics skipped: {exc}")
        dts = 1e3 * data["dt"][1:]
        log.info(f"loop dt median {np.median(dts):.2f} ms, p99 {np.percentile(dts, 99):.2f} ms")


def run_main(node_cls, args=None) -> None:
    """Shared entry point of hardware_node and step_test: on any exit (end of run, error, Ctrl-C, kill,
    closed terminal) cancel a start move, send zeros, switch controllers back and stop the executor
    thread before shutting ROS down (a still-spinning executor thread at exit aborts the process with
    "terminate called ...")."""
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = node_cls()
    install_stop_signals(node.get_logger())
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        node.run()
    except KeyboardInterrupt as exc:
        node.get_logger().info(f"Interrupted ({exc or 'SIGINT'})")
    except Exception as exc:  # noqa: BLE001
        node.get_logger().error(f"{type(exc).__name__}: {exc}")
    finally:
        node.cancel_move()
        node._streaming = False
        node.send_zero()
        if node.switched:
            switch_controllers(DEFAULT_CONTROLLER, node.streaming_controller, node.get_logger())
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        rclpy.shutdown()


def main(args=None) -> None:
    run_main(HardwareNode, args)


if __name__ == "__main__":
    main()
