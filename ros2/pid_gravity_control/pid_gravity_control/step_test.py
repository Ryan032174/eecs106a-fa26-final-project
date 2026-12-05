"""Open-loop velocity step test on one joint, to identify the real servo (no controller in the loop).

Sends u_j = +A for 1 s, 0 for 0.5 s, -A for 1 s (net zero), on one joint, through the same
forward_velocity_controller path, watchdog and zero-on-exit as hardware_node, and records
q, qd and the command at the loop rate. From the log: gain (should equal the slider), delay
and lag of the real velocity servo, and how it behaves through zero speed (friction, backlash).

    python3 -m pid_gravity_control.step_test --ros-args -p step_joint:=0 -p step_amp:=0.1 -p slider:=0.4 -p dry_run:=false

Safety: amplitude at most 0.1 rad/s (before the slider), so a joint moves at most 0.1 rad;
the run aborts if any joint leaves its start by more than 0.12 rad or the joint states go stale.
Run it from the start pose, with the TA's OK and someone on the E-stop, like every live run.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from pid_gravity_control.hardware_node import DEFAULT_CONTROLLER, HardwareNode, switch_controllers
from pid_gravity_control.session import AbortRun

MAX_AMP = 0.1          # rad/s, before the slider
MAX_EXCURSION = 0.12   # rad from the start, any joint
PROFILE = [(0.5, 0.0), (1.0, 1.0), (0.5, 0.0), (1.0, -1.0), (1.0, 0.0)]   # (duration s, sign)


def step_command(t: float, joint: int, amp: float) -> np.ndarray:
    u = np.zeros(6)
    t_end = 0.0
    for dur, sign in PROFILE:
        t_end += dur
        if t < t_end:
            u[joint] = sign * amp
            return u
    return u


def profile_length() -> float:
    return float(sum(d for d, _ in PROFILE))


class StepTestNode(HardwareNode):
    def __init__(self) -> None:
        super().__init__()
        self.step_joint = int(self.declare_parameter("step_joint", 0).value)
        self.step_amp = float(self.declare_parameter("step_amp", 0.1).value)
        self.slider = float(self.declare_parameter("slider", float("nan")).value)   # logged only

    def run(self) -> None:
        log = self.get_logger()
        if not 0 <= self.step_joint <= 5:
            raise ValueError(f"step_joint must be 0..5, not {self.step_joint}")
        if not 0 < self.step_amp <= MAX_AMP:
            raise ValueError(f"step_amp must be in (0, {MAX_AMP}] rad/s, not {self.step_amp}")
        q0 = self.wait_for_joint_states()
        log.info(f"step test: joint {self.step_joint}, +-{self.step_amp} rad/s, {profile_length():.1f} s, "
                 f"slider {self.slider}, dry_run={self.dry_run}")
        if not self.dry_run:
            if not switch_controllers(self.streaming_controller, DEFAULT_CONTROLLER, log):
                raise RuntimeError("could not activate the streaming controller")
            self.switched = True

        period = 1.0 / self.rate_hz
        rows = []
        t0 = next_tick = time.perf_counter()
        self._last_pub = t0
        self._streaming = True
        try:
            while rclpy.ok():
                t = time.perf_counter() - t0
                q, qd, age = self.joint_state()
                if age > self.js_timeout:
                    raise AbortRun(f"joint states stale ({1e3 * age:.0f} ms)")
                if np.max(np.abs(q - q0)) > MAX_EXCURSION:
                    raise AbortRun(f"joint moved more than {MAX_EXCURSION} rad from the start")
                u = step_command(t, self.step_joint, self.step_amp)
                self.publish(u)
                rows.append(np.concatenate([[t], q, qd, u]))
                if t >= profile_length():
                    break
                next_tick += period
                sleep = next_tick - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_tick = time.perf_counter()
            log.info("Step test complete")
        except AbortRun as exc:
            log.error(f"ABORT: {exc}")
        finally:
            self._streaming = False
            self.send_zero()
            self.save(np.array(rows))

    def save(self, a: np.ndarray) -> None:
        if len(a) < 2:
            return
        log = self.get_logger()
        tag = "dry" if self.dry_run else "live"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.log_dir / f"step_j{self.step_joint}_{tag}_{stamp}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, t=a[:, 0], q=a[:, 1:7], qd=a[:, 7:13], cmd=a[:, 13:19], joint=self.step_joint,
                 amp=self.step_amp, slider=self.slider, rate_hz=self.rate_hz, dry_run=self.dry_run)
        j = self.step_joint
        on = np.abs(a[:, 13 + j]) > 0
        if not self.dry_run and on.any():
            gain = float(np.median(a[on, 7 + j] / a[on, 13 + j]))
            log.info(f"Saved {path} (median measured/commanded speed on joint {j} while stepping: {gain:.2f})")
        else:
            log.info(f"Saved {path}")


def main(args=None) -> None:
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = StepTestNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info("Interrupted by user")
    except Exception as exc:  # noqa: BLE001
        node.get_logger().error(f"{type(exc).__name__}: {exc}")
    finally:
        node._streaming = False
        node.send_zero()
        if node.switched:
            switch_controllers(DEFAULT_CONTROLLER, node.streaming_controller, node.get_logger())
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
