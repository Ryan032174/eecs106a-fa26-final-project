"""Play a single-joint velocity step plan on the lab UR7e and log it for servo_id.py fit.

ONLY with course staff approval and a staff member present. Hand on the E-stop.

Workflow:
    python3 scripts/servo_id.py plan --joint 5 --amps 0.1 0.2 --out plan_j5.csv
    python3 scripts/hw_step_test.py --plan plan_j5.csv --dry-run
    python3 scripts/hw_step_test.py --plan plan_j5.csv --out step_j5.csv
    python3 scripts/servo_id.py fit step_j5.csv

What it does (the same procedure as the course's Lab 5 and Lab 7 code):
1. validates the plan before anything moves (one joint, |cmd| <= --max-speed, which
   can never exceed 1 rad/s, zero net motion, bounded duration) and prints it;
2. asks you to type YES;
3. switches scaled_joint_trajectory_controller -> forward_velocity_controller;
4. on every /joint_states message (~500 Hz) publishes the plan's command to
   /forward_velocity_controller/commands and logs t, cmd1..6, qd1..6, q1..6;
5. aborts to zero if the tested joint leaves +-0.5 rad of its start, another joint
   moves, or joint states stop for 0.1 s;
6. always ends by sending zeros five times and switching back to
   scaled_joint_trajectory_controller, also after Ctrl+C or an error.

--dry-run does steps 1-2 only and never touches the robot. Start with the smallest
steps (0.1 rad/s) on a wrist joint (4, 5 or 6 -> --joint 3, 4 or 5).
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ur7e_bench.hardware import (  # noqa: E402
    HARD_SPEED_CAP, JOINT_ORDER, LOG_HEADER, TRAJECTORY_CONTROLLER, VELOCITY_CONTROLLER,
    VELOCITY_TOPIC, PlanError, StepLimits, StepTestRunner, load_plan, reorder, write_csv,
)


def describe(runner: StepTestRunner) -> str:
    j, t, c = runner.joint, runner.t_plan, runner.cmd_plan[:, runner.joint]
    net = float(np.sum(c * np.diff(t, append=t[-1] + (t[-1] - t[-2]))))
    reach = float(np.max(np.abs(np.cumsum(c * np.diff(t, append=t[-1])))))
    return (f"joint {j} ({JOINT_ORDER[j]}), {t[-1]:.1f} s, peak {np.abs(c).max():.2f} rad/s, "
            f"largest excursion {reach:.3f} rad ({np.degrees(reach):.1f} deg), net {net:+.4f} rad")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True, help="CSV from servo_id.py plan")
    ap.add_argument("--out", help="log CSV to write (required unless --dry-run)")
    ap.add_argument("--max-speed", type=float, default=0.4,
                    help=f"largest allowed command, rad/s (default 0.4, never above {HARD_SPEED_CAP})")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the plan; do not move")
    args = ap.parse_args()

    try:
        limits = StepLimits(max_speed=min(args.max_speed, HARD_SPEED_CAP))
        t_plan, cmd_plan = load_plan(args.plan)
        runner = StepTestRunner(t_plan, cmd_plan, limits)
    except PlanError as e:
        print(f"PLAN REJECTED, nothing sent: {e}")
        return 2
    print("plan OK:", describe(runner))
    if args.dry_run:
        print("dry run: robot not touched")
        return 0
    if not args.out:
        print("--out is required for a real run")
        return 2
    if input("Staff present, workspace clear, hand on the E-stop? Type YES to run: ").strip() != "YES":
        print("not confirmed; nothing sent")
        return 1

    import rclpy                                   # only available in the lab container
    from controller_manager_msgs.srv import SwitchController
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    class StepTest(Node):
        def __init__(self):
            super().__init__("ur7e_benchmark_step_test")
            self.pub = self.create_publisher(Float64MultiArray, VELOCITY_TOPIC, 10)
            self.switch_cli = self.create_client(SwitchController, "/controller_manager/switch_controller")
            self.create_subscription(JointState, "/joint_states", self.cb, 10)
            self.create_timer(0.02, self.watchdog)
            self.t0 = None
            self.started = False
            self.last_wall = time.monotonic()   # wall time of the last joint state

        def send(self, u):
            msg = Float64MultiArray()
            msg.data = [float(x) for x in u]
            self.pub.publish(msg)

        def switch(self, activate, deactivate) -> bool:
            if not self.switch_cli.wait_for_service(timeout_sec=5.0):
                self.get_logger().error("controller_manager switch service not available")
                return False
            req = SwitchController.Request()
            req.activate_controllers = [activate]
            req.deactivate_controllers = [deactivate]
            req.strictness = SwitchController.Request.STRICT
            req.activate_asap = True
            fut = self.switch_cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
            ok = fut.result() is not None and fut.result().ok
            self.get_logger().info(f"switch to {activate}: {'OK' if ok else 'FAILED'}")
            return ok

        def cb(self, msg):
            if not self.started:
                return
            t_abs = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            if self.t0 is None:
                self.t0 = t_abs
            self.last_wall = time.monotonic()
            u = runner.step(t_abs - self.t0, reorder(msg.name, msg.position), reorder(msg.name, msg.velocity))
            self.send(u)

        def watchdog(self):
            """Runs every 20 ms: if joint states stop arriving, abort and command zero."""
            if not self.started:
                return
            gap = time.monotonic() - self.last_wall
            if gap > limits.stale_s:
                runner.abort(f"no joint states for {gap:.3f} s")
            if runner.status.startswith("aborted"):
                self.send(np.zeros(6))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = StepTest()
    switched = False
    try:
        switched = node.switch(VELOCITY_CONTROLLER, TRAJECTORY_CONTROLLER)
        if not switched:
            print("could not activate the velocity controller; nothing sent")
            return 1
        node.last_wall = time.monotonic()
        node.started = True
        print("running ... Ctrl+C stops it (the arm is commanded to zero)")
        while rclpy.ok() and (runner.status in ("running", "settling")):
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        runner.abort("Ctrl+C")
    finally:
        node.started = False
        for _ in range(5):
            node.send(np.zeros(6))
            time.sleep(0.02)
        if switched:
            node.switch(TRAJECTORY_CONTROLLER, VELOCITY_CONTROLLER)
        node.destroy_node()
        rclpy.try_shutdown()
        write_csv(args.out, LOG_HEADER, runner.rows)
        print(f"status: {runner.status}; wrote {args.out} ({len(runner.rows)} rows)")
    return 0 if runner.status == "done" else 1


if __name__ == "__main__":
    sys.exit(main())