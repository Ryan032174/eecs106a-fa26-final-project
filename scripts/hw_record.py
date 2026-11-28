"""Record /joint_states from the lab UR7e to CSV (nothing moves; read-only).

Run inside the lab's ros2 container, with `ros2 run ur7e_utils enable_comms`
running in another terminal:

    python3 scripts/hw_record.py --out ~/lab/joint_states.csv
    (stop with Ctrl+C; the file is written on exit)

Columns: t (s since first sample, from message stamps), q1..q6 (rad), qd1..qd6
(rad/s), effort1..effort6 (driver units), joints in JOINT_ORDER. Use it to log
any run (e.g. a class trajectory-controller run) or the arm at rest for noise.
Prints the sample rate and the largest gap between messages when it stops.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ur7e_bench.hardware import STATE_HEADER, reorder, write_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="CSV file to write")
    args = ap.parse_args()

    import rclpy                                   # only available in the lab container
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState

    rows = []

    class Recorder(Node):
        def __init__(self):
            super().__init__("ur7e_benchmark_recorder")
            self.create_subscription(JointState, "/joint_states", self.cb, 100)
            self.t0 = None

        def cb(self, msg):
            t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            if self.t0 is None:
                self.t0 = t
                self.get_logger().info("recording /joint_states ... Ctrl+C to stop")
            eff = msg.effort if len(msg.effort) == len(msg.name) else [0.0] * len(msg.name)
            rows.append(np.concatenate([[t - self.t0], reorder(msg.name, msg.position),
                                        reorder(msg.name, msg.velocity), reorder(msg.name, eff)]))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Recorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        write_csv(args.out, STATE_HEADER, rows)
        if len(rows) > 1:
            t = np.array([r[0] for r in rows])
            print(f"wrote {args.out}: {len(rows)} samples, {t[-1]:.1f} s, "
                  f"{(len(t) - 1) / t[-1]:.1f} Hz, largest gap {1e3 * np.diff(t).max():.1f} ms")
        else:
            print(f"wrote {args.out}: {len(rows)} samples (no data: is enable_comms running?)")
    return 0


if __name__ == "__main__":
    sys.exit(main())