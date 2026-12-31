#!/usr/bin/env python3
"""3D weaving flight driver for the Shahed-style delta-wing target UAV."""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class AerialTargetDriver(Node):
    def __init__(self) -> None:
        super().__init__("aerial_target_driver")
        self.declare_parameter("speed", 8.0)
        self.declare_parameter("orbit_radius", 32.0)
        self.declare_parameter("vz_amp", 2.0)
        self.declare_parameter("vz_omega", 0.45)

        self.pub = self.create_publisher(Twist, "/aerial_target/cmd_vel", 10)
        self.start_time = self.get_clock().now()
        self.timer = self.create_timer(0.05, self._tick)
        self.get_logger().info("AerialTargetDriver ready (3D weaving Shahed orbit)")

    def _tick(self) -> None:
        t = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9
        speed = float(self.get_parameter("speed").value)
        radius = max(10.0, float(self.get_parameter("orbit_radius").value))
        vz_amp = float(self.get_parameter("vz_amp").value)
        vz_omega = float(self.get_parameter("vz_omega").value)

        # Gentle S-weave around a nominal orbit radius so the UAV stays inside the arena
        yaw_rate = (speed / radius) + 0.14 * math.sin(0.35 * t)
        vz = vz_amp * math.cos(vz_omega * t)

        msg = Twist()
        msg.linear.x = speed
        msg.linear.y = 0.0
        msg.linear.z = vz
        msg.angular.z = yaw_rate
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AerialTargetDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
