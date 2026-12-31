#!/usr/bin/env python3
"""3D weaving flight driver for the Shahed-style delta-wing target UAV."""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool


class AerialTargetDriver(Node):
    def __init__(self) -> None:
        super().__init__("aerial_target_driver")
        self.declare_parameter("speed", 8.0)
        self.declare_parameter("orbit_radius", 32.0)
        self.declare_parameter("vz_amp", 2.0)
        self.declare_parameter("vz_omega", 0.45)
        self.declare_parameter("turn_dir", 1.0)
        self.declare_parameter("cmd_topic", "/aerial_target/cmd_vel")
        self.declare_parameter("neutralized_topic", "")

        cmd_topic = str(self.get_parameter("cmd_topic").value)
        neut_topic = str(self.get_parameter("neutralized_topic").value)
        self.neutralized = False
        if neut_topic:
            self.create_subscription(Bool, neut_topic, self._on_neut, 10)
        self.pub = self.create_publisher(Twist, cmd_topic, 10)
        self.start_time = self.get_clock().now()
        self.timer = self.create_timer(0.05, self._tick)
        self.get_logger().info(f"AerialTargetDriver ready ({cmd_topic})")

    def _on_neut(self, msg: Bool) -> None:
        if msg.data and not self.neutralized:
            self.neutralized = True
            self.get_logger().info("Target neutralized -> plummeting out of sky!")

    def _tick(self) -> None:
        if self.neutralized:
            msg = Twist()
            msg.linear.z = -18.0
            self.pub.publish(msg)
            return
        t = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9
        speed = float(self.get_parameter("speed").value)
        radius = max(10.0, float(self.get_parameter("orbit_radius").value))
        vz_amp = float(self.get_parameter("vz_amp").value)
        vz_omega = float(self.get_parameter("vz_omega").value)
        turn_dir = float(self.get_parameter("turn_dir").value)

        # Gentle S-weave around a nominal orbit radius so the UAV stays inside the arena
        yaw_rate = turn_dir * ((speed / radius) + 0.14 * math.sin(0.35 * t))
        vz = turn_dir * vz_amp * math.cos(vz_omega * t)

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
