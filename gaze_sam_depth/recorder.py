import csv
import os

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import Float32

from message_filters import Subscriber, ApproximateTimeSynchronizer


class DataLogger(Node):

    def __init__(self):
        super().__init__("data_logger")

        self.csv_path = "teleop_log.csv"

        new_file = not os.path.exists(self.csv_path)

        self.csv_file = open(self.csv_path, "a", newline="")
        self.writer = csv.writer(self.csv_file)

        if new_file:
            self.writer.writerow([
                "ros_time",

                "target_x",
                "target_y",
                "target_z",

                "gain",

                "tool_x",
                "tool_y",
                "tool_z",
                "tool_qx",
                "tool_qy",
                "tool_qz",
                "tool_qw",

                "tag_x",
                "tag_y",
                "tag_z",
                "tag_qx",
                "tag_qy",
                "tag_qz",
                "tag_qw",
            ])

        self.target_sub = Subscriber(
            self,
            PointStamped,
            "/target_centroid"
        )

        self.gain_sub = Subscriber(
            self,
            Float32,
            "/gc_potential_field/gain"
        )

        self.tool_sub = Subscriber(
            self,
            PoseStamped,
            "/right/manip/measured/tool_int_pose"
        )

        self.tag_sub = Subscriber(
            self,
            PoseStamped,
            "/tag_pose"
        )

        self.sync = ApproximateTimeSynchronizer(
            [
                self.target_sub,
                self.gain_sub,
                self.tool_sub,
                self.tag_sub
            ],
            queue_size=100,
            slop=0.05
        )

        self.sync.registerCallback(self.callback)

        self.get_logger().info("CSV logger started")

    def callback(
        self,
        target_msg,
        gain_msg,
        tool_msg,
        tag_msg
    ):

        t = tool_msg.header.stamp.sec + \
            tool_msg.header.stamp.nanosec * 1e-9

        self.writer.writerow([
            t,

            target_msg.point.x,
            target_msg.point.y,
            target_msg.point.z,

            gain_msg.data,

            tool_msg.pose.position.x,
            tool_msg.pose.position.y,
            tool_msg.pose.position.z,
            tool_msg.pose.orientation.x,
            tool_msg.pose.orientation.y,
            tool_msg.pose.orientation.z,
            tool_msg.pose.orientation.w,

            tag_msg.pose.position.x,
            tag_msg.pose.position.y,
            tag_msg.pose.position.z,
            tag_msg.pose.orientation.x,
            tag_msg.pose.orientation.y,
            tag_msg.pose.orientation.z,
            tag_msg.pose.orientation.w,
        ])

        self.csv_file.flush()

    def destroy_node(self):
        self.csv_file.close()
        super().destroy_node()


def main():
    rclpy.init()

    node = DataLogger()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()