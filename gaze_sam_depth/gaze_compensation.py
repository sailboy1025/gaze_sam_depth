"""Distance-based compensation node that publishes a scale factor."""

from __future__ import annotations

from typing import Optional

from geometry_msgs.msg import PoseStamped, Vector3
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


class GazeCompensationNode(Node):
	"""Compute compensation scale from object center and end-effector distance."""

	def __init__(self) -> None:
		super().__init__('gaze_compensation')

		self.declare_parameter('center_3d_topic', '/object_localization/center_3d')
		self.declare_parameter('ee_pose_topic', '/right/manip/measured/tool_int_pose')
		self.declare_parameter('scale_topic', '/gaze_compensation/scale')

		self.declare_parameter('d_min', 0.10)
		self.declare_parameter('d_max', 1.00)
		self.declare_parameter('s_min', 0.30)
		self.declare_parameter('s_max', 1.00)
		self.declare_parameter('p', 1.5)

		self.declare_parameter('publish_hz', 30.0)
		self.declare_parameter('stale_timeout_sec', 0.50)

		center_topic = str(self.get_parameter('center_3d_topic').value)
		ee_pose_topic = str(self.get_parameter('ee_pose_topic').value)
		scale_topic = str(self.get_parameter('scale_topic').value)

		self._d_min = float(self.get_parameter('d_min').value)
		self._d_max = float(self.get_parameter('d_max').value)
		self._s_min = float(self.get_parameter('s_min').value)
		self._s_max = float(self.get_parameter('s_max').value)
		self._p = float(self.get_parameter('p').value)

		self._publish_hz = max(1.0, float(self.get_parameter('publish_hz').value))
		self._stale_timeout_sec = max(0.05, float(self.get_parameter('stale_timeout_sec').value))

		if self._d_max <= self._d_min:
			raise ValueError('d_max must be greater than d_min.')
		if self._p < 1.0:
			raise ValueError('p must be >= 1.0.')

		self._latest_center: Optional[np.ndarray] = None
		self._latest_ee_pos: Optional[np.ndarray] = None
		self._last_center_t: float = 0.0
		self._last_ee_t: float = 0.0

		self.create_subscription(Vector3, center_topic, self._center_cb, 10)
		self.create_subscription(PoseStamped, ee_pose_topic, self._ee_pose_cb, 10)
		self._scale_pub = self.create_publisher(Float32, scale_topic, 10)
		self._timer = self.create_timer(1.0 / self._publish_hz, self._on_timer)

		self.get_logger().info(
			'gaze_compensation started: '
			f'center={center_topic}, ee_pose={ee_pose_topic}, out={scale_topic}'
		)
		self.get_logger().info(
			f'params: d_min={self._d_min:.3f}, d_max={self._d_max:.3f}, '
			f's_min={self._s_min:.3f}, s_max={self._s_max:.3f}, p={self._p:.3f}'
		)

	def _center_cb(self, msg: Vector3) -> None:
		self._latest_center = np.array([float(msg.x), float(msg.y), float(msg.z)], dtype=np.float64)
		self._last_center_t = self.get_clock().now().nanoseconds * 1e-9

	def _ee_pose_cb(self, msg: PoseStamped) -> None:
		self._latest_ee_pos = np.array(
			[
				float(msg.pose.position.x),
				float(msg.pose.position.y),
				float(msg.pose.position.z),
			],
			dtype=np.float64,
		)
		self._last_ee_t = self.get_clock().now().nanoseconds * 1e-9

	def _compute_scale(self, d: float) -> float:
		# Use the user-provided form: s = s_min + (s_max - s_min) * ((d-d_min)/(d_max-d))^p
		# Clamp d near bounds to avoid division by zero and unstable spikes.
		eps = 1e-6
		d_eff = min(max(d, self._d_min), self._d_max - eps)
		ratio = (d_eff - self._d_min) / max(self._d_max - d_eff, eps)
		ratio = max(0.0, ratio)
		scale = self._s_min + (self._s_max - self._s_min) * (ratio ** self._p)
		return float(scale)

	def _on_timer(self) -> None:
		now_sec = self.get_clock().now().nanoseconds * 1e-9
		if self._latest_center is None or self._latest_ee_pos is None:
			return
		if (now_sec - self._last_center_t) > self._stale_timeout_sec:
			return
		if (now_sec - self._last_ee_t) > self._stale_timeout_sec:
			return

		d = float(np.linalg.norm(self._latest_center - self._latest_ee_pos))
		scale = self._compute_scale(d)

		msg = Float32()
		msg.data = float(scale)
		self._scale_pub.publish(msg)


def main(args=None) -> None:
	rclpy.init(args=args)
	node = GazeCompensationNode()
	try:
		rclpy.spin(node)
	except KeyboardInterrupt:
		pass
	finally:
		node.destroy_node()
		if rclpy.ok():
			rclpy.shutdown()


if __name__ == '__main__':
	main()
