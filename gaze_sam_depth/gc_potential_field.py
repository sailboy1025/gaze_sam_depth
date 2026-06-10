"""Potential-field style gain from nearby point cloud and end-effector pose."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Float32
from tf2_ros import Buffer, TransformException, TransformListener


class GCPotentialFieldNode(Node):
    """Compute a smooth gain from the closest point in the nearby cloud."""

    def __init__(self) -> None:
        super().__init__('gc_potential_field')

        self.declare_parameter('nearby_pointcloud_topic', '/object_localization/nearby_pointcloud')
        self.declare_parameter('ee_pose_topic', '/right/manip/measured/tool_int_pose')
        self.declare_parameter('gain_topic', '/gc_potential_field/gain')
        self.declare_parameter('distance_topic', '/gc_potential_field/min_distance')

        self.declare_parameter('near_dist', 0.04)
        self.declare_parameter('far_dist', 0.20)
        self.declare_parameter('min_scale', 0.1)
        self.declare_parameter('max_scale', 1.0)
        self.declare_parameter('k', 0.07)

        self.declare_parameter('stale_timeout_sec', 0.5)
        self.declare_parameter('frame_aliases', ['world:map'])
        self.declare_parameter('tf_warn_interval_sec', 2.0)
        self.declare_parameter('fixed_cloud_frame', '')
        self.declare_parameter('fixed_ee_frame', '')

        nearby_pointcloud_topic = str(self.get_parameter('nearby_pointcloud_topic').value)
        ee_pose_topic = str(self.get_parameter('ee_pose_topic').value)
        gain_topic = str(self.get_parameter('gain_topic').value)
        distance_topic = str(self.get_parameter('distance_topic').value)

        self._stale_timeout_sec = max(0.05, float(self.get_parameter('stale_timeout_sec').value))
        self._frame_aliases = self._parse_frame_aliases(self.get_parameter('frame_aliases').value)
        self._tf_warn_interval_sec = max(0.1, float(self.get_parameter('tf_warn_interval_sec').value))
        self._fixed_cloud_frame = str(self.get_parameter('fixed_cloud_frame').value).strip()
        self._fixed_ee_frame = str(self.get_parameter('fixed_ee_frame').value).strip()

        self._validate_scale_params(
            float(self.get_parameter('near_dist').value),
            float(self.get_parameter('far_dist').value),
            float(self.get_parameter('min_scale').value),
            float(self.get_parameter('max_scale').value),
        )

        self._latest_cloud: Optional[PointCloud2] = None
        self._latest_ee_pos: Optional[np.ndarray] = None
        self._latest_ee_frame: str = ''
        self._last_cloud_t: float = 0.0
        self._last_ee_t: float = 0.0
        self._last_tf_warn_t: float = 0.0

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.create_subscription(PointCloud2, nearby_pointcloud_topic, self._cloud_cb, 10)
        self.create_subscription(PoseStamped, ee_pose_topic, self._ee_cb, 10)

        self._gain_pub = self.create_publisher(Float32, gain_topic, 10)
        self._distance_pub = self.create_publisher(Float32, distance_topic, 10)

        self.get_logger().info(
            'gc_potential_field started: '
            f'cloud={nearby_pointcloud_topic}, ee={ee_pose_topic}, '
            f'gain={gain_topic}, distance={distance_topic}, '
            f'near_dist={self.get_parameter("near_dist").value:.3f}, '
            f'far_dist={self.get_parameter("far_dist").value:.3f}, '
            f'min_scale={self.get_parameter("min_scale").value:.3f}, '
            f'max_scale={self.get_parameter("max_scale").value:.3f}, '
            f'k={self.get_parameter("k").value:.3f}, '
            f'frame_aliases={self._frame_aliases}',
        )

    def _cloud_cb(self, msg: PointCloud2) -> None:
        self._latest_cloud = msg
        self._last_cloud_t = self.get_clock().now().nanoseconds * 1e-9
        self._maybe_publish()

    def _ee_cb(self, msg: PoseStamped) -> None:
        self._latest_ee_pos = np.array(
            [
                float(msg.pose.position.x),
                float(msg.pose.position.y),
                float(msg.pose.position.z),
            ],
            dtype=np.float64,
        )
        self._latest_ee_frame = self._normalize_frame_id(str(msg.header.frame_id).strip())
        self._last_ee_t = self.get_clock().now().nanoseconds * 1e-9
        self._maybe_publish()

    def _parse_frame_aliases(self, aliases_param: object) -> dict[str, str]:
        aliases: dict[str, str] = {}
        if not isinstance(aliases_param, (list, tuple)):
            return aliases

        for item in aliases_param:
            text = str(item).strip()
            if ':' not in text:
                continue
            source, target = text.split(':', 1)
            source = source.strip()
            target = target.strip()
            if source and target:
                aliases[source] = target
        return aliases

    def _normalize_frame_id(self, frame_id: str) -> str:
        cleaned = frame_id.strip().lstrip('/')
        if not cleaned:
            return cleaned
        return self._frame_aliases.get(cleaned, cleaned)

    def _maybe_publish(self) -> None:
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if self._latest_cloud is None or self._latest_ee_pos is None:
            return
        if (now_sec - self._last_cloud_t) > self._stale_timeout_sec:
            return
        if (now_sec - self._last_ee_t) > self._stale_timeout_sec:
            return

        cloud_frame = self._fixed_cloud_frame or self._latest_cloud.header.frame_id
        points_in_map = self._cloud_to_map_frame(cloud_frame)
        if points_in_map is None or points_in_map.shape[0] == 0:
            self.get_logger().warn('Failed to transform point cloud to map frame')
            return

        distances = np.linalg.norm(points_in_map - self._latest_ee_pos[None, :], axis=1)
        d = float(np.min(distances))
        d_max = float(np.max(distances))
        d_mean = float(np.mean(distances))
        near_dist, far_dist, min_scale, max_scale, k = self._read_scale_params()
        gain = self.compute_scale(d, near_dist, far_dist, min_scale, max_scale, k)

        points_min = points_in_map.min(axis=0)
        points_max = points_in_map.max(axis=0)

        gain_msg = Float32()
        gain_msg.data = float(gain)
        self._gain_pub.publish(gain_msg)

        distance_msg = Float32()
        distance_msg.data = float(d)
        self._distance_pub.publish(distance_msg)

        self.get_logger().info(
            f'EE pos={self._latest_ee_pos} | '
            f'Points: {points_in_map.shape[0]} pts | '
            f'Cloud range: [{points_min[0]:.3f}, {points_max[0]:.3f}], '
            f'[{points_min[1]:.3f}, {points_max[1]:.3f}], '
            f'[{points_min[2]:.3f}, {points_max[2]:.3f}] | '
            f'Distances: d_min={d:.4f}m, d_mean={d_mean:.4f}m, d_max={d_max:.4f}m | '
            f'gain={gain:.3f} (near_dist={near_dist:.3f}, far_dist={far_dist:.3f}, '
            f'min_scale={min_scale:.3f}, max_scale={max_scale:.3f}, k={k:.3f})'
        )

    def _cloud_to_map_frame(self, cloud_frame: str) -> np.ndarray | None:
        """Transform all point cloud points from cloud frame to map frame."""
        if self._latest_cloud is None:
            return None
        
        points = self._cloud_xyz_array(self._latest_cloud)
        if points is None or points.shape[0] == 0:
            return None

        cloud_frame = self._normalize_frame_id(cloud_frame)
        map_frame = 'map'

        if not cloud_frame or cloud_frame == map_frame:
            return points

        try:
            tf_msg = self._tf_buffer.lookup_transform(
                map_frame, cloud_frame, self._latest_cloud.header.stamp
            )
        except TransformException as exc:
            self._warn_tf_issue(cloud_frame, map_frame, exc)
            return None

        trans = tf_msg.transform.translation
        rot = tf_msg.transform.rotation
        t = np.array([float(trans.x), float(trans.y), float(trans.z)], dtype=np.float64)
        q = np.array([float(rot.x), float(rot.y), float(rot.z), float(rot.w)], dtype=np.float64)
        rotation_matrix = R.from_quat(q)
        return rotation_matrix.apply(points) + t[None, :]

    def _warn_tf_issue(self, src_frame: str, dst_frame: str, exc: Exception) -> None:
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if (now_sec - self._last_tf_warn_t) < self._tf_warn_interval_sec:
            return

        self._last_tf_warn_t = now_sec
        self.get_logger().warn(
            f'Cannot transform {src_frame} -> {dst_frame}: {exc}. '
            'Frames are likely in different TF trees. Publish a static/dynamic '
            f'transform between {src_frame} and {dst_frame}.',
        )

    def _cloud_xyz_array(self, cloud: PointCloud2) -> np.ndarray | None:
        points = point_cloud2.read_points(
            cloud,
            field_names=('x', 'y', 'z'),
            skip_nans=False,
        )

        points = np.asarray(points)
        if points.size == 0:
            return None

        if points.dtype.names:
            xyz = np.column_stack(
                (
                    np.asarray(points['x'], dtype=np.float64),
                    np.asarray(points['y'], dtype=np.float64),
                    np.asarray(points['z'], dtype=np.float64),
                ),
            )
        else:
            xyz = np.asarray(points, dtype=np.float64)

        if xyz.ndim == 1:
            xyz = xyz.reshape(1, -1)

        valid_mask = np.isfinite(xyz).all(axis=1)
        xyz = xyz[valid_mask]
        if xyz.shape[0] == 0:
            return None

        return xyz

    def _read_scale_params(self) -> tuple[float, float, float, float, float]:
        near_dist = float(self.get_parameter('near_dist').value)
        far_dist = float(self.get_parameter('far_dist').value)
        min_scale = float(self.get_parameter('min_scale').value)
        max_scale = float(self.get_parameter('max_scale').value)
        k = float(self.get_parameter('k').value)
        self._validate_scale_params(near_dist, far_dist, min_scale, max_scale)
        return near_dist, far_dist, min_scale, max_scale, k

    def _validate_scale_params(
        self,
        near_dist: float,
        far_dist: float,
        min_scale: float,
        max_scale: float,
    ) -> None:
        if near_dist >= far_dist:
            raise ValueError('near_dist must be less than far_dist.')
        if min_scale > max_scale:
            raise ValueError('min_scale must be less than or equal to max_scale.')

    def compute_scale(
        self,
        dist: float,
        near_dist: float,
        far_dist: float,
        min_scale: float,
        max_scale: float,
        k: float,
    ) -> float:
        """Matches the provided GDScript formula exactly."""
        mid = (near_dist + far_dist) / 2.0
        x = dist - mid
        s = min_scale + (max_scale - min_scale) * 1.0 / (1.0 + math.exp(-k * x))
        return s


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GCPotentialFieldNode()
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