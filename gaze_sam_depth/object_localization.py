"""Gaze-driven KD-tree point cloud localization with green visualization."""

import importlib
import struct
from typing import Any

from geometry_msgs.msg import PoseStamped, TransformStamped, Vector3
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
import time
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


class ObjectLocalizationNode(Node):
    """
    Subscribe to RGB image + gaze point + point cloud.
    Visualize with green overlay.
    Return 3D centroid of the valid seed point near gaze.
    """

    def __init__(self, visualize: bool = True) -> None:
        super().__init__('object_localization')

        self.declare_parameter('image_topic', '/zed/zed_node/rgb/color/rect/image')
        self.declare_parameter('gaze_topic', '/gaze_pixel')
        self.declare_parameter('pointcloud_topic', '/zed/zed_node/point_cloud/cloud_registered')
        self.declare_parameter(
            'nearby_pointcloud_topic',
            '/object_localization/nearby_pointcloud',
        )
        self.declare_parameter(
            'nearby_pointcloud_viz_topic',
            '/object_localization/nearby_pointcloud_viz',
        )
        self.declare_parameter('visualize_topic', '/object_localization/visualization')
        self.declare_parameter('centroid_topic', '/object_localization/centroid')
        self.declare_parameter('center_3d_topic', '')  # legacy compatibility
        self.declare_parameter('gaze_coordinates_are_normalized', True)
        self.declare_parameter('publish_centroid_tf', True)
        self.declare_parameter('centroid_parent_frame', 'zed_left_camera_frame_optical')
        self.declare_parameter('centroid_child_frame', 'centroid')
        self.declare_parameter('ee_pose_topic', '/right/manip/measured/tool_int_pose')
        self.declare_parameter('publish_gc_ee_pose_tf', True)
        self.declare_parameter('gc_ee_parent_frame', 'map')
        self.declare_parameter('gc_ee_child_frame', 'gc_ee_pose')
        
        self.declare_parameter('seed_pixel_search_radius', 5)
        self.declare_parameter('search_radius_m', 0.1)
        
        image_topic = self.get_parameter('image_topic').value
        gaze_topic = self.get_parameter('gaze_topic').value
        pointcloud_topic = self.get_parameter('pointcloud_topic').value
        nearby_pointcloud_topic = self.get_parameter('nearby_pointcloud_topic').value
        nearby_pointcloud_viz_topic = self.get_parameter('nearby_pointcloud_viz_topic').value
        ee_pose_topic = self.get_parameter('ee_pose_topic').value
        visualize_topic = self.get_parameter('visualize_topic').value
        centroid_topic = str(self.get_parameter('centroid_topic').value)
        legacy_center_topic = str(self.get_parameter('center_3d_topic').value)
        if (not centroid_topic.strip()) and legacy_center_topic.strip():
            centroid_topic = legacy_center_topic
        
        self._gaze_normalized = bool(self.get_parameter('gaze_coordinates_are_normalized').value)
        self._publish_centroid_tf = bool(self.get_parameter('publish_centroid_tf').value)
        self._publish_gc_ee_pose_tf = bool(self.get_parameter('publish_gc_ee_pose_tf').value)
        self._centroid_parent_frame = str(self.get_parameter('centroid_parent_frame').value)
        self._centroid_child_frame = str(self.get_parameter('centroid_child_frame').value)
        self._gc_ee_parent_frame = str(self.get_parameter('gc_ee_parent_frame').value)
        self._gc_ee_child_frame = str(self.get_parameter('gc_ee_child_frame').value)
        self._visualize = visualize
        self._seed_pixel_search_radius = int(self.get_parameter('seed_pixel_search_radius').value)
        self._search_radius_m = float(self.get_parameter('search_radius_m').value)
        
        self._cv2: Any | None = None
        if self._visualize:
            try:
                self._cv2 = importlib.import_module('cv2')
            except ImportError:
                self.get_logger().error('OpenCV not available. Disabling visualization.')
                self._visualize = False
        
        self._latest_rgb_image: np.ndarray | None = None
        self._latest_pointcloud: PointCloud2 | None = None
        self._latest_gaze: tuple[int, int] | None = None
        self._image_width = 0
        self._image_height = 0
        
        # Subscriptions
        self._image_sub = self.create_subscription(
            Image,
            image_topic,
            self._image_callback,
            10,
        )
        self._gaze_sub = self.create_subscription(
            Vector3,
            gaze_topic,
            self._gaze_callback,
            10,
        )
        self._pointcloud_sub = self.create_subscription(
            PointCloud2,
            pointcloud_topic,
            self._pointcloud_callback,
            10,
        )
        self._ee_pose_sub = self.create_subscription(
            PoseStamped,
            ee_pose_topic,
            self._ee_pose_callback,
            10,
        )
        
        # Publications
        self._viz_pub = self.create_publisher(Image, visualize_topic, 1)
        self._centroid_pub = self.create_publisher(Vector3, centroid_topic, 1)
        self._nearby_pointcloud_pub = self.create_publisher(
            PointCloud2,
            nearby_pointcloud_topic,
            1,
        )
        self._nearby_pointcloud_viz_pub = self.create_publisher(
            PointCloud2,
            nearby_pointcloud_viz_topic,
            1,
        )
        self._tf_broadcaster = TransformBroadcaster(self) if self._publish_centroid_tf else None
        self._tf_buffer = Buffer() if self._publish_centroid_tf else None
        self._tf_listener = TransformListener(self._tf_buffer, self) if self._publish_centroid_tf else None
        
        self.get_logger().info(
            f'ObjectLocalization started. image={image_topic} gaze={gaze_topic} '
            f'pointcloud={pointcloud_topic} visualize={self._visualize} '
            f'centroid_topic={centroid_topic} publish_centroid_tf={self._publish_centroid_tf} '
            f'nearby_pointcloud_topic={nearby_pointcloud_topic} '
            f'nearby_pointcloud_viz_topic={nearby_pointcloud_viz_topic} '
            f'search_radius_m={self._search_radius_m:.3f} '
            f'centroid_frame={self._centroid_parent_frame if self._centroid_parent_frame else "<pointcloud_frame>"} '
            f'publish_gc_ee_pose_tf={self._publish_gc_ee_pose_tf} '
            f'gc_ee={self._gc_ee_parent_frame}->{self._gc_ee_child_frame}'
        )

    def _image_callback(self, msg: Image) -> None:
        """Store latest RGB image."""
        self._image_width = msg.width
        self._image_height = msg.height
        
        # Convert ROS Image to numpy
        try:
            import cv2
            # Handle different encodings
            if msg.encoding == 'rgb8':
                data = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    (msg.height, msg.width, 3)
                )
                self._latest_rgb_image = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
            elif msg.encoding == 'bgr8':
                self._latest_rgb_image = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    (msg.height, msg.width, 3)
                )
            elif msg.encoding == 'bgra8':
                data = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    (msg.height, msg.width, 4)
                )
                self._latest_rgb_image = cv2.cvtColor(data, cv2.COLOR_BGRA2BGR)
            elif msg.encoding == 'rgba8':
                data = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    (msg.height, msg.width, 4)
                )
                self._latest_rgb_image = cv2.cvtColor(data, cv2.COLOR_RGBA2BGR)
            else:
                self.get_logger().warn(f'Unsupported encoding: {msg.encoding}')
                return
        except Exception as e:
            self.get_logger().error(f'Failed to decode image: {e}')
            return
        
        # Process if we have all data
        if (self._latest_rgb_image is not None and 
            self._latest_gaze is not None and 
            self._latest_pointcloud is not None):
            self._process()

    def _gaze_callback(self, msg: Vector3) -> None:
        """Store latest gaze point."""
        gaze_x = float(msg.x)
        gaze_y = float(msg.y)

        if self._gaze_normalized:
            # Incoming gaze is normalized to [0, 1], scale using image size first.
            if self._image_width <= 0 or self._image_height <= 0:
                return
            px = int(gaze_x * self._image_width)
            py = int(gaze_y * self._image_height)
        else:
            px = int(gaze_x)
            py = int(gaze_y)

        px = max(0, min(self._image_width - 1, px))
        py = max(0, min(self._image_height - 1, py))
        self._latest_gaze = (px, py)

    def _pointcloud_callback(self, msg: PointCloud2) -> None:
        """Store latest point cloud."""
        self._latest_pointcloud = msg

    def _ee_pose_callback(self, msg: PoseStamped) -> None:
        if not self._publish_gc_ee_pose_tf or self._tf_broadcaster is None:
            return

        parent_frame = self._gc_ee_parent_frame.strip() or 'map'
        child_frame = self._gc_ee_child_frame.strip() or 'gc_ee_pose'

        tf_msg = TransformStamped()
        if msg.header.stamp.sec == 0 and msg.header.stamp.nanosec == 0:
            tf_msg.header.stamp = self.get_clock().now().to_msg()
        else:
            tf_msg.header.stamp = msg.header.stamp
        tf_msg.header.frame_id = parent_frame
        tf_msg.child_frame_id = child_frame
        tf_msg.transform.translation.x = float(msg.pose.position.x)
        tf_msg.transform.translation.y = float(msg.pose.position.y)
        tf_msg.transform.translation.z = float(msg.pose.position.z)
        tf_msg.transform.rotation.x = float(msg.pose.orientation.x)
        tf_msg.transform.rotation.y = float(msg.pose.orientation.y)
        tf_msg.transform.rotation.z = float(msg.pose.orientation.z)
        tf_msg.transform.rotation.w = float(msg.pose.orientation.w)
        self._tf_broadcaster.sendTransform(tf_msg)

    def _gaze_pixel_to_cloud_uv(self, gaze_x: int, gaze_y: int) -> tuple[int, int]:
        """Map an image pixel to the registered point cloud grid."""
        cloud = self._latest_pointcloud
        if cloud is None or cloud.width <= 0 or cloud.height <= 0:
            return -1, -1

        if self._image_width <= 1 or self._image_height <= 1:
            return -1, -1

        if cloud.width <= 1:
            cloud_u = 0
        else:
            cloud_u = int(round(gaze_x * (cloud.width - 1) / float(self._image_width - 1)))

        if cloud.height <= 1:
            cloud_v = 0
        else:
            cloud_v = int(round(gaze_y * (cloud.height - 1) / float(self._image_height - 1)))

        return cloud_u, cloud_v

    def _find_seed_point_from_gaze(self, gaze_x: int, gaze_y: int) -> np.ndarray | None:
        """Find a valid 3D seed point near the gaze pixel in the registered point cloud."""
        cloud = self._latest_pointcloud
        if cloud is None or cloud.width <= 0 or cloud.height <= 0:
            return None

        center_u, center_v = self._gaze_pixel_to_cloud_uv(gaze_x, gaze_y)
        if center_u < 0 or center_v < 0:
            return None

        max_radius = max(0, self._seed_pixel_search_radius)
        for pixel_radius in range(max_radius + 1):
            uvs: list[int] = []
            for dy in range(-pixel_radius, pixel_radius + 1):
                for dx in range(-pixel_radius, pixel_radius + 1):
                    if dx * dx + dy * dy > pixel_radius * pixel_radius:
                        continue
                    u = center_u + dx
                    v = center_v + dy
                    if 0 <= u < cloud.width and 0 <= v < cloud.height:
                        uvs.append(v * cloud.width + u)

            if not uvs:
                continue

            for pt in point_cloud2.read_points(
                cloud,
                field_names=('x', 'y', 'z'),
                skip_nans=False,
                uvs=uvs,
            ):
                x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and 0.0 < z < 10.0:
                    return np.array([x, y, z], dtype=np.float32)

        return None

    def _publish_nearby_pointcloud(self, seed_point: np.ndarray) -> int:
        """Publish all points within the configured radius around the seed point."""
        cloud = self._latest_pointcloud
        if cloud is None:
            return 0

        points = self._cloud_to_numpy_points(cloud)
        if points is None or points.shape[0] == 0:
            return 0

        tree = cKDTree(points)
        indices = tree.query_ball_point(seed_point.astype(np.float64), r=self._search_radius_m)
        if not indices:
            return 0

        nearby_points = points[np.asarray(indices, dtype=np.int32)]
        nearby_msg = point_cloud2.create_cloud_xyz32(cloud.header, nearby_points.tolist())
        self._nearby_pointcloud_pub.publish(nearby_msg)
        self._publish_nearby_pointcloud_viz(cloud, nearby_points, seed_point)
        return int(nearby_points.shape[0])

    def _publish_nearby_pointcloud_viz(
        self,
        cloud: PointCloud2,
        nearby_points: np.ndarray,
        seed_point: np.ndarray,
    ) -> None:
        """Publish a colored point cloud for RViz highlighting."""
        if nearby_points.size == 0:
            return

        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]

        seed_idx = int(np.argmin(np.linalg.norm(nearby_points - seed_point[None, :], axis=1)))
        colored_points: list[tuple[float, float, float, float]] = []
        for idx, pt in enumerate(nearby_points):
            if idx == seed_idx:
                rgb = self._pack_rgb_float(0, 255, 0)
            else:
                rgb = self._pack_rgb_float(255, 215, 0)
            colored_points.append((float(pt[0]), float(pt[1]), float(pt[2]), rgb))

        colored_msg = point_cloud2.create_cloud(cloud.header, fields, colored_points)
        self._nearby_pointcloud_viz_pub.publish(colored_msg)

    def _pack_rgb_float(self, r: int, g: int, b: int) -> float:
        """Pack RGB bytes into a float32 value for PointCloud2 RGB fields."""
        packed = struct.unpack('I', struct.pack('BBBB', b, g, r, 0))[0]
        return struct.unpack('f', struct.pack('I', packed))[0]

    def _cloud_to_numpy_points(self, cloud: PointCloud2) -> np.ndarray | None:
        """Convert a PointCloud2 message to an Nx3 array of finite XYZ points."""
        points_xyz: list[tuple[float, float, float]] = []
        for pt in point_cloud2.read_points(
            cloud,
            field_names=('x', 'y', 'z'),
            skip_nans=False,
        ):
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
            if np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and 0.0 < z < 10.0:
                points_xyz.append((x, y, z))

        if not points_xyz:
            return None

        return np.asarray(points_xyz, dtype=np.float32)

    def _process(self) -> None:
        """
        Main processing: gaze-to-3D seed lookup + radius-based point cloud localization.
        """
        start_time = time.time()
        
        image = self._latest_rgb_image.copy()
        gaze_x, gaze_y = self._latest_gaze

        seed_point = self._find_seed_point_from_gaze(gaze_x, gaze_y)
        centroid = seed_point
        nearby_count = 0
        if seed_point is not None:
            nearby_count = self._publish_nearby_pointcloud(seed_point)
        else:
            self.get_logger().debug(
                f'No valid 3D seed point near gaze pixel ({gaze_x}, {gaze_y}).',
            )
        valid_points_count = 1 if seed_point is not None else 0
        if centroid is not None:
            source_frame = str(self._latest_pointcloud.header.frame_id).strip()
            output_frame = self._centroid_parent_frame.strip() or source_frame
            centroid_out = self._transform_point_to_frame(centroid, source_frame, output_frame)
            if centroid_out is None:
                return

            centroid_msg = Vector3(
                x=float(centroid_out[0]),
                y=float(centroid_out[1]),
                z=float(centroid_out[2]),
            )
            self._centroid_pub.publish(centroid_msg)
            self._publish_centroid_tf_msg(centroid_out, output_frame)
        
        # Visualization: show gaze and seed status only.
        if self._visualize:
            viz_image = image.copy()
            
            # Draw gaze point as red circle
            self._cv2.circle(viz_image, (gaze_x, gaze_y), 10, (0, 0, 255), 2)
            
            # Draw centroid status if available
            if centroid is not None:
                status_text = (
                    f'Centroid(seed):({centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}) '
                    f'valid3d={valid_points_count} nearby={nearby_count}'
                )
                self._cv2.putText(
                    viz_image,
                    status_text,
                    (10, 30),
                    self._cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            
            # Publish visualization
            viz_msg = Image()
            viz_msg.header.stamp = self.get_clock().now().to_msg()
            viz_msg.height = viz_image.shape[0]
            viz_msg.width = viz_image.shape[1]
            viz_msg.encoding = 'bgr8'
            viz_msg.data = viz_image.tobytes()
            viz_msg.step = viz_image.shape[1] * 3
            self._viz_pub.publish(viz_msg)
        
        elapsed = time.time() - start_time
        self.get_logger().info(
            f'Process: seed={seed_point is not None}, nearby={nearby_count}, '
            f'valid3d={valid_points_count}, '
            f'centroid={centroid is not None}. '
            f'Time: {elapsed*1000:.1f}ms'
        )

    def _transform_point_to_frame(
        self,
        point_xyz: np.ndarray,
        source_frame: str,
        target_frame: str,
    ) -> np.ndarray | None:
        point_out = np.asarray(point_xyz, dtype=np.float64)
        if not source_frame or not target_frame or source_frame == target_frame:
            return point_out

        if self._tf_buffer is None:
            return None

        try:
            tf_msg = self._tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                Time(),
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'Cannot transform centroid {source_frame} -> {target_frame}: {exc}'
            )
            return None

        trans = tf_msg.transform.translation
        rot = tf_msg.transform.rotation
        t = np.array([float(trans.x), float(trans.y), float(trans.z)], dtype=np.float64)
        q = np.array([float(rot.x), float(rot.y), float(rot.z), float(rot.w)], dtype=np.float64)
        return R.from_quat(q).apply(point_out) + t

    def _tf_to_matrix(self, tf_msg: TransformStamped) -> np.ndarray:
        tr = tf_msg.transform.translation
        rot = tf_msg.transform.rotation
        q = np.array([float(rot.x), float(rot.y), float(rot.z), float(rot.w)], dtype=np.float64)
        t = np.array([float(tr.x), float(tr.y), float(tr.z)], dtype=np.float64)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = R.from_quat(q).as_matrix()
        mat[:3, 3] = t
        return mat

    def _publish_centroid_tf_msg(self, centroid_in_parent: np.ndarray, parent_frame: str) -> None:
        if self._tf_broadcaster is None:
            return

        if not parent_frame:
            return

        child_frame = self._centroid_child_frame.strip() or 'centroid'

        tf_msg = TransformStamped()
        tf_msg.header.stamp = self.get_clock().now().to_msg()
        tf_msg.header.frame_id = parent_frame
        tf_msg.child_frame_id = child_frame
        tf_msg.transform.translation.x = float(centroid_in_parent[0])
        tf_msg.transform.translation.y = float(centroid_in_parent[1])
        tf_msg.transform.translation.z = float(centroid_in_parent[2])
        tf_msg.transform.rotation.x = 0.0
        tf_msg.transform.rotation.y = 0.0
        tf_msg.transform.rotation.z = 0.0
        tf_msg.transform.rotation.w = 1.0
        self._tf_broadcaster.sendTransform(tf_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectLocalizationNode(visualize=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
