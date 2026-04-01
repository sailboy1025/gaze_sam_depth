"""Fast red color segmentation + point cloud localization with green visualization."""

import importlib
from typing import Any

from geometry_msgs.msg import PoseStamped, TransformStamped, Vector3
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from scipy.spatial.transform import Rotation as R
import time
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


class ObjectLocalizationNode(Node):
    """
    Subscribe to RGB image + gaze point + point cloud.
    Do red color threshold around gaze point.
    Visualize with green overlay.
    Return 3D centroid of detected red pixels.
    """

    def __init__(self, visualize: bool = True) -> None:
        super().__init__('object_localization')

        self.declare_parameter('image_topic', '/zed/zed_node/rgb/color/rect/image')
        self.declare_parameter('gaze_topic', '/gaze_pixel')
        self.declare_parameter('pointcloud_topic', '/zed/zed_node/point_cloud/cloud_registered')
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
        
        # Color threshold parameters for RED
        self.declare_parameter('red_h_min', 0)
        self.declare_parameter('red_h_max', 20)
        self.declare_parameter('red_h_min2', 170)
        self.declare_parameter('red_h_max2', 180)
        self.declare_parameter('red_s_min', 100)
        self.declare_parameter('red_s_max', 255)
        self.declare_parameter('red_v_min', 50)
        self.declare_parameter('red_v_max', 255)
        
        # Search window around gaze point
        self.declare_parameter('gaze_window_size', 100)
        self.declare_parameter('max_point_samples', 3000)
        self.declare_parameter('min_valid_points', 30)
        self.declare_parameter('center_filter_alpha', 0.35)
        self.declare_parameter('hold_last_center_sec', 0.3)
        
        image_topic = self.get_parameter('image_topic').value
        gaze_topic = self.get_parameter('gaze_topic').value
        pointcloud_topic = self.get_parameter('pointcloud_topic').value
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
        self._gaze_window_size = int(self.get_parameter('gaze_window_size').value)
        self._max_point_samples = int(self.get_parameter('max_point_samples').value)
        self._min_valid_points = int(self.get_parameter('min_valid_points').value)
        self._center_filter_alpha = float(self.get_parameter('center_filter_alpha').value)
        self._hold_last_center_sec = float(self.get_parameter('hold_last_center_sec').value)
        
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
        self._filtered_centroid: np.ndarray | None = None
        self._last_centroid_publish_time = 0.0
        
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
        self._tf_broadcaster = TransformBroadcaster(self) if self._publish_centroid_tf else None
        self._tf_buffer = Buffer() if self._publish_centroid_tf else None
        self._tf_listener = TransformListener(self._tf_buffer, self) if self._publish_centroid_tf else None
        
        self.get_logger().info(
            f'ObjectLocalization started. image={image_topic} gaze={gaze_topic} '
            f'pointcloud={pointcloud_topic} visualize={self._visualize} '
            f'centroid_topic={centroid_topic} publish_centroid_tf={self._publish_centroid_tf} '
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

    def _robust_center(self, points_xyz: list[tuple[float, float, float]]) -> np.ndarray | None:
        """Reject outliers using robust distance-to-median, then return mean center."""
        if not points_xyz:
            return None

        pts = np.asarray(points_xyz, dtype=np.float32)
        if pts.shape[0] == 1:
            return pts[0]

        med = np.median(pts, axis=0)
        d = np.linalg.norm(pts - med, axis=1)
        d_med = float(np.median(d))
        mad = float(np.median(np.abs(d - d_med)))

        if mad > 1e-6:
            sigma = 1.4826 * mad
            keep_mask = d <= (d_med + 3.0 * sigma)
        else:
            # Fallback when MAD is near zero; keep most inliers.
            keep_mask = d <= np.percentile(d, 80)

        inliers = pts[keep_mask]
        if inliers.shape[0] < max(1, self._min_valid_points // 2):
            inliers = pts

        return np.mean(inliers, axis=0)

    def _process(self) -> None:
        """
        Main processing: red segmentation + point cloud localization.
        """
        start_time = time.time()
        
        image = self._latest_rgb_image.copy()
        gaze_x, gaze_y = self._latest_gaze
        
        # Red color threshold in HSV
        hsv = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2HSV)
        
        red_h_min = int(self.get_parameter('red_h_min').value)
        red_h_max = int(self.get_parameter('red_h_max').value)
        red_h_min2 = int(self.get_parameter('red_h_min2').value)
        red_h_max2 = int(self.get_parameter('red_h_max2').value)
        red_s_min = int(self.get_parameter('red_s_min').value)
        red_s_max = int(self.get_parameter('red_s_max').value)
        red_v_min = int(self.get_parameter('red_v_min').value)
        red_v_max = int(self.get_parameter('red_v_max').value)
        
        lower_red1 = np.array([red_h_min, red_s_min, red_v_min])
        upper_red1 = np.array([red_h_max, red_s_max, red_v_max])
        lower_red2 = np.array([red_h_min2, red_s_min, red_v_min])
        upper_red2 = np.array([red_h_max2, red_s_max, red_v_max])
        
        mask1 = self._cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = self._cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = mask1 | mask2
        
        # Restrict to gaze window
        x_min = max(0, gaze_x - self._gaze_window_size)
        x_max = min(image.shape[1], gaze_x + self._gaze_window_size)
        y_min = max(0, gaze_y - self._gaze_window_size)
        y_max = min(image.shape[0], gaze_y + self._gaze_window_size)
        
        local_mask = red_mask[y_min:y_max, x_min:x_max]
        
        # Find red pixels in local window
        red_pixels_local = np.where(local_mask > 0)
        red_pixels_global = (
            red_pixels_local[0] + y_min,
            red_pixels_local[1] + x_min,
        )
        
        # Get 3D points from cloud
        centroid = None
        valid_points_count = 0
        now_sec = time.time()
        if len(red_pixels_global[0]) > 0:
            cloud_w = int(self._latest_pointcloud.width)
            cloud_h = int(self._latest_pointcloud.height)
            if cloud_w > 0 and cloud_h > 0:
                scale_x = cloud_w / float(self._image_width)
                scale_y = cloud_h / float(self._image_height)

                py_all = red_pixels_global[0]
                px_all = red_pixels_global[1]
                sample_count = len(py_all)
                if sample_count > self._max_point_samples:
                    # Uniformly subsample to keep runtime predictable.
                    idxs = np.linspace(0, sample_count - 1, self._max_point_samples, dtype=np.int32)
                    py_all = py_all[idxs]
                    px_all = px_all[idxs]

                linear_indices = []
                for py, px in zip(py_all, px_all):
                    u = int(px * scale_x)
                    v = int(py * scale_y)
                    if 0 <= u < cloud_w and 0 <= v < cloud_h:
                        linear_indices.append(v * cloud_w + u)

                if linear_indices:
                    sampled_points = point_cloud2.read_points(
                        self._latest_pointcloud,
                        field_names=('x', 'y', 'z'),
                        skip_nans=False,
                        uvs=linear_indices,
                    )

                    valid_3d_points = []
                    for pt in sampled_points:
                        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
                        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and 0.0 < z < 10.0:
                            valid_3d_points.append((x, y, z))
                    valid_points_count = len(valid_3d_points)

                    if valid_points_count >= max(1, self._min_valid_points):
                        raw_center = self._robust_center(valid_3d_points)
                        if raw_center is not None:
                            alpha = max(0.0, min(1.0, self._center_filter_alpha))
                            if self._filtered_centroid is None:
                                self._filtered_centroid = raw_center
                            else:
                                self._filtered_centroid = (
                                    alpha * raw_center + (1.0 - alpha) * self._filtered_centroid
                                )
                            centroid = self._filtered_centroid
                            self._last_centroid_publish_time = now_sec
                    elif (
                        self._filtered_centroid is not None
                        and (now_sec - self._last_centroid_publish_time) <= self._hold_last_center_sec
                    ):
                        # Briefly hold previous centroid across short depth dropouts.
                        centroid = self._filtered_centroid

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
        
        # Visualization: overlay green on detected red pixels
        if self._visualize:
            viz_image = image.copy()
            # Draw green where red was detected
            viz_image[red_mask > 0] = [0, 255, 0]  # BGR green
            
            # Draw gaze point as red circle
            self._cv2.circle(viz_image, (gaze_x, gaze_y), 10, (0, 0, 255), 2)
            
            # Draw window rectangle
            self._cv2.rectangle(
                viz_image,
                (x_min, y_min),
                (x_max, y_max),
                (255, 255, 0),  # BGR cyan
                2,
            )
            
            # Draw 3D centroid projection if available
            if centroid is not None:
                status_text = (
                    f'3D Centroid:({centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}) '
                    f'red={len(red_pixels_global[0])} valid3d={valid_points_count}'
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
            f'Process: red={len(red_pixels_global[0])}, valid3d={valid_points_count}, '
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
