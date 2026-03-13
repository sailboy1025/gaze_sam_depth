"""ROS2 node that returns the depth at the gaze intersection pixel."""

import argparse
import importlib
import math
from typing import Any

from geometry_msgs.msg import Vector3
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


class DepthFinder(Node):
    """Subscribe to a depth image and gaze pixel, then publish the depth."""

    def __init__(self, visualize: bool = False) -> None:
        super().__init__('depth_finder')

        self.declare_parameter(
            'depth_topic',
            '/zed/zed_node/depth/depth_registered',
        )
        self.declare_parameter('gaze_topic', '/gaze_pixel')
        self.declare_parameter('depth_output_topic', '/gaze_depth')
        self.declare_parameter('gaze_coordinates_are_normalized', True)

        depth_topic = self.get_parameter('depth_topic').value
        gaze_topic = self.get_parameter('gaze_topic').value
        depth_output_topic = self.get_parameter('depth_output_topic').value
        self._gaze_coordinates_are_normalized = bool(
            self.get_parameter('gaze_coordinates_are_normalized').value,
        )
        self._visualize = visualize
        self._cv2: Any | None = None
        if self._visualize:
            try:
                self._cv2 = importlib.import_module('cv2')
            except ImportError:
                self.get_logger().error(
                    'OpenCV is not available. Disabling visualization.',
                )
                self._visualize = False

        self._latest_depth_image: np.ndarray | None = None
        self._latest_encoding = ''
        self._depth_width = 0
        self._depth_height = 0
        self._locked_pixel: tuple[int, int] | None = None

        self._depth_subscription = self.create_subscription(
            Image,
            depth_topic,
            self.depth_callback,
            10,
        )
        self._gaze_subscription = self.create_subscription(
            Vector3,
            gaze_topic,
            self.gaze_callback,
            10,
        )
        self._depth_publisher = self.create_publisher(
            Float32,
            depth_output_topic,
            10,
        )

        self.get_logger().info(
            'DepthFinder started. depth_topic=%s gaze_topic=%s output=%s '
            'normalized=%s visualize=%s'
            % (
                depth_topic,
                gaze_topic,
                depth_output_topic,
                self._gaze_coordinates_are_normalized,
                self._visualize,
            ),
        )

    def depth_callback(self, msg: Image) -> None:
        """Cache the latest depth image from sensor_msgs/Image without cv_bridge."""
        depth_image = self._image_msg_to_array(msg)
        if depth_image is None:
            self._latest_depth_image = None
            return

        self._latest_depth_image = depth_image
        self._latest_encoding = msg.encoding.upper()
        self._depth_height = msg.height
        self._depth_width = msg.width

    def gaze_callback(self, msg: Vector3) -> None:
        """Look up and publish the depth at the gaze intersection pixel."""
        if self._latest_depth_image is None:
            self.get_logger().debug(
                'Skipping gaze update because no depth image is available yet.',
            )
            return

        pixel_x, pixel_y = self._resolve_pixel_coordinates(msg.x, msg.y)
        if pixel_x is None or pixel_y is None:
            return

        self._show_visualization(pixel_x, pixel_y)

        active_x, active_y = self._get_active_pixel(pixel_x, pixel_y)

        depth_value = self._read_depth_value(active_x, active_y)
        if depth_value is None:
            return

        output = Float32()
        output.data = depth_value
        self._depth_publisher.publish(output)
        self.get_logger().debug(
            f'Published gaze depth {depth_value:.4f} m at pixel '
            f'({active_x}, {active_y}).',
        )

    def _image_msg_to_array(self, msg: Image) -> np.ndarray | None:
        encoding = msg.encoding.upper()
        if encoding == '16UC1':
            dtype = np.dtype(np.uint16)
        elif encoding == '32FC1':
            dtype = np.dtype(np.float32)
        else:
            self.get_logger().error(
                f'Unsupported depth encoding: {msg.encoding}. '
                'Expected 16UC1 or 32FC1.',
            )
            return None

        if msg.is_bigendian:
            dtype = dtype.newbyteorder('>')

        bytes_per_pixel = dtype.itemsize
        if msg.step % bytes_per_pixel != 0:
            self.get_logger().error(
                'Invalid depth image step=%d for dtype size=%d.'
                % (msg.step, bytes_per_pixel),
            )
            return None

        row_elems = msg.step // bytes_per_pixel
        expected_elems = row_elems * msg.height

        array_1d = np.frombuffer(msg.data, dtype=dtype)
        if array_1d.size < expected_elems:
            self.get_logger().error(
                'Depth image buffer is smaller than expected: got %d elems, '
                'expected %d.'
                % (array_1d.size, expected_elems),
            )
            return None

        depth_2d = array_1d[:expected_elems].reshape((msg.height, row_elems))
        return depth_2d[:, : msg.width]

    def _resolve_pixel_coordinates(
        self,
        gaze_x: float,
        gaze_y: float,
    ) -> tuple[int | None, int | None]:
        if self._gaze_coordinates_are_normalized:
            pixel_x = int(round(gaze_x * (self._depth_width - 1)))
            pixel_y = int(round(gaze_y * (self._depth_height - 1)))
        else:
            pixel_x = int(round(gaze_x))
            pixel_y = int(round(gaze_y))

        if (
            pixel_x < 0
            or pixel_x >= self._depth_width
            or pixel_y < 0
            or pixel_y >= self._depth_height
        ):
            self.get_logger().warning(
                'Received out-of-bounds gaze pixel (%d, %d) for depth image '
                'size %dx%d.'
                % (pixel_x, pixel_y, self._depth_width, self._depth_height),
            )
            return None, None

        return pixel_x, pixel_y

    def _read_depth_value(self, pixel_x: int, pixel_y: int) -> float | None:
        raw_depth = float(self._latest_depth_image[pixel_y, pixel_x])
        if not math.isfinite(raw_depth) or raw_depth <= 0.0:
            self.get_logger().warning(
                f'Invalid depth value {raw_depth} at pixel ({pixel_x}, {pixel_y}).',
            )
            return None

        if self._latest_encoding == '16UC1':
            return raw_depth / 1000.0

        return raw_depth

    def _show_visualization(self, pixel_x: int, pixel_y: int) -> None:
        if not self._visualize or self._cv2 is None:
            return

        active_x, active_y = self._get_active_pixel(pixel_x, pixel_y)

        depth_meters = self._depth_in_meters(self._latest_depth_image)
        valid_mask = np.isfinite(depth_meters) & (depth_meters > 0.0)
        if not np.any(valid_mask):
            return

        valid_depths = depth_meters[valid_mask]
        near_depth = float(np.percentile(valid_depths, 5))
        far_depth = float(np.percentile(valid_depths, 95))
        if far_depth <= near_depth:
            far_depth = near_depth + 1e-6

        normalized = np.clip(
            (depth_meters - near_depth) / (far_depth - near_depth),
            0.0,
            1.0,
        )
        image_u8 = (normalized * 255.0).astype(np.uint8)
        image_u8[~valid_mask] = 0
        color_image = self._cv2.applyColorMap(image_u8, self._cv2.COLORMAP_JET)

        self._cv2.drawMarker(
            color_image,
            (active_x, active_y),
            (255, 255, 255),
            markerType=self._cv2.MARKER_CROSS,
            markerSize=16,
            thickness=2,
        )

        if self._locked_pixel is not None:
            self._cv2.putText(
                color_image,
                'LOCKED (space=relock)',
                (10, 20),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                self._cv2.LINE_AA,
            )

        depth_value = self._read_depth_value(active_x, active_y)
        if depth_value is not None:
            self._cv2.putText(
                color_image,
                f'{depth_value:.3f} m',
                (max(10, active_x + 10), max(20, active_y - 10)),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                self._cv2.LINE_AA,
            )

        self._cv2.imshow('gaze_depth', color_image)
        key = self._cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            self._locked_pixel = (pixel_x, pixel_y)
            self.get_logger().info(
                f'Locked gaze to pixel ({pixel_x}, {pixel_y}).',
            )

    def _get_active_pixel(
        self,
        live_pixel_x: int,
        live_pixel_y: int,
    ) -> tuple[int, int]:
        if self._locked_pixel is None:
            return live_pixel_x, live_pixel_y

        locked_x, locked_y = self._locked_pixel
        if 0 <= locked_x < self._depth_width and 0 <= locked_y < self._depth_height:
            return locked_x, locked_y

        self._locked_pixel = None
        return live_pixel_x, live_pixel_y

    def _depth_in_meters(self, depth_image: np.ndarray) -> np.ndarray:
        if self._latest_encoding == '16UC1':
            return depth_image.astype(np.float32) / 1000.0
        return depth_image.astype(np.float32, copy=False)


def _parse_bool_arg(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {'1', 'true', 't', 'yes', 'y', 'on'}:
        return True
    if normalized in {'0', 'false', 'f', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(
        'Expected a boolean value such as true or false.',
    )


def main(args=None) -> None:
    """Start the gaze depth lookup node."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--visualize',
        nargs='?',
        const=True,
        default=False,
        type=_parse_bool_arg,
        help='Show an OpenCV window with the gaze point overlaid on depth.',
    )
    parsed_args, ros_args = parser.parse_known_args(args=args)

    rclpy.init(args=ros_args)
    node = DepthFinder(visualize=parsed_args.visualize)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node._visualize and node._cv2 is not None:
            node._cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
