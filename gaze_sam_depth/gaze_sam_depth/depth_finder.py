"""ROS2 node that returns the depth at the gaze intersection pixel."""

import math

from geometry_msgs.msg import Vector3
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32


class DepthFinder(Node):
    """Subscribe to a depth image and gaze pixel, then publish the depth."""

    def __init__(self) -> None:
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

        self._latest_depth_image: np.ndarray | None = None
        self._latest_encoding = ''
        self._depth_width = 0
        self._depth_height = 0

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
            'normalized=%s'
            % (
                depth_topic,
                gaze_topic,
                depth_output_topic,
                self._gaze_coordinates_are_normalized,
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

        depth_value = self._read_depth_value(pixel_x, pixel_y)
        if depth_value is None:
            return

        output = Float32()
        output.data = depth_value
        self._depth_publisher.publish(output)
        self.get_logger().debug(
            f'Published gaze depth {depth_value:.4f} m at pixel '
            f'({pixel_x}, {pixel_y}).',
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


def main(args=None) -> None:
    """Start the gaze depth lookup node."""
    rclpy.init(args=args)
    node = DepthFinder()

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
