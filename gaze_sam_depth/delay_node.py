import heapq
from typing import List, Tuple

import rclpy
from rclpy.node import Node
from rosidl_runtime_py.utilities import get_message


def _normalize_message_type(message_type: str) -> str:
    """Normalize common type input forms to pkg/msg/Type."""
    parts = [p for p in message_type.strip().split('/') if p]
    if len(parts) == 2:
        return f'{parts[0]}/msg/{parts[1]}'
    return message_type.strip()


class DelayNode(Node):
    def __init__(self) -> None:
        super().__init__('delay_relay_node')

        self.declare_parameter('input_topic', '/input')
        self.declare_parameter('output_topic', '')
        self.declare_parameter('message_type', 'std_msgs/msg/String')
        self.declare_parameter('delay_sec', 0.5)
        self.declare_parameter('queue_size', 100)
        self.declare_parameter('timer_period_sec', 0.01)

        self.input_topic = str(self.get_parameter('input_topic').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.message_type = _normalize_message_type(
            str(self.get_parameter('message_type').value)
        )
        self.delay_sec = max(0.0, float(self.get_parameter('delay_sec').value))
        self.queue_size = max(1, int(self.get_parameter('queue_size').value))
        self.timer_period_sec = max(
            0.001, float(self.get_parameter('timer_period_sec').value)
        )

        if not self.output_topic:
            self.output_topic = f'{self.input_topic}_delayed'

        try:
            self.msg_cls = get_message(self.message_type)
        except Exception as exc:
            self.get_logger().error(
                f"Invalid message_type '{self.message_type}'. "
                f"Expected e.g. 'std_msgs/msg/String'. Error: {exc}"
            )
            raise

        self.publisher = self.create_publisher(self.msg_cls, self.output_topic, self.queue_size)
        self.subscription = self.create_subscription(
            self.msg_cls,
            self.input_topic,
            self._subscription_callback,
            self.queue_size,
        )

        # Min-heap of (ready_time_ns, sequence_id, message)
        self._buffer: List[Tuple[int, int, object]] = []
        self._seq = 0
        self._delay_ns = int(self.delay_sec * 1e9)
        self._timer = self.create_timer(self.timer_period_sec, self._flush_ready_messages)

        self.get_logger().info(
            f'Delay relay started: {self.input_topic} -> {self.output_topic}, '
            f'type={self.message_type}, delay={self.delay_sec:.3f}s'
        )

    def _subscription_callback(self, msg: object) -> None:
        if self._delay_ns == 0:
            self.publisher.publish(msg)
            return

        if len(self._buffer) >= self.queue_size:
            self.get_logger().warning(
                'Delay buffer is full; dropping incoming message.',
                throttle_duration_sec=2.0,
            )
            return

        now_ns = self.get_clock().now().nanoseconds
        ready_time_ns = now_ns + self._delay_ns
        heapq.heappush(self._buffer, (ready_time_ns, self._seq, msg))
        self._seq += 1

    def _flush_ready_messages(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        while self._buffer and self._buffer[0][0] <= now_ns:
            _, _, msg = heapq.heappop(self._buffer)
            self.publisher.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DelayNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
