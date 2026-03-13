"""Minimal gaze + SAM2 realtime segmentation node."""

import argparse
from pathlib import Path
import sys
from typing import Any

import cv2
from geometry_msgs.msg import Vector3
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SAM2_REPO_ROOT = WORKSPACE_ROOT / 'segment-anything-2-real-time'

if str(SAM2_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM2_REPO_ROOT))

from sam2.build_sam import build_sam2_camera_predictor  # type: ignore[reportMissingImports]


def _resolve_share_dir() -> Path:
    try:
        return Path(get_package_share_directory('gaze_sam_depth'))
    except Exception:
        return PACKAGE_ROOT


def _resolve_default_checkpoint(share_dir: Path) -> str:
    return str(share_dir / 'assets/checkpoints/sam2.1_hiera_tiny.pt')


def _resolve_default_model_cfg(share_dir: Path) -> str:
    cfg = share_dir / 'assets/configs/sam2.1/sam2.1_hiera_t.yaml'
    if cfg.exists():
        return _normalize_config_name(str(cfg))
    return 'configs/sam2.1/sam2.1_hiera_t.yaml'


def _normalize_config_name(model_cfg: str) -> str:
    cfg_path = Path(model_cfg)
    if not cfg_path.is_absolute():
        return model_cfg

    parts = cfg_path.resolve().parts
    if 'sam2' in parts:
        idx = parts.index('sam2')
        return str(Path(*parts[idx + 1 :]))
    if 'assets' in parts and 'configs' in parts:
        idx = parts.index('configs')
        return str(Path('configs') / Path(*parts[idx + 1 :]))

    raise ValueError(
        "Absolute sam2_model_cfg must contain '/sam2/' or '/assets/configs/' in the path. "
        "Example: configs/sam2.1/sam2.1_hiera_s.yaml"
    )


class Sam2Runtime:
    """Small adapter around sam2 APIs to keep node logic simple."""

    def __init__(self, checkpoint: str, model_cfg: str, device: str) -> None:
        self._cv2 = cv2
        self._predictor = build_sam2_camera_predictor(
            _normalize_config_name(model_cfg),
            checkpoint,
            device=device,
        )

    def set_target(self, frame_bgr: np.ndarray, x: int, y: int) -> np.ndarray | None:
        """Set/refresh target from current gaze point, return initial mask."""
        frame_rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        self._predictor.load_first_frame(frame_rgb)
        out = self._predictor.add_new_prompt(
            frame_idx=0,
            obj_id=1,
            points=np.array([[x, y]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32),
        )
        return self._mask_from_any_output(out)

    def track(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Predict mask on next frame for current locked target."""
        frame_rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        out = self._predictor.track(frame_rgb)
        return self._mask_from_any_output(out)

    def _mask_from_any_output(self, output: Any) -> np.ndarray | None:
        """Extract a 2D bool mask from several possible sam2 return formats."""
        if output is None:
            return None

        if isinstance(output, np.ndarray):
            if output.ndim == 4:
                return output[0, 0] > 0.0
            if output.ndim == 2:
                return output.astype(bool)
            if output.ndim == 3:
                if output.shape[0] == 1:
                    return output[0] > 0.0
                if output.shape[-1] == 1:
                    return output[..., 0] > 0.0
                return output[0] > 0.0

        if isinstance(output, (list, tuple)):
            for item in reversed(output):
                mask = self._mask_from_any_output(item)
                if mask is not None:
                    return mask

        if isinstance(output, dict):
            for key in ['mask', 'masks', 'pred_masks', 'mask_logits']:
                if key in output:
                    mask = self._mask_from_any_output(output[key])
                    if mask is not None:
                        return mask

        # torch tensor support without hard dependency in type hints.
        if hasattr(output, 'detach') and hasattr(output, 'cpu') and hasattr(output, 'numpy'):
            arr = output.detach().cpu().numpy()
            return self._mask_from_any_output(arr)

        return None


class GazeSamSeg(Node):
    def __init__(self, visualize: bool = True) -> None:
        super().__init__('gaze_sam_seg')

        share_dir = _resolve_share_dir()
        default_checkpoint = _resolve_default_checkpoint(share_dir)
        default_model_cfg = _resolve_default_model_cfg(share_dir)

        self.declare_parameter('image_topic', '/zed/zed_node/left/color/rect/image')
        self.declare_parameter('gaze_topic', '/gaze_pixel')
        self.declare_parameter('lock_topic', '/gaze_sam/lock')
        self.declare_parameter('gaze_coordinates_are_normalized', True)
        self.declare_parameter('mask_topic', '/gaze_sam/mask')
        self.declare_parameter('sam2_checkpoint', default_checkpoint)
        self.declare_parameter('sam2_model_cfg', default_model_cfg)
        self.declare_parameter('sam2_device', 'cuda')

        self._image_topic = str(self.get_parameter('image_topic').value)
        self._gaze_topic = str(self.get_parameter('gaze_topic').value)
        self._lock_topic = str(self.get_parameter('lock_topic').value)
        self._mask_topic = str(self.get_parameter('mask_topic').value)
        self._gaze_normalized = bool(
            self.get_parameter('gaze_coordinates_are_normalized').value,
        )
        self._sam2_checkpoint = str(self.get_parameter('sam2_checkpoint').value)
        self._sam2_model_cfg = str(self.get_parameter('sam2_model_cfg').value)
        self._sam2_device = str(self.get_parameter('sam2_device').value)

        self._visualize = visualize
        self._cv2 = cv2

        self._frame_bgr: np.ndarray | None = None
        self._frame_w = 0
        self._frame_h = 0
        self._latest_gaze: tuple[int, int] | None = None
        self._locked_gaze: tuple[int, int] | None = None
        self._mask: np.ndarray | None = None
        self._needs_relock = False

        self._sam2: Sam2Runtime | None = None
        self._sam2_error = ''
        self._init_sam2()

        self.create_subscription(Image, self._image_topic, self._on_image, 10)
        self.create_subscription(Vector3, self._gaze_topic, self._on_gaze, 10)
        self.create_subscription(Bool, self._lock_topic, self._on_lock, 10)
        self._mask_pub = self.create_publisher(Image, self._mask_topic, 10)

        self.get_logger().info(
            'gaze_sam_seg ready. image_topic=%s gaze_topic=%s lock_topic=%s mask_topic=%s sam2_ready=%s'
            % (
                self._image_topic,
                self._gaze_topic,
                self._lock_topic,
                self._mask_topic,
                self._sam2 is not None,
            ),
        )

    def _init_sam2(self) -> None:
        if self._sam2_checkpoint == '' or self._sam2_model_cfg == '':
            self._sam2_error = 'Set sam2_checkpoint and sam2_model_cfg first.'
            return

        try:
            self._sam2 = Sam2Runtime(
                checkpoint=self._sam2_checkpoint,
                model_cfg=self._sam2_model_cfg,
                device=self._sam2_device,
            )
        except Exception as exc:  # pylint: disable=broad-except
            self._sam2_error = str(exc)
            self._sam2 = None

    def _on_gaze(self, msg: Vector3) -> None:
        if self._frame_w == 0 or self._frame_h == 0:
            return

        if self._gaze_normalized:
            x = int(round(msg.x * (self._frame_w - 1)))
            y = int(round(msg.y * (self._frame_h - 1)))
        else:
            x = int(round(msg.x))
            y = int(round(msg.y))

        if x < 0 or x >= self._frame_w or y < 0 or y >= self._frame_h:
            return

        self._latest_gaze = (x, y)

    def _on_lock(self, msg: Bool) -> None:
        if not msg.data:
            return
        if self._latest_gaze is None:
            self.get_logger().warning('Received lock=True but no valid gaze point yet.')
            return

        self._locked_gaze = self._latest_gaze
        self._needs_relock = True
        self.get_logger().info(f'Relocked target to gaze {self._locked_gaze}.')
        

    def _on_image(self, msg: Image) -> None:
        frame = self._image_to_bgr(msg)
        if frame is None:
            return

        self._frame_bgr = frame
        self._frame_h, self._frame_w = frame.shape[:2]

        if self._locked_gaze is not None and self._sam2 is not None:
            if self._needs_relock:
                x, y = self._locked_gaze
                self._mask = self._sam2.set_target(frame, x, y)
                self._needs_relock = False
            else:
                tracked = self._sam2.track(frame)
                if tracked is not None:
                    self._mask = tracked

        self._publish_mask(msg)

        if self._visualize:
            self._show_window()

    def _image_to_bgr(self, msg: Image) -> np.ndarray | None:
        enc = msg.encoding.upper()
        if enc not in {'BGR8', 'RGB8', 'BGRA8', 'RGBA8'}:
            self.get_logger().error(f'Unsupported encoding: {msg.encoding}')
            return None

        channels = 4 if enc in {'BGRA8', 'RGBA8'} else 3

        expected = msg.height * msg.step
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size < expected:
            return None

        img_2d = buf[:expected].reshape((msg.height, msg.step))
        img = img_2d[:, : msg.width * channels].reshape(
            (msg.height, msg.width, channels),
        )

        if enc == 'RGB8':
            return img[:, :, ::-1].copy()
        if enc == 'RGBA8':
            return img[:, :, :3][:, :, ::-1].copy()
        if enc == 'BGRA8':
            return img[:, :, :3].copy()
        return img.copy()

    def _publish_mask(self, msg: Image) -> None:
        if self._mask is None:
            return

        mask_u8 = (self._mask.astype(np.uint8) * 255)
        out = Image()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = 'mono8'
        out.is_bigendian = False
        out.step = msg.width
        out.data = mask_u8.tobytes()
        self._mask_pub.publish(out)

    def _show_window(self) -> None:
        if self._frame_bgr is None:
            return

        canvas = self._frame_bgr.copy()

        if self._mask is not None:
            overlay = np.zeros_like(canvas)
            overlay[self._mask] = (0, 255, 0)
            canvas = self._cv2.addWeighted(canvas, 1.0, overlay, 0.35, 0.0)

        if self._latest_gaze is not None:
            self._cv2.drawMarker(
                canvas,
                self._latest_gaze,
                (0, 255, 255),
                markerType=self._cv2.MARKER_CROSS,
                markerSize=14,
                thickness=2,
            )

        if self._locked_gaze is not None:
            self._cv2.drawMarker(
                canvas,
                self._locked_gaze,
                (255, 255, 255),
                markerType=self._cv2.MARKER_TILTED_CROSS,
                markerSize=16,
                thickness=2,
            )

        self._cv2.putText(
            canvas,
            'space: lock/relock with current gaze',
            (10, 24),
            self._cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            self._cv2.LINE_AA,
        )

        if self._sam2 is None:
            self._cv2.putText(
                canvas,
                f'SAM2 disabled: {self._sam2_error}',
                (10, 52),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                self._cv2.LINE_AA,
            )

        self._cv2.imshow('gaze_sam_seg', canvas)
        key = self._cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if self._latest_gaze is not None:
                self._locked_gaze = self._latest_gaze
                self._needs_relock = True
                self.get_logger().info(
                    f'Relocked target to gaze {self._locked_gaze}.',
                )


def _parse_bool_arg(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    value = value.strip().lower()
    if value in {'1', 'true', 't', 'yes', 'y', 'on'}:
        return True
    if value in {'0', 'false', 'f', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError('Expected true/false.')


def main(args=None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        '--visualize',
        nargs='?',
        const=True,
        default=True,
        type=_parse_bool_arg,
    )
    parsed_args, ros_args = parser.parse_known_args(args=args)

    rclpy.init(args=ros_args)
    node = GazeSamSeg(visualize=parsed_args.visualize)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node._visualize:
            node._cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
