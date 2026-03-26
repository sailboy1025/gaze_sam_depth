import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from ament_index_python.packages import get_package_share_directory

from sam2.build_sam import build_sam2_camera_predictor  # type: ignore[reportMissingImports]


def overlay_masks(frame_rgb, out_obj_ids, out_mask_logits):
    h, w = frame_rgb.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    palette = [
        (255, 80, 80),
        (80, 255, 80),
        (80, 160, 255),
        (255, 220, 80),
    ]

    for i, _ in enumerate(out_obj_ids):
        mask = (out_mask_logits[i] > 0.0).permute(1, 2, 0).cpu().numpy()
        overlay[mask[..., 0]] = palette[i % len(palette)]

    return cv2.addWeighted(frame_rgb, 1.0, overlay, 0.45, 0.0)


def main():
    try:
        share_dir = Path(get_package_share_directory("gaze_sam_depth"))
    except Exception:
        print(
            "Could not find package share directory. Make sure to source your ROS2 workspace after building. "
            "Falling back to relative paths for checkpoint and video.",
            file=sys.stderr,
        )
        share_dir = None
    default_checkpoint = share_dir / "assets/checkpoints/sam2.1_hiera_small.pt"
    if not default_checkpoint.exists():
        print(
            "Could not find checkpoint at expected location. Make sure to source your ROS2 workspace after building. "
            "Falling back to relative path for checkpoint.",
            file=sys.stderr,
        )
    default_video = share_dir / "assets/videos/aquarium.mp4"
    if not default_video.exists():
        print(
            "Could not find video at expected location. Make sure to source your ROS2 workspace after building. "
            "Falling back to relative path for video.",
            file=sys.stderr,
        )

    parser = argparse.ArgumentParser(description="Minimal SAM2 video tracking demo")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=default_checkpoint,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sam2.1/sam2.1_hiera_s.yaml",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=default_video,
    )
    args = parser.parse_args()

    config_name = args.config
    config_path = Path(config_name)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this SAM2 camera predictor demo.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    predictor = build_sam2_camera_predictor(config_name, str(args.checkpoint))

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    ret, frame_bgr = cap.read()
    if not ret:
        raise RuntimeError("Could not read first frame from video.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    predictor.load_first_frame(frame_rgb)

    h, w = frame_rgb.shape[:2]
    center_point = np.array([[w // 2, h // 2]], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)

    _, out_obj_ids, out_mask_logits = predictor.add_new_prompt(
        frame_idx=0,
        obj_id=1,
        points=center_point,
        labels=labels,
    )

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        while True:
            vis_rgb = overlay_masks(frame_rgb, out_obj_ids, out_mask_logits)
            cv2.imshow("sam2_minimal", cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            out_obj_ids, out_mask_logits = predictor.track(frame_rgb)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()