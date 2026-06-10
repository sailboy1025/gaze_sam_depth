# gaze_sam_depth

ROS2 Python package for gaze-guided perception:
- read depth at gaze pixel,
- segment gaze target with SAM2,
- localize red object centroid in 3D from point cloud,
- compute distance-based compensation scale for control.

## Main Scripts

### 1) `depth_finder` (`gaze_sam_depth/depth_finder.py`)
Purpose:
- Subscribes to depth image and gaze point.
- Converts gaze to pixel coordinates (supports normalized or pixel input).
- Publishes depth at the active gaze pixel as `std_msgs/Float32` (meters).

Input topics:
- `depth_topic` (default: `/zed/zed_node/depth/depth_registered`, `sensor_msgs/Image`)
- `gaze_topic` (default: `/gaze_pixel`, `geometry_msgs/Vector3`)

Output topics:
- `depth_output_topic` (default: `/gaze_depth`, `std_msgs/Float32`)

Notable behavior:
- Supports `16UC1` and `32FC1` depth encodings.
- Optional OpenCV visualization and pixel lock (`space` to lock/relock).

Run:
```bash
ros2 run gaze_sam_depth depth_finder
ros2 run gaze_sam_depth depth_finder -- --visualize true
```

Key params:
- `gaze_coordinates_are_normalized` (default `true`)

---

### 2) `gaze_sam_seg` (`gaze_sam_depth/gaze_sam_seg.py`)
Purpose:
- Uses gaze point as prompt for SAM2 tracking.
- Locks/relocks target on command.
- Publishes segmentation mask as mono image.

Input topics:
- `image_topic` (default: `/zed/zed_node/left/color/rect/image`, `sensor_msgs/Image`)
- `gaze_topic` (default: `/gaze_pixel`, `geometry_msgs/Vector3`)
- `lock_topic` (default: `/gaze_sam/lock`, `std_msgs/Bool`)

Output topics:
- `mask_topic` (default: `/gaze_sam/mask`, `sensor_msgs/Image`, `mono8`)

Notable behavior:
- `lock_topic` receives `true` to relock on latest gaze.
- Optional OpenCV overlay window (`space` also triggers relock).
- SAM2 paths are resolved from package share assets by default.

Run:
```bash
ros2 run gaze_sam_depth gaze_sam_seg
ros2 run gaze_sam_depth gaze_sam_seg -- --visualize true
```

Key params:
- `sam2_checkpoint`
- `sam2_model_cfg`
- `sam2_device` (default `cuda`)
- `gaze_coordinates_are_normalized` (default `true`)

---

### 3) `object_localization` (`gaze_sam_depth/object_localization.py`)
Purpose:
- Fuses RGB image, gaze point, and point cloud.
- Detects red region near gaze in HSV.
- Back-projects detected pixels to point cloud and estimates robust 3D centroid.
- Publishes centroid and optional TF frames.

Input topics:
- `image_topic` (default: `/zed/zed_node/rgb/color/rect/image`, `sensor_msgs/Image`)
- `gaze_topic` (default: `/gaze_pixel`, `geometry_msgs/Vector3`)
- `pointcloud_topic` (default: `/zed/zed_node/point_cloud/cloud_registered`, `sensor_msgs/PointCloud2`)
- `ee_pose_topic` (default: `/right/manip/measured/tool_int_pose`, `geometry_msgs/PoseStamped`)

Output topics:
- `visualize_topic` (default: `/object_localization/visualization`, `sensor_msgs/Image`)
- `centroid_topic` (default: `/object_localization/centroid`, `geometry_msgs/Vector3`)

Notable behavior:
- Uses robust outlier rejection (median/MAD) and low-pass filtering for centroid stability.
- Optional short hold of last centroid during temporary depth dropouts.
- Can broadcast:
	- centroid TF (`centroid_parent_frame` -> `centroid_child_frame`)
	- EE pose TF (`gc_ee_parent_frame` -> `gc_ee_child_frame`)

Run:
```bash
ros2 run gaze_sam_depth object_localization
ros2 launch gaze_sam_depth object_localization.launch.py
```

Key params:
- Red HSV threshold group: `red_h_*`, `red_s_*`, `red_v_*`
- `gaze_window_size`
- `max_point_samples`
- `min_valid_points`
- `center_filter_alpha`
- `hold_last_center_sec`
- `gaze_coordinates_are_normalized`

---

### 4) `gaze_compensation` (`gaze_sam_depth/gaze_compensation.py`)
Purpose:
- Computes compensation scale from distance between object centroid and end-effector pose.
- Publishes scalar control gain.

Input topics:
- `centroid_topic` (default: `/object_localization/centroid`, `geometry_msgs/Vector3`)
- `tf_topic` (default: `/tf`, `tf2_msgs/TFMessage`)

Output topics:
- `scale_topic` (default: `/gaze_compensation/scale`, `std_msgs/Float32`)

Scale model:
```text
s = s_min + (s_max - s_min) * ((d - d_min) / (d_max - d))^p
```

Run:
```bash
ros2 run gaze_sam_depth gaze_compensation
```

Key params:
- `d_min`, `d_max`
- `s_min`, `s_max`
- `p`
- `gc_ee_parent_frame`, `gc_ee_child_frame`
- `publish_hz`, `stale_timeout_sec`

---

### 5) `sam_test` (`gaze_sam_depth/sam_test.py`)
Purpose:
- Standalone SAM2 video tracking demo (non-ROS processing loop).
- Useful for checkpoint/config sanity check before running ROS nodes.

Run:
```bash
ros2 run gaze_sam_depth sam_test -- --video /path/to/video.mp4
```

Notes:
- Requires CUDA for this demo path.
- Uses package assets for default checkpoint/video when available.

---

### 6) `delay_node` (`gaze_sam_depth/delay_node.py`)
Purpose:
- Generic relay node that subscribes to any topic and republishes with a fixed delay.
- Useful for latency simulation, control pipeline testing, and synchronization experiments.

Input topics:
- `input_topic` (default: `/input`, type set by `message_type`)

Output topics:
- `output_topic` (default: auto-generated as `<input_topic>_delayed`, same type as input)

Notable behavior:
- Message type is configurable at runtime (for example `std_msgs/msg/String`, `geometry_msgs/msg/Vector3`, `sensor_msgs/msg/Image`).
- If `output_topic` is empty, node publishes to `<input_topic>_delayed`.
- If delay buffer is full, new incoming messages are dropped with throttled warning logs.

Run:
```bash
# Example 1: relay /chatter (String) with 1.2s delay to /chatter_delayed
ros2 run gaze_sam_depth delay_node --ros-args \
	-p input_topic:=/chatter \
	-p message_type:=std_msgs/msg/String \
	-p delay_sec:=1.2

# Example 2: relay /gaze_pixel (Vector3) with custom output topic
ros2 run gaze_sam_depth delay_node --ros-args \
	-p input_topic:=/gaze_pixel \
	-p output_topic:=/gaze_pixel_delayed \
	-p message_type:=geometry_msgs/msg/Vector3 \
	-p delay_sec:=0.3
```

Key params:
- `input_topic` (default `/input`)
- `output_topic` (default `''`, auto -> `<input_topic>_delayed`)
- `message_type` (default `std_msgs/msg/String`)
- `delay_sec` (default `0.5`)
- `queue_size` (default `100`)
- `timer_period_sec` (default `0.01`)

## Build And Source

From workspace root (`ros2_ws`):

```bash
colcon build --packages-select gaze_sam_depth
source install/setup.bash
```

## Typical Pipeline

1. Start camera + gaze publisher.
2. Launch `object_localization` to get `/object_localization/centroid`.
3. Run `gaze_compensation` to publish `/gaze_compensation/scale`.
4. Optionally run `gaze_sam_seg` for mask output and target tracking.
5. Optionally run `depth_finder` for direct gaze depth readout.