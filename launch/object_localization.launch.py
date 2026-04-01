#!/usr/bin/env python3
"""Launch object localization node."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='gaze_sam_depth',
            executable='object_localization',
            name='object_localization',
            output='screen',
            parameters=[
                {'image_topic': '/zed/zed_node/rgb/color/rect/image'},
                {'gaze_topic': '/gaze_pixel'},
                {'pointcloud_topic': '/zed/zed_node/point_cloud/cloud_registered'},
                {'visualize_topic': '/object_localization/visualization'},
                {'centroid_topic': '/object_localization/centroid'},
                {'publish_centroid_tf': True},
                {'centroid_parent_frame': 'zed_left_camera_frame_optical'},
                {'centroid_child_frame': 'centroid'},
                {'ee_pose_topic': '/right/manip/measured/tool_int_pose'},
                {'publish_gc_ee_pose_tf': True},
                {'gc_ee_parent_frame': 'map'},
                {'gc_ee_child_frame': 'gc_ee_pose'},
                {'gaze_coordinates_are_normalized': True},
                # RED color in HSV (Hue: 0-10 or 170-180, Sat: 100-255, Val: 50-255)
                {'red_h_min': 0},
                {'red_h_max': 20},
                {'red_h_min2': 170},
                {'red_h_max2': 180},
                {'red_s_min': 100},
                {'red_s_max': 255},
                {'red_v_min': 50},
                {'red_v_max': 255},
                {'gaze_window_size': 100},
            ],
        ),
    ])
