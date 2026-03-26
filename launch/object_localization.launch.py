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
                {'center_3d_topic': '/object_localization/center_3d'},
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
