#!/usr/bin/env python3
"""Launch the potential-field gain node."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='gaze_sam_depth',
            executable='gc_potential_field',
            name='gc_potential_field',
            output='screen',
            parameters=[
                {'nearby_pointcloud_topic': '/object_localization/nearby_pointcloud'},
                {'ee_pose_topic': '/right/manip/measured/tool_int_pose'},
                {'gain_topic': '/gc_potential_field/gain'},
                {'distance_topic': '/gc_potential_field/min_distance'},
                {'near_dist': 0.02},
                {'far_dist': 0.20},
                {'min_scale': 0.1},
                {'max_scale': 1.0},
                {'k': 100.0},
                {'frame_aliases': ['world:map']},
            ],
        ),
    ])