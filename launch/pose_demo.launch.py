"""Start the whole system for the live demo:

    ros2 launch pde3802_pose pose_demo.launch.py              # pose node + RViz
    ros2 launch pde3802_pose pose_demo.launch.py rviz:=false  # pose node only

TF tree:  camera_link -> camera_optical_frame -> aruco_object_1, aruco_object_2,
                                                 match_box, controller_box, juice_box
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('pde3802_pose')

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', description='also start RViz'),

        # Fixed rotation between the two camera conventions:
        # camera_link (ROS: x forward, y left, z up) -> camera_optical_frame (OpenCV: z forward, x right, y down)
        Node(package='tf2_ros', executable='static_transform_publisher', name='camera_optical_tf',
             arguments=['--frame-id', 'camera_link', '--child-frame-id', 'camera_optical_frame',
                        '--roll', '-1.5708', '--pitch', '0', '--yaw', '-1.5708']),

        Node(package='pde3802_pose', executable='pose_node', name='pose_node', output='screen'),

        Node(package='rviz2', executable='rviz2', name='rviz2',
             arguments=['-d', os.path.join(share, 'rviz', 'pose.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
