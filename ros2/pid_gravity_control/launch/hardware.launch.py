"""Launch hardware_node with config/hardware.yaml.

First, as in the labs:  ros2 run ur7e_utils enable_comms   (leave running)
Then:                   ros2 launch pid_gravity_control hardware.launch.py dry_run:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('pid_gravity_control'), 'config', 'hardware.yaml')
    names = {'dry_run': 'true', 'controller': 'PID+g', 'task': 'figure8', 'speed': '0.25'}
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in names.items()]
    node = Node(
        package='pid_gravity_control',
        executable='hardware_node',
        name='pid_gravity_hardware',
        output='screen',
        emulate_tty=True,
        parameters=[config, {k: LaunchConfiguration(k) for k in names}],
    )
    return LaunchDescription(args + [node])
