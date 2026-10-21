import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    world_path = os.path.join(pkg_bringup, 'worlds', 'pursuit.sdf')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'ros_gz_bridge.yaml')

    # 1. ros_gz_bridge parameter bridge
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen'
    )

    # 2. rqt_image_view viewer node
    image_view_node = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        arguments=['/camera/image_raw'],
        output='screen'
    )

    return LaunchDescription([
        bridge_node,
        image_view_node
    ])
