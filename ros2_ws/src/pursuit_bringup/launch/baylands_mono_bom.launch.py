import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    """3.5-inch RK3588S Dual-CSI + MTF-01 Zero-RGBD Autonomy Launcher.

    Hardware BOM match:
      - Forward CSI RGB  -> INT8 MiDaS monocular depth (~20 Hz) + YOLO11 target lock
      - Downward CSI RGB -> Closed-Loop SAT-NCC VPS (EW spoof resilient)
      - MTF-01 ToF/Flow  -> 1D AGL metric depth scale calibration (RGB-D ignored)
    """
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    base_launch = os.path.join(pkg_bringup, 'launch', 'baylands_mission.launch.py')

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='true'),
        DeclareLaunchArgument('view', default_value='true'),
        DeclareLaunchArgument('cruise_speed', default_value='30.0'),
        DeclareLaunchArgument('target_alt_m', default_value='9.0'),
        DeclareLaunchArgument('mono_model', default_value='fastdepth'),
        DeclareLaunchArgument('ew_spoof_enable', default_value='true'),
        DeclareLaunchArgument('ew_spoof_start_s', default_value='18.0'),
        DeclareLaunchArgument('camera_fps', default_value='30'),
        DeclareLaunchArgument('viz_rate_hz', default_value='20.0'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(base_launch),
            launch_arguments={
                'headless': LaunchConfiguration('headless'),
                'view': LaunchConfiguration('view'),
                'depth_source': 'mono_openvino',
                'mono_model': LaunchConfiguration('mono_model'),
                'cruise_speed': LaunchConfiguration('cruise_speed'),
                'target_alt_m': LaunchConfiguration('target_alt_m'),
                'ew_spoof_enable': LaunchConfiguration('ew_spoof_enable'),
                'ew_spoof_start_s': LaunchConfiguration('ew_spoof_start_s'),
                'camera_fps': LaunchConfiguration('camera_fps'),
                'viz_rate_hz': LaunchConfiguration('viz_rate_hz'),
            }.items(),
        ),
    ])
