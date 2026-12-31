import os
import shutil
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'noe_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')

    headless_val = LaunchConfiguration('headless').perform(context)
    enable_avoid = LaunchConfiguration('enable_avoidance').perform(context).lower() in ['1', 'true']
    cruise_speed = float(LaunchConfiguration('cruise_speed').perform(context))
    noe_alt_m = float(LaunchConfiguration('noe_alt_m').perform(context))

    bringup_models = os.path.join(pkg_bringup, 'models')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')

    src_world = os.path.join(pkg_bringup, 'worlds', 'noe_corridor.sdf')
    dst_world = os.path.join(px4_worlds, 'noe_corridor.sdf')
    shutil.copyfile(src_world, dst_world)

    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = (
        f"{bringup_models}:{existing_resource_path}:{px4_models}:{px4_worlds}"
        if existing_resource_path
        else f"{bringup_models}:{px4_models}:{px4_worlds}"
    )

    px4_env = dict(os.environ)
    px4_env.update({
        'PX4_GZ_WORLD': 'noe_corridor',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path,
        'PX4_GZ_MODEL_NAME': 'x500_noe_0',
        'PX4_SYS_AUTOSTART': '4098',
    })
    px4_env.pop('PX4_SIM_MODEL', None)
    if headless_val in ['1', 'true', 'True']:
        px4_env['HEADLESS'] = '1'
    else:
        px4_env.pop('HEADLESS', None)

    agent = ExecuteProcess(cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'], output='screen')
    px4_bin = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'bin', 'px4')
    px4_workdir = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'rootfs')
    px4 = ExecuteProcess(cmd=[px4_bin], cwd=px4_workdir, additional_env=px4_env, output='screen')

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen',
    )

    pilot = Node(
        package='pursuit_guidance',
        executable='noe_pilot_node',
        parameters=[{
            'enable_avoidance': enable_avoid,
            'noe_alt_m': noe_alt_m,
            'cruise_speed': cruise_speed,
            'goal_x': 152.0,
            'goal_y': 0.0,
            'avoid_gain': 8.5,
            'danger_thresh': 0.65,
            'impact_dist_m': 3.8,
        }],
        output='screen',
    )

    return [agent, px4, bridge, pilot]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('enable_avoidance', default_value='true'),
        DeclareLaunchArgument('cruise_speed', default_value='12.0'),
        DeclareLaunchArgument('noe_alt_m', default_value='4.8'),
        OpaqueFunction(function=launch_setup),
    ])
