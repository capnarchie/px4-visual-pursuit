import os
import shutil
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'valley_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')
    repo_root = os.path.expanduser('~/Documents/antigravity/epic-salk')

    headless_val = LaunchConfiguration('headless').perform(context)
    view_val = LaunchConfiguration('view').perform(context)
    depth_source = LaunchConfiguration('depth_source').perform(context)
    cruise_speed = float(LaunchConfiguration('cruise_speed').perform(context))
    goal_x = float(LaunchConfiguration('goal_x').perform(context))
    goal_y = float(LaunchConfiguration('goal_y').perform(context))
    midas_path = os.path.join(repo_root, 'models', 'midas_small.onnx')

    bringup_models = os.path.join(pkg_bringup, 'models')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')

    src_world = os.path.join(pkg_bringup, 'worlds', 'forest_village_valley.sdf')
    dst_world = os.path.join(px4_worlds, 'forest_village_valley.sdf')
    shutil.copyfile(src_world, dst_world)

    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = (
        f"{bringup_models}:{existing_resource_path}:{px4_models}:{px4_worlds}"
        if existing_resource_path
        else f"{bringup_models}:{px4_models}:{px4_worlds}"
    )

    px4_env = dict(os.environ)
    px4_env.update({
        'PX4_GZ_WORLD': 'forest_village_valley',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path,
        'PX4_GZ_MODEL_NAME': 'x500_valley_0',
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

    planner = Node(
        package='pursuit_guidance',
        executable='valley_planner_node',
        parameters=[{
            'depth_source': depth_source,
            'midas_model_path': midas_path,
            'dem_path': os.path.join(repo_root, 'maps', 'carpathian_dem.bin'),
            'sat_map_path': os.path.join(repo_root, 'maps', 'carpathian_sat_ref.jpg'),
            'cruise_speed': cruise_speed,
            'goal_x': goal_x,
            'goal_y': goal_y,
            'target_alt_m': 5.0,
            'impact_dist_m': 4.2,
        }],
        output='screen',
    )

    actions = [agent, px4, bridge, planner]
    is_headless = headless_val in ['1', 'true', 'True']
    show_view = view_val in ['1', 'true', 'True']
    if show_view and not is_headless:
        viewer_script = os.path.join(repo_root, 'tools', 'record_valley_demo.py')
        viewer = ExecuteProcess(
            cmd=['python3', viewer_script, '--attach', '--display', '--depth-source', depth_source],
            output='screen',
        )
        actions.append(viewer)

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('view', default_value='true'),
        DeclareLaunchArgument('depth_source', default_value='rgbd'),
        DeclareLaunchArgument('cruise_speed', default_value='9.0'),
        DeclareLaunchArgument('goal_x', default_value='292.0'),
        DeclareLaunchArgument('goal_y', default_value='-6.0'),
        OpaqueFunction(function=launch_setup),
    ])
