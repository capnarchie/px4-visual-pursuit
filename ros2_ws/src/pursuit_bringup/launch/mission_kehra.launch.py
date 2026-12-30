import json
import os
import shutil
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'kehra_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')
    repo_root = os.path.expanduser('~/Documents/antigravity/epic-salk')

    headless_val = LaunchConfiguration('headless').perform(context)
    rqt_val = LaunchConfiguration('rqt').perform(context)
    mission_range = LaunchConfiguration('mission_range').perform(context).lower()
    matcher_type = LaunchConfiguration('matcher_type').perform(context).lower()
    cruise_alt = float(LaunchConfiguration('cruise_alt').perform(context))
    cruise_speed = float(LaunchConfiguration('cruise_speed').perform(context))
    pattern_val = LaunchConfiguration('pattern').perform(context)
    speed_val = float(LaunchConfiguration('speed').perform(context))

    meta_path = os.path.join(repo_root, 'maps', 'kehra_paasiku_meta.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    map_center_e, map_center_n = meta['map_center_enu_m']
    m_per_px = float(meta['meters_per_pixel'])
    default_target_e, default_target_n = meta['target_enu_m']

    if mission_range == 'short':
        target_east, target_north = -290.0, 275.0
        route_csv_path = ''
    else:
        target_east, target_north = float(default_target_e), float(default_target_n)
        route_csv_path = os.path.join(repo_root, 'maps', 'kehra_paasiku_route.csv')

    # Isolated PX4 working dir so parameters.bson never leaks GPS-on settings
    px4_workdir = '/tmp/px4_kehra_work'
    os.makedirs(px4_workdir, exist_ok=True)
    etc_link = os.path.join(px4_workdir, 'etc')
    etc_target = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'etc')
    if os.path.islink(etc_link) or os.path.exists(etc_link):
        os.unlink(etc_link)
    os.symlink(etc_target, etc_link)
    for stale in ('parameters.bson', 'parameters_backup.bson'):
        sp = os.path.join(px4_workdir, stale)
        if os.path.exists(sp):
            os.remove(sp)

    # 1. MicroXRCEAgent
    agent_process = ExecuteProcess(
        cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
        output='screen'
    )

    # 2. PX4 SITL + Gazebo (GPS-DENIED airframe 4099, Kehra -> Paasiku, dual-cam x500)
    bringup_models = os.path.join(pkg_bringup, 'models')
    bringup_worlds = os.path.join(pkg_bringup, 'worlds')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')
    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    parts = [bringup_models, bringup_worlds]
    if existing_resource_path:
        parts.append(existing_resource_path)
    parts.extend([px4_models, px4_worlds])
    gz_resource_path = ':'.join(parts)

    px4_env = dict(os.environ)
    px4_env.update({
        'PX4_GZ_WORLD': 'kehra_paasiku',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path,
        'PX4_GZ_MODEL_NAME': 'x500_dual_cam_0',
        'PX4_SYS_AUTOSTART': '4099',
    })
    px4_env.pop('PX4_SIM_MODEL', None)

    if headless_val in ['1', 'true', 'True']:
        px4_env['HEADLESS'] = '1'
    else:
        px4_env.pop('HEADLESS', None)

    px4_bin = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'bin', 'px4')

    px4_process = ExecuteProcess(
        cmd=[px4_bin, '-w', px4_workdir],
        cwd=px4_workdir,
        additional_env=px4_env,
        output='screen'
    )

    # 3. ros_gz_bridge
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen'
    )

    # 4. VPS satellite map matcher + low-altitude LK optical flow (feeds PX4 EV)
    vps_node = Node(
        package='pursuit_vps',
        executable='vps_node',
        parameters=[{
            'ref_map_path': os.path.join(repo_root, 'maps', 'kehra_paasiku_ref.jpg'),
            'map_center_e': float(map_center_e),
            'map_center_n': float(map_center_n),
            'm_per_px': m_per_px,
            'target_east': target_east,
            'target_north': target_north,
            'route_csv_path': route_csv_path,
            'matcher_type': matcher_type,
            'min_sat_alt': 65.0,
            'search_radius_m': 110.0,
        }],
        output='screen'
    )

    # 5. Mission manager (climb -> GPS-denied road transit -> descent -> handoff)
    mission_node = Node(
        package='pursuit_vps',
        executable='mission_node',
        parameters=[{
            'target_east': target_east,
            'target_north': target_north,
            'route_csv_path': route_csv_path,
            'cruise_alt': cruise_alt,
            'cruise_speed': cruise_speed,
            'terminal_alt': 4.5,
            'standoff_offset_m': 9.5,
        }],
        output='screen'
    )

    # 6. Target vehicle driver at Paasiku
    driver_node = Node(
        package='pursuit_target_driver',
        executable='target_driver',
        parameters=[{
            'pattern': pattern_val,
            'speed': speed_val,
            'wait_for_handoff': True,
            'start_delay_s': 1.5,
        }],
        output='screen'
    )

    # 7. Terminal visual pursuit pipeline (waits silently for /mission/handoff)
    model_path = os.path.join(repo_root, 'models', 'yolo11s_416_fp32.xml')
    detector_node = Node(
        package='pursuit_detector',
        executable='yolo_detector',
        parameters=[{'model_path': model_path}],
        output='screen'
    )
    tracker_node = Node(
        package='pursuit_tracker',
        executable='tracker_node',
        output='screen'
    )
    localizer_node = Node(
        package='pursuit_localizer',
        executable='localizer_node',
        output='screen'
    )
    guidance_node = Node(
        package='pursuit_guidance',
        executable='guidance_node',
        parameters=[{
            'wait_for_handoff': True,
            'target_altitude': 4.5,
            'guidance_mode': 'pn',
            'target_topic': '/tracker/target',
        }],
        output='screen'
    )

    actions = [
        agent_process, px4_process, bridge_node,
        vps_node, mission_node, driver_node,
        detector_node, tracker_node, localizer_node, guidance_node,
    ]

    if rqt_val in ['1', 'true', 'True']:
        rqt_node = Node(
            package='rqt_image_view',
            executable='rqt_image_view',
            arguments=['/vps/debug_image'],
            output='screen'
        )
        actions.append(rqt_node)

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rqt', default_value='true'),
        DeclareLaunchArgument('mission_range', default_value='full',
                              description='full (2.07 km Kehra->Paasiku) or short (400 m test)'),
        DeclareLaunchArgument('matcher_type', default_value='ncc',
                              description='Map matcher: ncc (default) or orb'),
        DeclareLaunchArgument('cruise_alt', default_value='110.0'),
        DeclareLaunchArgument('cruise_speed', default_value='15.0'),
        DeclareLaunchArgument('pattern', default_value='figure8'),
        DeclareLaunchArgument('speed', default_value='1.2'),
        OpaqueFunction(function=launch_setup),
    ])
