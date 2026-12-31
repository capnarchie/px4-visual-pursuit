import os
import shutil
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'cuav_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')

    headless_val = LaunchConfiguration('headless').perform(context)
    hud_val = LaunchConfiguration('hud').perform(context)
    target_speed = float(LaunchConfiguration('target_speed').perform(context))
    intercept_speed = float(LaunchConfiguration('intercept_speed').perform(context))
    vz_amp = float(LaunchConfiguration('vz_amp').perform(context))
    guidance_mode = LaunchConfiguration('guidance_mode').perform(context)
    pn_nav_gain = float(LaunchConfiguration('pn_nav_gain').perform(context))

    bringup_models = os.path.join(pkg_bringup, 'models')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')

    # Sync cuav_arena.sdf into PX4 worlds dir so PX4_GZ_WORLD=cuav_arena resolves reliably
    src_world = os.path.join(pkg_bringup, 'worlds', 'cuav_arena.sdf')
    dst_world = os.path.join(px4_worlds, 'cuav_arena.sdf')
    shutil.copyfile(src_world, dst_world)

    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = (
        f"{bringup_models}:{existing_resource_path}:{px4_models}:{px4_worlds}"
        if existing_resource_path
        else f"{bringup_models}:{px4_models}:{px4_worlds}"
    )

    px4_env = dict(os.environ)
    px4_env.update({
        'PX4_GZ_WORLD': 'cuav_arena',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path,
        'PX4_GZ_MODEL_NAME': 'x500_interceptor_0',
        'PX4_SYS_AUTOSTART': '4098',
    })
    px4_env.pop('PX4_SIM_MODEL', None)

    is_headless = headless_val in ['1', 'true', 'True']
    if is_headless:
        px4_env['HEADLESS'] = '1'
    else:
        px4_env.pop('HEADLESS', None)

    agent_process = ExecuteProcess(
        cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
        output='screen',
    )

    px4_bin = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'bin', 'px4')
    px4_workdir = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'rootfs')
    px4_process = ExecuteProcess(
        cmd=[px4_bin],
        cwd=px4_workdir,
        additional_env=px4_env,
        output='screen',
    )

    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen',
    )

    aerial_target_driver = Node(
        package='pursuit_target_driver',
        executable='aerial_target_driver',
        parameters=[{
            'speed': target_speed,
            'orbit_radius': 32.0,
            'vz_amp': vz_amp,
            'vz_omega': 0.45,
        }],
        output='screen',
    )

    sky_detector = Node(
        package='pursuit_detector',
        executable='sky_detector',
        parameters=[{
            'dark_thresh': 135,
            'min_area': 25.0,
            'max_area': 25000.0,
            'max_aspect': 6.5,
        }],
        output='screen',
    )

    show_hud = (hud_val in ['1', 'true', 'True']) and (not is_headless)
    tracker_node = Node(
        package='pursuit_tracker',
        executable='tracker_node',
        parameters=[{
            'target_class': 'uav',
            'min_lock_area': 30.0,
            'static_lock_min_area': 30.0,
            'require_motion_to_lock': False,
            'enable_cmc': True,
            'enable_csrt_lock': False,
            'min_hits': 2,
            'max_age': 15,
            'csrt_rate_hz': 60.0,
            'csrt_filter_lr': 0.005,
            'hsv_min_corr': 0.25,
            'reid_min_corr': 0.40,
            'max_unconfirmed_s': 4.0,
            'show_hud_window': show_hud,
        }],
        output='screen',
    )

    air_localizer_node = Node(
        package='pursuit_localizer',
        executable='air_localizer_node',
        parameters=[{
            'camera_pitch_rad': -0.21,
            'cam_tx': 0.12,
            'cam_ty': 0.0,
            'cam_tz': 0.24,
            'spawn_z': 0.05,
            'target_span_m': 2.5,
            'accel_noise_std': 2.2,
        }],
        output='screen',
    )

    cuav_interceptor = Node(
        package='pursuit_guidance',
        executable='cuav_interceptor_node',
        parameters=[{
            'takeoff_alt': 16.0,
            'intercept_speed': intercept_speed,
            'kp_yaw': 3.0,
            'kd_yaw': 0.6,
            'kp_lat': 5.0,
            'kd_lat': 2.2,
            'max_lat_vel': 8.0,
            'kp_z': 9.0,
            'kd_z': 2.5,
            'max_vz': 8.0,
            'splash_dist_m': 2.5,
            'camera_up_tilt_rad': 0.21,
            'guidance_mode': guidance_mode,
            'pn_nav_gain': pn_nav_gain,
            'pn_max_accel': 24.0,
            'ekf_max_std_m': 12.0,
        }],
        output='screen',
    )

    return [
        agent_process,
        px4_process,
        bridge_node,
        aerial_target_driver,
        sky_detector,
        tracker_node,
        air_localizer_node,
        cuav_interceptor,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('hud', default_value='true'),
        DeclareLaunchArgument('target_speed', default_value='8.0'),
        DeclareLaunchArgument('intercept_speed', default_value='18.0'),
        DeclareLaunchArgument('vz_amp', default_value='2.0'),
        DeclareLaunchArgument('guidance_mode', default_value='pn3d'),
        DeclareLaunchArgument('pn_nav_gain', default_value='3.5'),
        OpaqueFunction(function=launch_setup),
    ])
