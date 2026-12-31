import os
import shutil
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def make_uav_pipeline(idx: int, spawn_y: float, target_sys: int, guidance_mode: str, intercept_speed: float, show_hud: bool):
    ns = f'uav{idx}'
    sky_det = Node(
        package='pursuit_detector',
        executable='sky_detector',
        name=f'sky_detector_{idx}',
        parameters=[{
            'dark_thresh': 135,
            'min_area': 25.0,
            'max_area': 25000.0,
            'max_aspect': 6.5,
        }],
        remappings=[
            ('/camera/image_raw', f'/{ns}/camera/image_raw'),
            ('/detector/detections', f'/{ns}/detector/detections'),
            ('/detector/debug_image', f'/{ns}/detector/debug_image'),
        ],
        output='screen',
    )

    tracker = Node(
        package='pursuit_tracker',
        executable='tracker_node',
        name=f'tracker_node_{idx}',
        parameters=[{
            'target_class': 'uav',
            'min_lock_area': 30.0,
            'static_lock_min_area': 30.0,
            'require_motion_to_lock': False,
            'enable_cmc': True,
            'enable_csrt_lock': False,
            'min_hits': 2,
            'max_age': 15,
            'csrt_rate_hz': 40.0,
            'csrt_filter_lr': 0.005,
            'hsv_min_corr': 0.25,
            'reid_min_corr': 0.40,
            'max_unconfirmed_s': 4.0,
            'show_hud_window': show_hud,
        }],
        remappings=[
            ('/camera/image_raw', f'/{ns}/camera/image_raw'),
            ('/detector/detections', f'/{ns}/detector/detections'),
            ('/tracker/target', f'/{ns}/tracker/target'),
            ('/tracker/debug_image', f'/{ns}/tracker/debug_image'),
            ('/tracker/csrt_locked', f'/{ns}/tracker/csrt_locked'),
            ('/guidance/state', f'/{ns}/guidance/state'),
        ],
        output='screen',
    )

    localizer = Node(
        package='pursuit_localizer',
        executable='air_localizer_node',
        name=f'air_localizer_{idx}',
        parameters=[{
            'camera_pitch_rad': -0.21,
            'cam_tx': 0.12,
            'cam_ty': 0.0,
            'cam_tz': 0.24,
            'spawn_x': 0.0,
            'spawn_y': spawn_y,
            'spawn_z': 0.05,
            'target_span_m': 2.5,
            'accel_noise_std': 2.2,
        }],
        remappings=[
            ('/tracker/target', f'/{ns}/tracker/target'),
            ('/camera/camera_info', f'/{ns}/camera/camera_info'),
            ('/fmu/out/vehicle_odometry', f'/{ns}/fmu/out/vehicle_odometry'),
            ('/aerial_target/ground_truth/pose', f'/{ns}/swarm/assigned_gt'),
            ('/cuav/target_odom', f'/{ns}/cuav/target_odom'),
        ],
        output='screen',
    )

    interceptor = Node(
        package='pursuit_guidance',
        executable='cuav_interceptor_node',
        name=f'cuav_interceptor_{idx}',
        parameters=[{
            'target_system': target_sys,
            'spawn_x': 0.0,
            'spawn_y': spawn_y,
            'spawn_z': 0.05,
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
            'splash_dist_m': 3.0,
            'camera_up_tilt_rad': 0.21,
            'guidance_mode': guidance_mode,
            'pn_nav_gain': 3.5,
            'pn_max_accel': 24.0,
            'ekf_max_std_m': 12.0,
            'separation_radius_m': 5.0,
            'max_sep_vel': 4.0,
        }],
        remappings=[
            ('/fmu/in/offboard_control_mode', f'/{ns}/fmu/in/offboard_control_mode'),
            ('/fmu/in/trajectory_setpoint', f'/{ns}/fmu/in/trajectory_setpoint'),
            ('/fmu/in/vehicle_command', f'/{ns}/fmu/in/vehicle_command'),
            ('/fmu/out/vehicle_odometry', f'/{ns}/fmu/out/vehicle_odometry'),
            ('/fmu/out/vehicle_status', f'/{ns}/fmu/out/vehicle_status'),
            ('/tracker/target', f'/{ns}/tracker/target'),
            ('/cuav/target_odom', f'/{ns}/cuav/target_odom'),
            ('/drone/ground_truth/pose', f'/{ns}/drone/gt_pose'),
            ('/aerial_target/ground_truth/pose', f'/{ns}/swarm/assigned_gt'),
            ('/swarm/cue', f'/{ns}/swarm/cue'),
            ('/swarm/peer_pose', f'/{ns}/swarm/peer_pose'),
            ('/guidance/state', f'/{ns}/guidance/state'),
        ],
        output='screen',
    )
    return [sky_det, tracker, localizer, interceptor]


def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'cuav_swarm_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')

    headless_val = LaunchConfiguration('headless').perform(context)
    hud_val = LaunchConfiguration('hud').perform(context)
    target_speed = float(LaunchConfiguration('target_speed').perform(context))
    intercept_speed = float(LaunchConfiguration('intercept_speed').perform(context))
    guidance_mode = LaunchConfiguration('guidance_mode').perform(context)

    bringup_models = os.path.join(pkg_bringup, 'models')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')

    src_world = os.path.join(pkg_bringup, 'worlds', 'cuav_swarm_arena.sdf')
    dst_world = os.path.join(px4_worlds, 'cuav_swarm_arena.sdf')
    shutil.copyfile(src_world, dst_world)

    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = (
        f"{bringup_models}:{existing_resource_path}:{px4_models}:{px4_worlds}"
        if existing_resource_path
        else f"{bringup_models}:{px4_models}:{px4_worlds}"
    )

    is_headless = headless_val in ['1', 'true', 'True']
    show_hud = (hud_val in ['1', 'true', 'True']) and (not is_headless)

    px4_bin = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'bin', 'px4')
    px4_workdir = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'rootfs')

    env1 = dict(os.environ)
    env1.update({
        'PX4_GZ_WORLD': 'cuav_swarm_arena',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path,
        'PX4_GZ_MODEL_NAME': 'x500_interceptor_1',
        'PX4_SYS_AUTOSTART': '4098',
        'PX4_UXRCE_DDS_NS': 'uav1',
    })
    env1.pop('PX4_SIM_MODEL', None)
    if is_headless:
        env1['HEADLESS'] = '1'
    else:
        env1.pop('HEADLESS', None)

    env2 = dict(os.environ)
    env2.update({
        'PX4_GZ_STANDALONE': '1',
        'PX4_GZ_WORLD': 'cuav_swarm_arena',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path,
        'PX4_GZ_MODEL_NAME': 'x500_interceptor_2',
        'PX4_SYS_AUTOSTART': '4098',
        'PX4_UXRCE_DDS_NS': 'uav2',
    })
    env2.pop('PX4_SIM_MODEL', None)
    if is_headless:
        env2['HEADLESS'] = '1'
    else:
        env2.pop('HEADLESS', None)

    agent = ExecuteProcess(cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'], output='screen')
    px4_1 = ExecuteProcess(cmd=[px4_bin, '-i', '0'], cwd=px4_workdir, additional_env=env1, output='screen')
    px4_2 = TimerAction(
        period=4.0,
        actions=[ExecuteProcess(cmd=[px4_bin, '-i', '1'], cwd=px4_workdir, additional_env=env2, output='screen')],
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config_path}],
        output='screen',
    )

    shahed_1 = Node(
        package='pursuit_target_driver',
        executable='aerial_target_driver',
        name='aerial_target_driver_1',
        parameters=[{
            'speed': target_speed,
            'orbit_radius': 28.0,
            'vz_amp': 1.8,
            'vz_omega': 0.45,
            'turn_dir': -1.0,
            'cmd_topic': '/shahed_1/cmd_vel',
            'neutralized_topic': '/shahed_1/neutralized',
        }],
        output='screen',
    )
    shahed_2 = Node(
        package='pursuit_target_driver',
        executable='aerial_target_driver',
        name='aerial_target_driver_2',
        parameters=[{
            'speed': target_speed,
            'orbit_radius': 28.0,
            'vz_amp': 1.8,
            'vz_omega': 0.45,
            'turn_dir': 1.0,
            'cmd_topic': '/shahed_2/cmd_vel',
            'neutralized_topic': '/shahed_2/neutralized',
        }],
        output='screen',
    )

    coordinator = Node(
        package='pursuit_guidance',
        executable='swarm_coordinator_node',
        parameters=[{
            'uav1_spawn_x': 0.0,
            'uav1_spawn_y': -10.0,
            'uav1_spawn_z': 0.05,
            'uav2_spawn_x': 0.0,
            'uav2_spawn_y': 10.0,
            'uav2_spawn_z': 0.05,
            'cue_noise_m': 3.5,
            'intercept_speed': intercept_speed,
            'switch_hysteresis_s': 0.6,
        }],
        output='screen',
    )

    actions = [agent, px4_1, px4_2, bridge, shahed_1, shahed_2, coordinator]
    actions.extend(make_uav_pipeline(1, -10.0, 1, guidance_mode, intercept_speed, show_hud))
    actions.extend(make_uav_pipeline(2, 10.0, 2, guidance_mode, intercept_speed, False))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('hud', default_value='false'),
        DeclareLaunchArgument('target_speed', default_value='7.5'),
        DeclareLaunchArgument('intercept_speed', default_value='18.0'),
        DeclareLaunchArgument('guidance_mode', default_value='pn3d'),
        OpaqueFunction(function=launch_setup),
    ])
