import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'ros_gz_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')

    pattern_val = LaunchConfiguration('pattern').perform(context)
    speed_val = LaunchConfiguration('speed').perform(context)
    headless_val = LaunchConfiguration('headless').perform(context)
    rqt_val = LaunchConfiguration('rqt').perform(context)
    hover_val = LaunchConfiguration('hover').perform(context)
    guidance_val = LaunchConfiguration('guidance').perform(context)
    guidance_mode_val = LaunchConfiguration('guidance_mode').perform(context).lower()
    delay_ms_val = LaunchConfiguration('delay_ms').perform(context)
    detector_val = LaunchConfiguration('detector').perform(context).lower()
    alt_val = LaunchConfiguration('altitude').perform(context)
    yaw_val = LaunchConfiguration('yaw').perform(context)

    # 1. MicroXRCEAgent
    agent_process = ExecuteProcess(
        cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
        output='screen'
    )

    # 2. PX4 SITL + Gazebo
    # In PX4 init scripts, Gazebo GUI is opened if HEADLESS is unset / empty.
    bringup_models = os.path.join(pkg_bringup, 'models')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')
    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = f"{bringup_models}:{existing_resource_path}:{px4_models}:{px4_worlds}" if existing_resource_path else f"{bringup_models}:{px4_models}:{px4_worlds}"

    px4_env = dict(os.environ)
    px4_env.update({
        'PX4_GZ_WORLD': 'pursuit',
        'PX4_GZ_MODELS': px4_models,
        'PX4_GZ_WORLDS': px4_worlds,
        'GZ_SIM_RESOURCE_PATH': gz_resource_path
    })
    if headless_val in ['1', 'true', 'True']:
        px4_env['HEADLESS'] = '1'
    elif 'HEADLESS' in px4_env:
        del px4_env['HEADLESS']

    px4_bin = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'bin', 'px4')
    px4_workdir = os.path.join(px4_dir, 'build', 'px4_sitl_default', 'rootfs')

    px4_env['PX4_GZ_MODEL_NAME'] = 'x500_mono_cam_0'
    px4_env['PX4_SYS_AUTOSTART'] = '4010'
    px4_env.pop('PX4_SIM_MODEL', None)

    px4_process = ExecuteProcess(
        cmd=[px4_bin],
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

    # 4. Target driver node
    driver_node = Node(
        package='pursuit_target_driver',
        executable='target_driver',
        parameters=[{
            'pattern': pattern_val,
            'speed': float(speed_val),
        }],
        output='screen'
    )

    actions = [agent_process, px4_process, bridge_node, driver_node]

    # 5. Guidance vs Hover
    use_guidance = guidance_val.lower() in ['1', 'true', 'yes']
    use_yolo = use_guidance and detector_val != 'color'

    if use_guidance:
        if detector_val == 'color':
            detector_node = Node(
                package='pursuit_detector',
                executable='color_detector',
                output='screen'
            )
            guidance_node = Node(
                package='pursuit_guidance',
                executable='guidance_node',
                parameters=[{
                    'target_altitude': float(alt_val),
                    'takeoff_yaw': float(yaw_val),
                    'target_topic': '/detector/detections',
                }],
                output='screen'
            )
            actions.extend([detector_node, guidance_node])
        else:
            model_path = os.path.expanduser(
                '~/Documents/antigravity/epic-salk/models/yolo11s_416_fp32.xml')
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
                    'target_altitude': float(alt_val),
                    'takeoff_yaw': float(yaw_val),
                    'target_topic': '/tracker/target',
                    'guidance_mode': guidance_mode_val,
                    'artificial_delay_ms': float(delay_ms_val),
                }],
                output='screen'
            )
            actions.extend([detector_node, tracker_node, localizer_node, guidance_node])
    elif hover_val.lower() in ['1', 'true', 'yes']:
        hover_node = Node(
            package='drone_control',
            executable='offboard_hover',
            parameters=[{
                'altitude': float(alt_val),
                'yaw': float(yaw_val)
            }],
            output='screen'
        )
        actions.append(hover_node)

    # 6. rqt_image_view viewer (optional)
    if rqt_val.lower() in ['1', 'true', 'yes']:
        if use_yolo:
            image_topic = '/tracker/debug_image'
        elif use_guidance:
            image_topic = '/detector/debug_image'
        else:
            image_topic = '/camera/image_raw'
        image_view_node = Node(
            package='rqt_image_view',
            executable='rqt_image_view',
            arguments=[image_topic],
            output='screen'
        )
        actions.append(image_view_node)

    return actions

def generate_launch_description():
    pattern_arg = DeclareLaunchArgument(
        'pattern',
        default_value='evasive',
        description='Driving pattern for pursuit target (evasive, zigzag, circle, figure8)'
    )
    speed_arg = DeclareLaunchArgument(
        'speed',
        default_value='1.8',
        description='Speed of pursuit target (m/s)'
    )
    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo headless (true: no GUI, false: show GUI)'
    )
    rqt_arg = DeclareLaunchArgument(
        'rqt',
        default_value='true',
        description='Whether to launch rqt_image_view'
    )
    hover_arg = DeclareLaunchArgument(
        'hover',
        default_value='true',
        description='Automatically take off and hover the drone'
    )
    guidance_arg = DeclareLaunchArgument(
        'guidance',
        default_value='true',
        description='Launch visual detector and autonomous IBVS guidance'
    )
    guidance_mode_arg = DeclareLaunchArgument(
        'guidance_mode',
        default_value='pn',
        description='Guidance law: pn (Proportional Navigation) or ibvs (visual servoing)'
    )
    delay_ms_arg = DeclareLaunchArgument(
        'delay_ms',
        default_value='0',
        description='Artificial perception latency in ms (for robustness sweeps)'
    )
    detector_arg = DeclareLaunchArgument(
        'detector',
        default_value='yolo',
        description='Detector backend: yolo (OpenVINO FP32) or color (HSV baseline)'
    )
    altitude_arg = DeclareLaunchArgument(
        'altitude',
        default_value='4.5',
        description='Hover altitude in meters'
    )
    yaw_arg = DeclareLaunchArgument(
        'yaw',
        default_value='1.5708',
        description='Drone hover heading/yaw in radians (1.5708 rad = 90 deg East, facing target car)'
    )

    return LaunchDescription([
        pattern_arg,
        speed_arg,
        headless_arg,
        rqt_arg,
        hover_arg,
        guidance_arg,
        guidance_mode_arg,
        delay_ms_arg,
        detector_arg,
        altitude_arg,
        yaw_arg,
        OpaqueFunction(function=launch_setup)
    ])
