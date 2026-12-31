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
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'valley_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')
    repo_root = os.path.expanduser('~/Documents/antigravity/epic-salk')

    headless_val = LaunchConfiguration('headless').perform(context)
    view_val = LaunchConfiguration('view').perform(context)
    depth_source = LaunchConfiguration('depth_source').perform(context)
    cruise_speed = float(LaunchConfiguration('cruise_speed').perform(context))
    target_alt = float(LaunchConfiguration('target_alt_m').perform(context))
    ew_spoof_enable = LaunchConfiguration('ew_spoof_enable').perform(context) in ['1', 'true', 'True']
    ew_spoof_start_s = float(LaunchConfiguration('ew_spoof_start_s').perform(context))
    camera_fps = int(float(LaunchConfiguration('camera_fps').perform(context)))
    viz_rate_hz = float(LaunchConfiguration('viz_rate_hz').perform(context))

    midas_path = os.path.join(repo_root, 'models', 'midas_small.onnx')
    yolo_path = os.path.join(repo_root, 'models', 'yolo11s_416_int8.xml')
    meta_path = os.path.join(repo_root, 'maps', 'baylands_meta.json')

    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as fh:
            meta = json.load(fh)

    wps_xy = [float(v) for pair in meta.get('waypoints_xy', []) for v in pair]
    goal_xy = meta.get('goal_enu_m', [-95.0, 82.0])
    xmin, xmax = float(meta.get('x_min', -180.0)), float(meta.get('x_max', 560.0))
    ymin, ymax = float(meta.get('y_min', -220.0)), float(meta.get('y_max', 300.0))

    bringup_models = os.path.join(pkg_bringup, 'models')
    px4_models = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'models')
    px4_worlds = os.path.join(px4_dir, 'Tools', 'simulation', 'gz', 'worlds')

    src_world = os.path.join(pkg_bringup, 'worlds', 'baylands_mission.sdf')
    dst_world = os.path.join(px4_worlds, 'baylands_mission.sdf')
    shutil.copyfile(src_world, dst_world)

    model_search_prefix = bringup_models
    if camera_fps >= 50:
        override_root = '/tmp/x500_valley_60fps'
        override_dir = os.path.join(override_root, 'x500_valley')
        os.makedirs(override_dir, exist_ok=True)
        shutil.copyfile(os.path.join(bringup_models, 'x500_valley', 'model.config'), os.path.join(override_dir, 'model.config'))
        with open(os.path.join(bringup_models, 'x500_valley', 'model.sdf'), 'r', encoding='utf-8') as fh:
            sdf_txt = fh.read()
        # Bump sensor update rates cleanly for sim-time 60 FPS capture without duplicating SDF in git
        sdf_txt = sdf_txt.replace(
            '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_rgb</topic>',
            '<update_rate>60</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_rgb</topic>',
        ).replace(
            '<update_rate>15</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_depth</topic>',
            '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_depth</topic>',
        ).replace(
            '<update_rate>5</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_down</topic>',
            '<update_rate>10</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_down</topic>',
        ).replace(
            '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>chase_camera</topic>',
            '<update_rate>60</update_rate>\n        <visualize>false</visualize>\n        <topic>chase_camera</topic>',
        )
        with open(os.path.join(override_dir, 'model.sdf'), 'w', encoding='utf-8') as fh:
            fh.write(sdf_txt)
        model_search_prefix = f"{override_root}:{bringup_models}"

    existing_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    gz_resource_path = (
        f"{model_search_prefix}:{existing_resource_path}:{px4_models}:{px4_worlds}"
        if existing_resource_path
        else f"{model_search_prefix}:{px4_models}:{px4_worlds}"
    )

    px4_env = dict(os.environ)
    px4_env.update({
        'PX4_GZ_WORLD': 'baylands_mission',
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

    yolo = Node(
        package='pursuit_detector',
        executable='yolo_detector',
        parameters=[{
            'model_path': yolo_path,
            'conf_threshold': 0.28,
            'iou_threshold': 0.45,
            'num_threads': 2,
            'publish_debug': False,
            'idle_during_transit': True,
        }],
        output='screen',
    )

    planner = Node(
        package='pursuit_guidance',
        executable='valley_planner_node',
        parameters=[{
            'depth_source': depth_source,
            'midas_model_path': midas_path,
            'dem_path': os.path.join(repo_root, 'maps', 'baylands_dem.bin'),
            'sat_map_path': os.path.join(repo_root, 'maps', 'baylands_ortho_ref.jpg'),
            'map_center_e': (xmin + xmax) * 0.5,
            'map_center_n': (ymin + ymax) * 0.5,
            'map_width_m': xmax - xmin,
            'map_height_m': ymax - ymin,
            'cruise_speed': cruise_speed,
            'goal_x': float(goal_xy[0]),
            'goal_y': float(goal_xy[1]),
            'waypoints_xy': wps_xy,
            'target_alt_m': target_alt,
            'impact_dist_m': 4.8,
            'ew_spoof_enable': ew_spoof_enable,
            'ew_spoof_start_s': ew_spoof_start_s,
            'ew_spoof_rate_mps': 2.8,
            'use_yolo': True,
            'viz_rate_hz': viz_rate_hz,
        }],
        output='screen',
    )

    actions = [agent, px4, bridge, yolo, planner]
    is_headless = headless_val in ['1', 'true', 'True']
    show_view = view_val in ['1', 'true', 'True']
    if show_view and not is_headless:
        viewer_script = os.path.join(repo_root, 'tools', 'record_baylands_demo.py')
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
        DeclareLaunchArgument('cruise_speed', default_value='12.0'),
        DeclareLaunchArgument('target_alt_m', default_value='7.5'),
        DeclareLaunchArgument('ew_spoof_enable', default_value='true'),
        DeclareLaunchArgument('ew_spoof_start_s', default_value='18.0'),
        DeclareLaunchArgument('camera_fps', default_value='30'),
        DeclareLaunchArgument('viz_rate_hz', default_value='30.0'),
        OpaqueFunction(function=launch_setup),
    ])
