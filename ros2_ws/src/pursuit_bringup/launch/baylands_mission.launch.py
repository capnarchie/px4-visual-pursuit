import json
import os
import re
import shutil
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _prepare_fast_baylands_dir() -> str:
    """Cache hardlinked Baylands DAEs with 512x512 textures to stay inside Vega 6 VRAM."""
    src_media = '/home/dev/.gz/fuel/fuel.gazebosim.org/openrobotics/models/baylands/3/media'
    dst_media = os.path.expanduser('~/.cache/baylands_fast/media')
    src_tex = os.path.join(src_media, 'Textures')
    dst_tex = os.path.join(dst_media, 'Textures')
    os.makedirs(dst_tex, exist_ok=True)

    for dae_name in ('baylands_01.DAE', 'baylands_02.DAE', 'baylands_03.DAE'):
        src_dae = os.path.join(src_media, dae_name)
        dst_dae = os.path.join(dst_media, dae_name)
        if not os.path.exists(dst_dae):
            try:
                os.link(src_dae, dst_dae)
            except OSError:
                shutil.copyfile(src_dae, dst_dae)

    if os.path.isdir(src_tex):
        from PIL import Image as PILImage
        resample = getattr(PILImage, 'Resampling', PILImage).LANCZOS
        for fname in os.listdir(src_tex):
            src_f = os.path.join(src_tex, fname)
            dst_f = os.path.join(dst_tex, fname)
            if not os.path.isfile(src_f) or os.path.isfile(dst_f):
                continue
            try:
                with PILImage.open(src_f) as im:
                    if im.width > 512 or im.height > 512:
                        im.thumbnail((512, 512), resample)
                        im.save(dst_f)
                    else:
                        shutil.copyfile(src_f, dst_f)
            except Exception:
                shutil.copyfile(src_f, dst_f)
    return dst_media


def launch_setup(context, *args, **kwargs):
    pkg_bringup = get_package_share_directory('pursuit_bringup')
    bridge_config_path = os.path.join(pkg_bringup, 'config', 'valley_bridge.yaml')
    px4_dir = os.path.expanduser('~/Documents/antigravity/epic-salk/PX4-Autopilot')
    repo_root = os.path.expanduser('~/Documents/antigravity/epic-salk')

    headless_val = LaunchConfiguration('headless').perform(context)
    view_val = LaunchConfiguration('view').perform(context)
    depth_source = LaunchConfiguration('depth_source').perform(context)
    mono_model = LaunchConfiguration('mono_model').perform(context)
    cruise_speed = float(LaunchConfiguration('cruise_speed').perform(context))
    target_alt = float(LaunchConfiguration('target_alt_m').perform(context))
    if depth_source == 'mono_openvino' and target_alt < 8.8:
        target_alt = 9.0
    ew_spoof_enable = LaunchConfiguration('ew_spoof_enable').perform(context) in ['1', 'true', 'True']
    ew_spoof_start_s = float(LaunchConfiguration('ew_spoof_start_s').perform(context))
    camera_fps = int(float(LaunchConfiguration('camera_fps').perform(context)))
    viz_rate_hz = float(LaunchConfiguration('viz_rate_hz').perform(context))
    enable_chase = LaunchConfiguration('enable_chase').perform(context) in ['1', 'true', 'True']
    fast_scene = LaunchConfiguration('fast_scene').perform(context) in ['1', 'true', 'True']
    physics_hz = int(float(LaunchConfiguration('physics_hz').perform(context)))

    fd_bay_int8 = os.path.join(repo_root, 'models', 'fastdepth_baylands_int8.xml')
    fd_int8 = os.path.join(repo_root, 'models', 'fastdepth_int8.xml')
    dav2_int8 = os.path.join(repo_root, 'models', 'depth_anything_v2_small_int8.xml')
    midas_int8 = os.path.join(repo_root, 'models', 'midas_small_int8.xml')
    midas_onnx = os.path.join(repo_root, 'models', 'midas_small.onnx')
    if mono_model == 'fastdepth':
        midas_path = fd_bay_int8 if os.path.isfile(fd_bay_int8) else (fd_int8 if os.path.isfile(fd_int8) else midas_onnx)
    elif mono_model == 'fastdepth_nyu' and os.path.isfile(fd_int8):
        midas_path = fd_int8
    elif mono_model == 'dav2' and os.path.isfile(dav2_int8):
        midas_path = dav2_int8
    elif mono_model == 'midas' and os.path.isfile(midas_int8):
        midas_path = midas_int8
    elif os.path.isfile(fd_bay_int8):
        midas_path = fd_bay_int8
    elif os.path.isfile(fd_int8):
        midas_path = fd_int8
    elif os.path.isfile(dav2_int8):
        midas_path = dav2_int8
    elif os.path.isfile(midas_int8):
        midas_path = midas_int8
    else:
        midas_path = midas_onnx
    y26_int8 = os.path.join(repo_root, 'models', 'yolo26n_baylands_416_int8.xml')
    yolo_path = y26_int8 if os.path.isfile(y26_int8) else os.path.join(repo_root, 'models', 'yolo11s_416_int8.xml')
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
    with open(src_world, 'r', encoding='utf-8') as wf:
        world_txt = wf.read()
    # Align physics tick cleanly to an exact multiple of 60 Hz (default 180 Hz = 3x60 Hz at >=50 FPS)
    eff_phys_hz = physics_hz if physics_hz > 0 else (180 if camera_fps >= 50 else 250)
    if eff_phys_hz != 250:
        world_txt = world_txt.replace(
            '<max_step_size>0.004</max_step_size>',
            f'<max_step_size>{1.0 / float(eff_phys_hz):.9f}</max_step_size>',
        ).replace(
            '<real_time_update_rate>250</real_time_update_rate>',
            f'<real_time_update_rate>{eff_phys_hz}</real_time_update_rate>',
        )
    if fast_scene:
        world_txt = world_txt.replace('<clouds>true</clouds>', '<clouds>false</clouds>')
        static_water = (
            '<model name="coast_water_static">\n'
            '      <static>true</static>\n'
            '      <pose>205 155 -3.0 0 0 0</pose>\n'
            '      <link name="link">\n'
            '        <visual name="water_plane">\n'
            '          <geometry><plane><normal>0 0 1</normal><size>1400 1400</size></plane></geometry>\n'
            '          <material>\n'
            '            <ambient>0.14 0.28 0.34 1</ambient>\n'
            '            <diffuse>0.14 0.28 0.34 1</diffuse>\n'
            '            <specular>0.08 0.12 0.14 1</specular>\n'
            '          </material>\n'
            '        </visual>\n'
            '      </link>\n'
            '    </model>'
        )
        world_txt = re.sub(
            r'<include>\s*<uri>https://fuel\.gazebosim\.org/1\.0/OpenRobotics/models/Coast Water</uri>.*?</include>',
            static_water,
            world_txt,
            flags=re.DOTALL,
        )
        fast_media_dir = _prepare_fast_baylands_dir()
        orig_media_uri = 'file:///home/dev/.gz/fuel/fuel.gazebosim.org/openrobotics/models/baylands/3/media'
        for dae_name in ('baylands_01.DAE', 'baylands_02.DAE', 'baylands_03.DAE'):
            world_txt = world_txt.replace(
                f'{orig_media_uri}/{dae_name}',
                f'file://{fast_media_dir}/{dae_name}',
            )
    with open(dst_world, 'w', encoding='utf-8') as wf:
        wf.write(world_txt)

    model_search_prefix = bringup_models
    if depth_source == 'mono_openvino' or camera_fps >= 50 or not enable_chase:
        override_root = '/tmp/x500_valley_override'
        override_dir = os.path.join(override_root, 'x500_valley')
        os.makedirs(override_dir, exist_ok=True)
        shutil.copyfile(os.path.join(bringup_models, 'x500_valley', 'model.config'), os.path.join(override_dir, 'model.config'))
        with open(os.path.join(bringup_models, 'x500_valley', 'model.sdf'), 'r', encoding='utf-8') as fh:
            sdf_txt = fh.read()
        if depth_source == 'mono_openvino':
            # Strip unused depth_camera completely in mono mode to reclaim GPU/CPU & DDS bandwidth
            sdf_txt = re.sub(r'\s*<sensor name="valley_depth_cam" type="depth_camera">.*?</sensor>', '', sdf_txt, flags=re.DOTALL)
            # 2-axis Roll+Pitch gimbal keeps camera 100% level to the horizon (no static uptilt needed)
            sdf_txt = sdf_txt.replace(
                '<far>400.0</far>', '<far>110.0</far>',
            ).replace(
                '<far>250.0</far>', '<far>80.0</far>',
            ).replace(
                '<width>640</width>\n            <height>360</height>',
                '<width>320</width>\n            <height>180</height>',
            ).replace(
                '<far>500</far>', '<far>140</far>',
            ).replace(
                '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>chase_camera</topic>',
                '<update_rate>10</update_rate>\n        <visualize>false</visualize>\n        <topic>chase_camera</topic>',
            ).replace(
                '<update_rate>5</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_down</topic>',
                '<update_rate>2</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_down</topic>',
            )
            if camera_fps >= 50:
                # Only bump valley_rgb in mono mode; keep valley_down at 2 Hz and chase_camera at 10 Hz
                sdf_txt = sdf_txt.replace(
                    '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_rgb</topic>',
                    f'<update_rate>{camera_fps}</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_rgb</topic>',
                )
        else:
            if camera_fps >= 50:
                sdf_txt = sdf_txt.replace(
                    '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_rgb</topic>',
                    f'<update_rate>{camera_fps}</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_rgb</topic>',
                ).replace(
                    '<update_rate>15</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_depth</topic>',
                    '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_depth</topic>',
                ).replace(
                    '<update_rate>5</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_down</topic>',
                    '<update_rate>10</update_rate>\n        <visualize>false</visualize>\n        <topic>valley_down</topic>',
                ).replace(
                    '<update_rate>30</update_rate>\n        <visualize>false</visualize>\n        <topic>chase_camera</topic>',
                    f'<update_rate>{camera_fps}</update_rate>\n        <visualize>false</visualize>\n        <topic>chase_camera</topic>',
                )
        if not enable_chase:
            sdf_txt = re.sub(r'\s*<sensor name="chase_imager" type="camera">.*?</sensor>', '', sdf_txt, flags=re.DOTALL)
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
            'cam_pitch_rad': 0.0,
            'use_gimbal': True,
        }],
        output='screen',
    )

    actions = [agent, px4, bridge, yolo, planner]
    is_headless = headless_val in ['1', 'true', 'True']
    show_view = view_val in ['1', 'true', 'True']
    if show_view:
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
        DeclareLaunchArgument('enable_chase', default_value='true'),
        DeclareLaunchArgument('fast_scene', default_value='true'),
        DeclareLaunchArgument('physics_hz', default_value='0'),
        DeclareLaunchArgument('depth_source', default_value='rgbd'),
        DeclareLaunchArgument('mono_model', default_value='auto'),
        DeclareLaunchArgument('cruise_speed', default_value='12.0'),
        DeclareLaunchArgument('target_alt_m', default_value='7.5'),
        DeclareLaunchArgument('ew_spoof_enable', default_value='true'),
        DeclareLaunchArgument('ew_spoof_start_s', default_value='18.0'),
        DeclareLaunchArgument('camera_fps', default_value='30'),
        DeclareLaunchArgument('viz_rate_hz', default_value='30.0'),
        OpaqueFunction(function=launch_setup),
    ])
