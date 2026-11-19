"""The rover in Gazebo, running its own code against emulated hardware.

    ros2 launch zane_gazebo sim.launch.py                 # with the GUI
    ros2 launch zane_gazebo sim.launch.py gui:=false      # headless
    ros2 launch zane_gazebo sim.launch.py world:=arena    # 2026 arena, random
    ros2 launch zane_gazebo sim.launch.py world:=arena seed:=7

In order:

1. Gazebo Harmonic with the world (server, and the GUI unless gui:=false),
   and ros_gz_bridge for /clock, the webcam and the ground truth. The
   world is worlds/marker_course.sdf (the floor course of drives 11-13) or,
   with world:=arena, the 2026 competition arena drawn by zane_gazebo.arena
   into the run directory: rocks, craters and the start pose at random
   within the rulebook's limits, the seed printed and kept.
2. The rover's hardware, emulated: esc_sim (the ESC and four OG555s behind
   lgpio), mpu6050_sim (I2C bus 1 behind smbus2), rplidar_sim (the A1 and
   the /scan sllidar_node would publish).
3. When the simulation is live (wait_ready), the rover's own software:
   rover_obstacle_avoidance's seek.launch.py, unchanged, with
   use_sim_time:=true start_lidar:=false and params_file = rover_params.yaml
   with config/sim_overrides.yaml laid over it -- and hw/ first on
   PYTHONPATH, so the motor driver's lgpio and the IMU driver's smbus2 are
   the emulated ones.
4. run_monitor, which writes the run's report into run_dir.
"""
import json
import os
import re
import time

from ament_index_python.packages import (get_package_prefix,
                                         get_package_share_directory)
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml
from zane_gazebo import arena

DEFAULT_CAMERA = '-1.3 -1.4 1.6 0 0.45 0.55'


def _merge(base, over):
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _gui_config(path, camera_pose):
    """Gazebo's default GUI with the webcam beside the 3D view."""
    source = os.path.join(get_package_prefix('gz_sim_vendor'), 'opt',
                          'gz_sim_vendor', 'share', 'gz', 'gz-sim8', 'gui',
                          'gui.config')
    with open(source) as handle:
        text = handle.read()
    text = text.replace('show_again="true"', 'show_again="false"')
    text = text.replace('<width>1000</width>', '<width>1600</width>')
    text = text.replace('<height>845</height>', '<height>950</height>')
    text = text.replace('<dialog_on_exit>true</dialog_on_exit>',
                        '<dialog_on_exit>false</dialog_on_exit>')
    text = text.replace('<start_paused>true</start_paused>',
                        '<start_paused>false</start_paused>')
    text = text.replace('<camera_pose>-6 0 6 0 0.5 0</camera_pose>',
                        f'<camera_pose>{camera_pose}</camera_pose>')
    # the inspector and entity tree give way to what the rover's camera sees
    for plugin in ('ComponentInspector', 'EntityTree'):
        start = text.find(f'<plugin filename="{plugin}"')
        if start >= 0:
            end = text.find('</plugin>', start) + len('</plugin>')
            text = text[:start] + text[end:]
    text += """
<plugin filename="ImageDisplay" name="Webcam: what marker_node sees">
  <gz-gui>
    <title>Webcam (Lenovo FHD, 1280x720)</title>
    <property type="string" key="state">docked</property>
  </gz-gui>
  <topic>/zane/camera/image</topic>
  <topic_picker>false</topic_picker>
</plugin>
"""
    with open(path, 'w') as handle:
        handle.write(text)


def _setup(context):
    share = get_package_share_directory('zane_gazebo')
    lib = os.path.join(get_package_prefix('zane_gazebo'), 'lib', 'zane_gazebo')
    rover_share = get_package_share_directory('rover_obstacle_avoidance')
    run_dir = os.path.expanduser(LaunchConfiguration('run_dir').perform(context))
    if not run_dir:
        run_dir = os.path.expanduser(
            os.path.join('~', 'zane_sim', 'runs', time.strftime('%Y%m%d_%H%M%S')))
    os.makedirs(run_dir, exist_ok=True)

    # The rover's configuration, with the few sim-only lines laid over it.
    with open(os.path.join(rover_share, 'config', 'rover_params.yaml')) as f:
        params = yaml.safe_load(f)
    with open(os.path.join(share, 'config', 'sim_overrides.yaml')) as f:
        _merge(params, yaml.safe_load(f))
    # Experiments: set:=node.param=value[,node.param=value] for this run only.
    # They land in the run's rover_params_sim.yaml; the rover's file is untouched.
    trial = {}
    # split only where a new node.param= starts: a value may be a list, [rock,crater]
    text = LaunchConfiguration('set').perform(context)
    for item in filter(None, re.split(r',(?=\s*[A-Za-z_]\w*\.[A-Za-z_]\w*=)', text)):
        key, value = item.split('=', 1)
        node, name = key.strip().split('.', 1)
        known = name in params.get(node, {}).get('ros__parameters', {})
        if not known and node == 'lidar_navigator' and name.startswith('seek_'):
            # declared from SeekConfig's own defaults, not listed in the yaml
            from rover_obstacle_avoidance.marker_seek import SeekConfig
            known = hasattr(SeekConfig(), name[len('seek_'):])
        if not known:
            raise RuntimeError(f'set:= {key} is not a parameter of the rover')
        slot = trial.setdefault(node, {'ros__parameters': {}})['ros__parameters']
        slot[name] = yaml.safe_load(value)
    _merge(params, trial)
    if trial:
        print(f'[sim.launch] trial parameters (this run only): {trial}')
    # Camera hazards: 'camera' = the rover's own detector in marker_node, as on
    # the Pi; 'oracle' = a perfect stand-in (hazard_oracle); 'none' = off.
    hazard_mode = LaunchConfiguration('hazards').perform(context)
    marker = params.setdefault('marker_node', {}).setdefault('ros__parameters', {})
    nav = params.setdefault('lidar_navigator', {}).setdefault('ros__parameters', {})
    if hazard_mode != 'camera':
        marker['hazard_model'] = ''
    if hazard_mode == 'none':
        nav['seek_camera_hazards'] = False
    camera_hazards = 'true' if (hazard_mode == 'oracle' or nav.get(
        'seek_camera_hazards', True)) else 'false'
    print(f'[sim.launch] camera hazards: {hazard_mode} (navigator uses them: '
          f'{camera_hazards})')
    params_file = os.path.join(run_dir, 'rover_params_sim.yaml')
    with open(params_file, 'w') as f:
        f.write('# rover_params.yaml + zane_gazebo/config/sim_overrides.yaml\n')
        yaml.safe_dump(params, f, sort_keys=False)

    model_dirs = [os.path.join(share, 'models')]
    choice = LaunchConfiguration('world').perform(context)
    camera_pose = LaunchConfiguration('camera_pose').perform(context)
    if choice == 'arena':
        # The competition arena, drawn afresh as the judges would: a random
        # seed unless one is given, kept in the run directory with the layout.
        seed_text = LaunchConfiguration('seed').perform(context)
        seed = (int(time.time()) % 100000 if seed_text in ('', 'random')
                else int(seed_text))
        world, layout = arena.build(
            run_dir, seed, os.path.join(share, 'models', 'cac2026_sand',
                                        'sand_albedo.jpg'),
            glass_walls=LaunchConfiguration('glass_walls').perform(context)
            == 'true',
            target=LaunchConfiguration('target').perform(context))
        world_name = 'cac2026_arena'
        model_dirs.insert(0, os.path.join(run_dir, 'models'))
        course = os.path.join(run_dir, 'course.json')
        with open(os.path.join(share, 'worlds', 'marker_course.json')) as f:
            floor_course = json.load(f)
        course_data = arena.course_json(layout, floor_course['body'])
        course_data['camera'] = floor_course['camera']    # the same webcam
        with open(course, 'w') as f:
            json.dump(course_data, f, indent=1)
        if camera_pose == DEFAULT_CAMERA:
            camera_pose = '-1.6 -2.2 4.2 0 0.62 0.5'
        print(f'[sim.launch] arena seed {seed}: {len(layout["rocks"])} rocks, '
              f'{len(layout["craters"])} craters, start {layout["start"]}')
    else:
        # marker_course: drives 11-13; lab_course: the lab block course of
        # 2026-11-06 (no marker), from drive 1's first scan
        world_name = choice
        world = os.path.join(share, 'worlds', choice + '.sdf')
        course = os.path.join(share, 'worlds', choice + '.json')
    resources = os.pathsep.join(filter(None, model_dirs + [
        os.environ.get('GZ_SIM_RESOURCE_PATH')]))
    gz_env = {'GZ_SIM_RESOURCE_PATH': resources}
    calibration = os.path.join(share, 'config', 'esc_calibration.yaml')
    gui_config = os.path.join(run_dir, 'gui.config')
    _gui_config(gui_config, camera_pose)

    server = ExecuteProcess(
        name='gz_server', output='screen', additional_env=gz_env,
        cmd=['gz', 'sim', '-s', '-r', '-v', '2', world])
    actions = [
        server,
        # without the world there is nothing to run: stop everything
        RegisterEventHandler(OnProcessExit(
            target_action=server,
            on_exit=[EmitEvent(event=Shutdown(reason='Gazebo exited'))])),
        ExecuteProcess(
            name='gz_gui', output='log', additional_env=gz_env,
            cmd=['gz', 'sim', '-g', '--gui-config', gui_config],
            condition=IfCondition(LaunchConfiguration('gui'))),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='zane_gz_bridge', output='log',
             parameters=[{'config_file': os.path.join(
                 share, 'config', 'bridge.yaml')}]),
        # -------------------------------------------- the rover's hardware
        ExecuteProcess(
            name='esc_sim', output='screen',
            cmd=[os.path.join(lib, 'esc_sim'), '--world', world_name,
                 '--calibration', calibration]),
        ExecuteProcess(
            name='mpu6050_sim', output='screen',
            cmd=[os.path.join(lib, 'mpu6050_sim'), '--bus', '1']),
        Node(package='zane_gazebo', executable='rplidar_sim',
             name='rplidar_a1_sim', output='screen',
             parameters=[{'use_sim_time': True}]),
    ]

    # ------------------------------------------- the rover's own software
    wait = ExecuteProcess(
        name='wait_ready', output='screen',
        cmd=[os.path.join(lib, 'wait_ready'), '--world', world_name])
    hw = os.path.join(share, 'hw')
    rover = [
        SetEnvironmentVariable(
            'PYTHONPATH', os.pathsep.join(filter(None, [
                hw, os.environ.get('PYTHONPATH')]))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(rover_share, 'launch', 'seek.launch.py')),
            launch_arguments={
                'use_sim_time': 'true',
                'start_lidar': 'false',
                'params_file': params_file,
                'realtime_motor': LaunchConfiguration('realtime_motor'),
                'camera_hazards': camera_hazards,
            }.items()),
        *([Node(package='zane_gazebo', executable='hazard_oracle',
                name='hazard_oracle', output='screen',
                parameters=[{'use_sim_time': True, 'course': course}])]
          if LaunchConfiguration('hazards').perform(context) == 'oracle'
          else []),
        Node(package='zane_gazebo', executable='run_monitor',
             name='run_monitor', output='screen',
             parameters=[{'use_sim_time': True,
                          'course': course,
                          'run_dir': run_dir,
                          'timeout': float(LaunchConfiguration(
                              'timeout').perform(context))}]),
    ]
    actions += [wait, RegisterEventHandler(OnProcessExit(
        target_action=wait,
        on_exit=lambda event, _: rover if event.returncode == 0 else []))]
    print(f'[sim.launch] run directory: {run_dir}')
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Open the Gazebo GUI.'),
        DeclareLaunchArgument(
            'run_dir', default_value='',
            description='Where the report, the merged parameters and the GUI '
                        'config go (default ~/zane_sim/runs/<time>).'),
        DeclareLaunchArgument(
            'timeout', default_value='240.0',
            description='Simulated seconds before the monitor calls the run '
                        'a failure.'),
        DeclareLaunchArgument(
            'realtime_motor', default_value='true',
            description='As on the rover: the motor driver pinned to core 3 '
                        'asking for SCHED_FIFO (refused without rtprio, and '
                        'then it says so and carries on).'),
        DeclareLaunchArgument(
            'camera_pose', default_value=DEFAULT_CAMERA,
            description='GUI camera: x y z roll pitch yaw.'),
        DeclareLaunchArgument(
            'world', default_value='marker_course',
            choices=['marker_course', 'lab_course', 'lab_course4', 'arena'],
            description='marker_course: the floor course of drives 11-13. '
                        'arena: the 2026 competition arena (zane_gazebo.arena).'),
        DeclareLaunchArgument(
            'seed', default_value='random',
            description='arena only: layout seed (rocks, craters, start pose); '
                        '"random" draws one, as the judges do.'),
        DeclareLaunchArgument(
            'glass_walls', default_value='false',
            description='arena only: walls the rover sensors cannot see, to '
                        'prove nothing navigates by them (rule p. 4).'),
        DeclareLaunchArgument(
            'target', default_value='rules', choices=['rules', 'schematic'],
            description='arena only: berm target 1.5 x 0.9 m (rule text) or '
                        '1.9 x 1.03 m (the label on the schematic).'),
        DeclareLaunchArgument(
            'hazards', default_value='camera', choices=['camera', 'oracle', 'none'],
            description='Camera hazards on /camera/hazards (docs/CAMERA_HAZARDS.md): '
                        'camera = the detector in the rover marker_node, on the '
                        'simulated webcam, exactly as on the rover; oracle = what a '
                        'perfect detector would see; none = off.'),
        DeclareLaunchArgument(
            'set', default_value='',
            description='Trial parameters for this run only, e.g. '
                        'lidar_navigator.margin=0.03 (comma-separated).'),
        SetEnvironmentVariable('ZANE_SIM_ROOT', os.environ.get(
            'ZANE_SIM_ROOT', '/dev/shm/zane_sim')),
        OpaqueFunction(function=_setup),
    ])
