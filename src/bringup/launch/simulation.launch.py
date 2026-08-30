from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, EnvironmentVariable, FindExecutable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    bringup = Path(get_package_share_directory('robot_bringup'))
    description = get_package_share_directory('robot_description')
    simulation = get_package_share_directory('robot_simulation')
    perception = get_package_share_directory('robot_perception')
    robot_xml = Command([FindExecutable(name='xacro'), ' ', PathJoinSubstitution([description, 'urdf', 'robot.urdf.xacro']), ' camera_noise_stddev:=', LaunchConfiguration('camera_noise_stddev'), ' gyro_noise_stddev:=', LaunchConfiguration('gyro_noise_stddev'), ' accelerometer_noise_stddev:=', LaunchConfiguration('accelerometer_noise_stddev')])
    state_publisher = Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[{'robot_description': robot_xml, 'use_sim_time': True}])
    gazebo = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(Path(simulation) / 'launch' / 'gazebo.launch.py')), launch_arguments={'world': LaunchConfiguration('world'), 'world_file': LaunchConfiguration('world_file'), 'seed': LaunchConfiguration('seed'), 'headless': LaunchConfiguration('headless')}.items())
    research = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(bringup / 'launch' / 'repair_pipeline.launch.py')), launch_arguments={'run_id': LaunchConfiguration('run_id'), 'mutation_enabled': LaunchConfiguration('mutation_enabled'), 'observation_robust_model': LaunchConfiguration('observation_robust_model'), 'observation_robust_scale': LaunchConfiguration('observation_robust_scale'), 'repair_strategy': LaunchConfiguration('repair_strategy'), 'repair_region_policy': LaunchConfiguration('repair_region_policy'), 'health_config': LaunchConfiguration('model_config'), 'health_detector': LaunchConfiguration('health_detector'), 'gnn_model_artifact': LaunchConfiguration('gnn_model_artifact')}.items())
    spawn = Node(package='ros_gz_sim', executable='create', arguments=['-name','landmark_robot','-topic','robot_description','-x',LaunchConfiguration('x'),'-y',LaunchConfiguration('y'),'-z','0.0','-Y',LaunchConfiguration('yaw')], output='screen')
    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge', parameters=[{'config_file': str(bringup / 'config' / 'bridge.yaml')}])
    odom_noise = Node(package='robot_simulation', executable='wheel_odom_noise', parameters=[{'use_sim_time': True, 'seed': ParameterValue(LaunchConfiguration('seed'), value_type=int), 'position_stddev': ParameterValue(LaunchConfiguration('encoder_position_stddev'), value_type=float), 'velocity_stddev': ParameterValue(LaunchConfiguration('encoder_velocity_stddev'), value_type=float), 'fault_start': ParameterValue(LaunchConfiguration('odom_fault_start'), value_type=float), 'fault_duration': ParameterValue(LaunchConfiguration('odom_fault_duration'), value_type=float), 'fault_x_bias': ParameterValue(LaunchConfiguration('odom_fault_x'), value_type=float), 'fault_y_bias': ParameterValue(LaunchConfiguration('odom_fault_y'), value_type=float), 'fault_yaw_bias': ParameterValue(LaunchConfiguration('odom_fault_yaw'), value_type=float), 'fault_trigger_from_scenario': True}], remappings=[('wheel_odom','/wheel_odom'),('raw_odom','/raw_odom')])
    camera_frames = Node(package='robot_simulation', executable='camera_frame_normalizer', parameters=[{'use_sim_time': True, 'frame_id': 'camera_optical_link'}], remappings=[('gz_image_raw','/camera/gz/image_raw'),('gz_camera_info','/camera/gz/camera_info'),('image_raw','/camera/image_raw'),('camera_info','/camera/camera_info')])
    imu = Node(package='robot_simulation', executable='imu_normalizer', parameters=[{'use_sim_time': True, 'frame_id': 'imu_link', 'gyro_noise_stddev': ParameterValue(LaunchConfiguration('gyro_noise_stddev'), value_type=float), 'accelerometer_noise_stddev': ParameterValue(LaunchConfiguration('accelerometer_noise_stddev'), value_type=float)}], remappings=[('gz_imu','/imu/gz/data'),('imu','/imu/data')])
    ekf = Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node', parameters=[str(bringup / 'config' / 'ekf.yaml'), {'use_sim_time': True}], remappings=[('odometry/filtered','/odom_nominal')])
    # Apply the preregistered absolute-pose fault after the velocity-only EKF;
    # otherwise /raw_odom changes while the pose consumed by SLAM stays healthy.
    odom_fault = Node(package='robot_simulation', executable='wheel_odom_noise',
      name='odom_fault_injector', parameters=[{'use_sim_time': True,
      'seed': ParameterValue(LaunchConfiguration('seed'), value_type=int),
      'position_stddev': 0.0, 'velocity_stddev': 0.0, 'yaw_stddev': 0.0,
      'fault_start': ParameterValue(LaunchConfiguration('odom_fault_start'), value_type=float),
      'fault_duration': ParameterValue(LaunchConfiguration('odom_fault_duration'), value_type=float),
      'fault_x_bias': ParameterValue(LaunchConfiguration('odom_fault_x'), value_type=float),
      'fault_y_bias': ParameterValue(LaunchConfiguration('odom_fault_y'), value_type=float),
      'fault_yaw_bias': ParameterValue(LaunchConfiguration('odom_fault_yaw'), value_type=float),
      'fault_trigger_from_scenario': True}],
      remappings=[('wheel_odom','/odom_nominal'),('raw_odom','/odom')])
    detector = Node(package='apriltag_ros', executable='apriltag_node', name='apriltag', parameters=[str(Path(perception) / 'config' / 'apriltag.yaml'), {'use_sim_time': True}], remappings=[('image_rect','/camera/image_raw'),('camera_info','/camera/camera_info'),('detections','/tag_detections')])
    observations = Node(package='robot_perception', executable='observation_manager', parameters=[LaunchConfiguration('model_config'), {'use_sim_time': True, 'run_id': LaunchConfiguration('run_id')}], remappings=[('camera_info','/camera/camera_info'),('image_raw','/camera/image_raw')])
    scenario = Node(package='robot_simulation', executable='scenario_controller', parameters=[{
      'use_sim_time': True, 'world': LaunchConfiguration('world'),
      'scenario': LaunchConfiguration('scenario'), 'seed': ParameterValue(LaunchConfiguration('seed'), value_type=int),
      'event_type': LaunchConfiguration('event_type'),
      'event_time': ParameterValue(LaunchConfiguration('event_time'), value_type=float),
      'event_duration': ParameterValue(LaunchConfiguration('event_duration'), value_type=float),
      'event_warmup_observations': ParameterValue(
          LaunchConfiguration('event_warmup_observations'), value_type=int),
      'entity_name': LaunchConfiguration('event_entity'),
      'tag_id': ParameterValue(LaunchConfiguration('event_tag_id'), value_type=int),
      'old_pose': ParameterValue(LaunchConfiguration('event_old_pose'), value_type=str),
      'new_pose': ParameterValue(LaunchConfiguration('event_new_pose'), value_type=str),
      'entity_pose': ParameterValue(LaunchConfiguration('event_entity_pose'), value_type=str)}])
    trajectory = Node(package='robot_simulation', executable='trajectory_driver', parameters=[PathJoinSubstitution([simulation, 'config', LaunchConfiguration('trajectory_config')])], remappings=[('cmd_vel','/cmd_vel'), ('trajectory_command','/trajectory_command')], condition=IfCondition(LaunchConfiguration('drive_trajectory')))
    map_tf = Node(package='tf2_ros', executable='static_transform_publisher', arguments=['--frame-id','map','--child-frame-id','odom'], condition=IfCondition(LaunchConfiguration('publish_map_tf')))
    graphical_session = PythonExpression([
        "'", LaunchConfiguration('rviz'), "'.lower() in ('true', '1') and bool('",
        EnvironmentVariable('DISPLAY', default_value=''),
        EnvironmentVariable('WAYLAND_DISPLAY', default_value=''), "')"])
    rviz = Node(package='rviz2', executable='rviz2', arguments=['-d', str(bringup / 'rviz' / 'research.rviz')], parameters=[{'use_sim_time': True}], condition=IfCondition(graphical_session))
    return LaunchDescription([
      DeclareLaunchArgument('world_file', default_value=PathJoinSubstitution(
          [simulation, 'worlds', [LaunchConfiguration('world'), '.sdf']])),
      DeclareLaunchArgument('run_id', default_value='unset'), DeclareLaunchArgument('mutation_enabled', default_value='false'), DeclareLaunchArgument('health_detector', default_value='bayesian', choices=['bayesian', 'shadow', 'gnn']), DeclareLaunchArgument('gnn_model_artifact', default_value=''), DeclareLaunchArgument('odom_fault_start', default_value='-1.0'), DeclareLaunchArgument('odom_fault_duration', default_value='0.0'), DeclareLaunchArgument('odom_fault_x', default_value='0.0'), DeclareLaunchArgument('odom_fault_y', default_value='0.0'), DeclareLaunchArgument('odom_fault_yaw', default_value='0.0'), DeclareLaunchArgument('observation_robust_model', default_value='least_squares'), DeclareLaunchArgument('observation_robust_scale', default_value='1.0'), DeclareLaunchArgument('repair_strategy', default_value='new_landmark_epoch'), DeclareLaunchArgument('repair_region_policy', default_value='connected_poses'),
      DeclareLaunchArgument('model_config', default_value=str(Path(perception) / 'config' / 'covariance.yaml')), DeclareLaunchArgument('world', default_value='static_world'), DeclareLaunchArgument('scenario', default_value='static'), DeclareLaunchArgument('event_type', default_value='static'), DeclareLaunchArgument('event_time', default_value='-1.0'), DeclareLaunchArgument('event_duration', default_value='0.0'), DeclareLaunchArgument('event_warmup_observations', default_value='6'), DeclareLaunchArgument('event_entity', default_value='tag_2'), DeclareLaunchArgument('event_tag_id', default_value='-1'), DeclareLaunchArgument('event_old_pose', default_value='[0.0,0.0,0.0,0.0,0.0,0.0]'), DeclareLaunchArgument('event_new_pose', default_value='[0.0,0.0,0.0,0.0,0.0,0.0]'), DeclareLaunchArgument('event_entity_pose', default_value='[0.0,0.0,0.0,0.0,0.0,0.0]'), DeclareLaunchArgument('trajectory_config', default_value='trajectory_baseline.yaml'), DeclareLaunchArgument('x', default_value='0.0'), DeclareLaunchArgument('y', default_value='0.0'), DeclareLaunchArgument('yaw', default_value='0.975'), DeclareLaunchArgument('seed', default_value='42'), DeclareLaunchArgument('camera_noise_stddev', default_value='0.003'), DeclareLaunchArgument('gyro_noise_stddev', default_value='0.002'), DeclareLaunchArgument('accelerometer_noise_stddev', default_value='0.03'), DeclareLaunchArgument('encoder_position_stddev', default_value='0.001'), DeclareLaunchArgument('encoder_velocity_stddev', default_value='0.005'), DeclareLaunchArgument('headless', default_value='false'), DeclareLaunchArgument('rviz', default_value='true'), DeclareLaunchArgument('publish_map_tf', default_value='true'), DeclareLaunchArgument('drive_trajectory', default_value='false'),
      gazebo, state_publisher, spawn, bridge, camera_frames, imu, odom_noise, ekf,
      odom_fault, detector, observations, scenario, research, trajectory, map_tf, rviz])
