"""Launch the simulation-only diagnosis and repair research pipeline."""

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = Path(get_package_share_directory('robot_mapping')) / 'config'
    health = str(config / 'health.yaml')
    repair = str(config / 'repair.yaml')
    common = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('run_id', default_value='unset'),
        DeclareLaunchArgument('mutation_enabled', default_value='false'),
        DeclareLaunchArgument('observation_robust_model', default_value='least_squares'),
        DeclareLaunchArgument('observation_robust_scale', default_value='1.0'),
        DeclareLaunchArgument('repair_strategy', default_value='new_landmark_epoch'),
        DeclareLaunchArgument('repair_region_policy', default_value='connected_poses'),
        DeclareLaunchArgument('health_config', default_value=health),
        DeclareLaunchArgument(
            'health_detector', default_value='bayesian',
            choices=['bayesian', 'shadow', 'gnn'],
            description='Bayesian authority, Bayesian+GNN shadow, or repair-disabled GNN'),
        DeclareLaunchArgument('gnn_model_artifact', default_value=''),
        Node(package='robot_mapping', executable='slam_backend', parameters=[repair, {
            **common,
            'run_id': LaunchConfiguration('run_id'),
            'mutation_enabled': ParameterValue(
                LaunchConfiguration('mutation_enabled'), value_type=bool),
            'observation_robust_model': LaunchConfiguration('observation_robust_model'),
            'observation_robust_scale': ParameterValue(
                LaunchConfiguration('observation_robust_scale'), value_type=float),
            'repair_strategy': LaunchConfiguration('repair_strategy'),
            'repair_region_policy': LaunchConfiguration('repair_region_policy')}]),
        Node(package='robot_mapping', executable='landmark_health_estimator',
             # Always load the complete, versioned runtime defaults first.  A
             # calibrated artifact overrides them but may never cause omitted
             # controls to fall back silently to C++ constructor defaults.
             parameters=[health, LaunchConfiguration('health_config'), {
                 **common, 'run_id': LaunchConfiguration('run_id')}],
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('health_detector'), "' != 'gnn'"]))),
        Node(package='robot_mapping', executable='gnn_health_node.py',
             parameters=[{**common,
                          'model_artifact': LaunchConfiguration('gnn_model_artifact')}],
             remappings=[('bayesian_landmark_health', 'landmark_health')],
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('health_detector'), "' == 'shadow'"]))),
        Node(package='robot_mapping', executable='gnn_health_node.py',
             name='gnn_health_node_authoritative',
             parameters=[{**common,
                          'model_artifact': LaunchConfiguration('gnn_model_artifact')}],
             remappings=[('gnn_landmark_health', 'landmark_health')],
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('health_detector'), "' == 'gnn'"]))),
        Node(package='robot_mapping', executable='localized_repair_manager',
             parameters=[repair, {**common, 'run_id': LaunchConfiguration('run_id'),
                                  'mutation_enabled': ParameterValue(
                                      LaunchConfiguration('mutation_enabled'), value_type=bool),
                                  'repair_strategy': LaunchConfiguration('repair_strategy'),
                                  'repair_region_policy': LaunchConfiguration(
                                      'repair_region_policy')}],
             condition=IfCondition(PythonExpression([
                 "'", LaunchConfiguration('health_detector'), "' != 'gnn'"]))),
    ])
