from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression

def generate_launch_description():
    share = Path(get_package_share_directory('robot_simulation'))
    gz_share = get_package_share_directory('ros_gz_sim')
    world = LaunchConfiguration('world')
    world_file = LaunchConfiguration('world_file')
    seed = LaunchConfiguration('seed')
    headless = LaunchConfiguration('headless')
    resources = f"{share / 'models'}:{share}"
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='static_world'),
        DeclareLaunchArgument(
            'world_file',
            default_value=PathJoinSubstitution([share, 'worlds', [world, '.sdf']])),
        DeclareLaunchArgument('seed', default_value='42'),
        DeclareLaunchArgument('headless', default_value='false'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resources),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(gz_share) / 'launch' / 'gz_sim.launch.py')),
            launch_arguments={'gz_args': [world_file, ' -r --seed ', seed, PythonExpression(["' -s' if '", headless, "' == 'true' else ''"])]}.items()),
    ])
