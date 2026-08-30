import os
import sys
import time
import unittest
from pathlib import Path
import launch
import launch_testing
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from apriltag_msgs.msg import AprilTagDetectionArray
from nav_msgs.msg import Odometry
from robot_interfaces.msg import LandmarkHealth, LandmarkObservation, VisibilityExpectation
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
from tf2_msgs.msg import TFMessage
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

WORLD = next((value.split(':=', 1)[1] for value in sys.argv
              if value.startswith('world:=')), 'static_world')

@pytest.mark.launch_test
def generate_test_description():
    # launch_testing executes the test process in the same environment used to
    # construct this description.  Set the domain before rclpy is initialized
    # so both the assertions and every launched node are isolated from stale or
    # concurrently running simulation graphs.
    ros_domain_id = str(50 + os.getpid() % 150)
    os.environ['ROS_DOMAIN_ID'] = ros_domain_id
    os.environ['EGL_PLATFORM'] = 'surfaceless'
    os.environ['FASTDDS_BUILTIN_TRANSPORTS'] = 'UDPv4'
    launch_file = Path(get_package_share_directory('robot_bringup'))/'launch'/'simulation.launch.py'
    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(launch_file)),
        launch_arguments={
            'world': LaunchConfiguration('world'),
            'seed': LaunchConfiguration('seed'),
            'camera_noise_stddev': LaunchConfiguration('camera_noise_stddev'),
            'gyro_noise_stddev': LaunchConfiguration('gyro_noise_stddev'),
            'accelerometer_noise_stddev': LaunchConfiguration('accelerometer_noise_stddev'),
            'drive_trajectory': 'false',
            'rviz': 'false',
            'headless': 'true',
        }.items())
    return launch.LaunchDescription([
        DeclareLaunchArgument('world', default_value='static_world'),
        DeclareLaunchArgument('seed', default_value='42'),
        DeclareLaunchArgument('camera_noise_stddev', default_value='0.003'),
        DeclareLaunchArgument('gyro_noise_stddev', default_value='0.002'),
        DeclareLaunchArgument('accelerometer_noise_stddev', default_value='0.03'),
        SetEnvironmentVariable('GZ_PARTITION', f'robot_bringup_test_{os.getpid()}'),
        SetEnvironmentVariable('ROS_DOMAIN_ID', ros_domain_id),
        SetEnvironmentVariable('EGL_PLATFORM', 'surfaceless'),
        SetEnvironmentVariable('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4'),
        launch_testing.actions.ReadyToTest(),
        # Let the test process create transient-local TF subscriptions before
        # robot_state_publisher and static_transform_publisher emit their samples.
        TimerAction(period=2.0, actions=[simulation]),
    ])

class TestLiveSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(); cls.node = rclpy.create_node('simulation_contract_test')
    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node(); rclpy.shutdown()

    def collect(self, specifications, timeout=120.0):
        received = {}
        subscriptions = []
        for topic, message_type, predicate in specifications:
            qos = QoSProfile(depth=100)
            if topic == '/tf_static':
                qos = QoSProfile(
                    depth=100,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
            subscriptions.append(self.node.create_subscription(message_type, topic, lambda message, t=topic, p=predicate: received.setdefault(t, message) if p(message) else None, qos))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and len(received) < len(specifications): rclpy.spin_once(self.node, timeout_sec=0.1)
        for subscription in subscriptions: self.node.destroy_subscription(subscription)
        self.assertEqual({topic for topic, _, _ in specifications}, set(received), f'Missing live topics: {set(t for t,_,_ in specifications)-set(received)}')
        return received

    def test_sensors_odometry_detections_and_frames(self):
        specifications = [
            ('/camera/image_raw', Image, lambda m: m.width == 640 and m.header.frame_id == 'camera_optical_link'),
            ('/camera/camera_info', CameraInfo, lambda m: m.width == 640 and m.header.frame_id == 'camera_optical_link'),
            ('/imu/data', Imu, lambda m: bool(m.header.frame_id)),
            ('/joint_states', JointState, lambda m: {'left_wheel_joint','right_wheel_joint'}.issubset(set(m.name))),
            ('/raw_odom', Odometry, lambda m: m.child_frame_id == 'base_footprint'),
            ('/odom', Odometry, lambda m: m.header.frame_id == 'odom'),
        ]
        if WORLD == 'noisy_camera_world':
            specifications.extend([
                ('/visibility_expectations', VisibilityExpectation,
                 # This launch contract verifies reliable publication. Whether
                 # a mapped tag is expected in the current camera frustum is a
                 # scene-dependent scientific value validated by geometry and
                 # bag-based qualification tests, not a topic liveness gate.
                 lambda m: m.landmark_id >= 0 and m.schema_version >= 2),
                ('/landmark_health', LandmarkHealth,
                 lambda m: m.id >= 0 and len(m.state_probabilities) == 5),
            ])
        else:
            specifications.extend([
                ('/tag_detections', AprilTagDetectionArray,
                 lambda m: len(m.detections) > 0),
                ('/landmark_observations', LandmarkObservation,
                 lambda m: m.id >= 0 and m.detection_margin > 0.0),
            ])
        received = self.collect(specifications)
        if WORLD != 'noisy_camera_world':
            detection_stamp = received['/tag_detections'].header.stamp
            observation_stamp = received['/landmark_observations'].timestamp
            self.assertGreater(detection_stamp.sec * 1_000_000_000 + detection_stamp.nanosec, 0)
            self.assertGreater(observation_stamp.sec * 1_000_000_000 + observation_stamp.nanosec, 0)

    def test_00_tf_tree(self):
        static_pairs = set()
        def dynamic_ok(message):
            pairs = {(t.header.frame_id, t.child_frame_id) for t in message.transforms}
            return ('odom', 'base_footprint') in pairs
        def static_ok(message):
            static_pairs.update((t.header.frame_id, t.child_frame_id) for t in message.transforms)
            required = {
                ('map', 'odom'),
                ('base_footprint', 'base_link'),
                ('base_link', 'sensor_mast'),
                ('sensor_mast', 'camera_link'),
                ('camera_link', 'camera_optical_link'),
                ('base_link', 'imu_link'),
            }
            return required.issubset(static_pairs)
        self.collect([('/tf', TFMessage, dynamic_ok),('/tf_static', TFMessage, static_ok)], timeout=45.0)
