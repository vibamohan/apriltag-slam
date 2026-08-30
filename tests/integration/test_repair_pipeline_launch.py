import subprocess
import time
import unittest

import launch
import launch_testing
import pytest
from launch.actions import ExecuteProcess


@pytest.mark.launch_test
def generate_test_description():
    process = ExecuteProcess(
        cmd=['ros2', 'launch', 'robot_bringup', 'repair_pipeline.launch.py'],
        output='screen')
    return launch.LaunchDescription(
        [process, launch_testing.actions.ReadyToTest()]), {'pipeline': process}


class TestRepairPipeline(unittest.TestCase):
    def test_all_nodes_start(self):
        expected = {
            '/slam_backend', '/landmark_health_estimator',
            '/localized_repair_manager'}
        deadline = time.monotonic() + 20
        found = set()
        while time.monotonic() < deadline:
            result = subprocess.run(
                ['ros2', 'node', 'list', '--no-daemon', '--spin-time', '1'],
                text=True, capture_output=True, timeout=15)
            found = set(result.stdout.splitlines())
            if expected.issubset(found):
                break
            time.sleep(0.5)
        self.assertTrue(expected.issubset(found), f'Missing pipeline nodes: {expected - found}')
