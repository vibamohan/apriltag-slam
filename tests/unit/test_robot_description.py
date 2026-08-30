from pathlib import Path
import shutil, subprocess
import pytest
ROOT = Path(__file__).resolve().parents[2]
def test_required_frames_are_declared():
    text = ''.join(p.read_text() for p in (ROOT/'src/robot').rglob('*.xacro'))
    for frame in ('base_link','camera_link','camera_optical_link','imu_link'): assert f'name="{frame}"' in text
    assert 'name="${side}_wheel_link"' in text
    for side in ('left', 'right'): assert f'<xacro:wheel side="{side}"' in text
def test_xacro_expands_to_valid_urdf_when_ros_is_available(tmp_path):
    if not shutil.which('xacro'): pytest.skip('xacro is only available in the ROS environment')
    output=tmp_path/'robot.urdf'; result=subprocess.run(['xacro',str(ROOT/'src/robot/urdf/robot.urdf.xacro'),'-o',str(output)],text=True,capture_output=True)
    assert result.returncode == 0, result.stderr
    assert '<robot' in output.read_text()
