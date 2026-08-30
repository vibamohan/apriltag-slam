from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[2]
EXPECTED={'bringup':'robot_bringup','robot':'robot_description','simulation':'robot_simulation','perception':'robot_perception','mapping':'robot_mapping','interfaces':'robot_interfaces','tools':'robot_tools'}
def test_exact_product_packages_exist():
    for directory,name in EXPECTED.items(): assert ET.parse(ROOT/'src'/directory/'package.xml').findtext('name') == name
def test_interfaces_have_required_fields():
    text=(ROOT/'src/interfaces/msg/LandmarkObservation.msg').read_text()
    for field in ('int32 id','geometry_msgs/Pose relative_pose','float64[36] covariance','float64 detection_margin','float64 projected_area','builtin_interfaces/Time timestamp'): assert field in text
def test_mapping_pipeline_sources_exist():
    mapping = ROOT / 'src' / 'mapping' / 'src'
    for name in ('slam_backend.cpp',
                 'landmark_health_estimator.cpp', 'localized_repair_manager.cpp'):
        assert (mapping / name).is_file()
    assert (mapping / 'repair' / 'repair_transaction.cpp').is_file()
