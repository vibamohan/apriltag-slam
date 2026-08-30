import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def load(relative):
    if relative == 'localization_tools/datasets.py':
        import importlib
        return importlib.import_module('localization_tools.datasets')
    path = ROOT / relative
    spec=importlib.util.spec_from_file_location(path.stem, path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def test_worlds_are_well_formed_sdf():
    for name in ('static_world', 'noisy_camera_world', 'corridor_world',
                 'cluttered_office_world', 'open_room_world'):
        root=ET.parse(ROOT/'src/simulation/worlds'/f'{name}.sdf').getroot(); world=root.find('world')
        assert root.tag == 'sdf'; assert world is not None; assert world.find("light[@name='sun']") is not None
def test_static_world_has_unique_landmarks():
    text=(ROOT/'src/simulation/worlds/static_world.sdf').read_text()
    for tag_id in range(6): assert f'Apriltag36_11_{tag_id:05d}' in text
def test_tag_models_are_self_contained_gazebo_pbr_assets():
    models=ROOT/'src/simulation/models'
    for tag_id in range(6):
        model=models/f'Apriltag36_11_{tag_id:05d}'
        root=ET.parse(model/'model.sdf').getroot()
        assert root.attrib['version'] == '1.10'
        # The detector edge spans 80% of the PNG; a 0.25 m card yields a calibrated 0.20 m tag.
        assert root.find('.//plane/size').text == '0.25 0.25'
        albedo=root.find('.//pbr/metal/albedo_map')
        assert albedo is not None and (model/albedo.text).is_file()
        assert not list(model.glob('materials/scripts/*'))
def test_simulation_package_has_no_external_asset_install():
    cmake=(ROOT/'src/simulation/CMakeLists.txt').read_text()
    assert 'gazebo_apriltag' not in cmake and '../../' not in cmake

def test_dataset_manifest_references_valid_unique_trials():
    manifest=json.loads((ROOT/'src/tools/datasets/scenarios/baseline_matrix.json').read_text())
    worlds={path.stem for path in (ROOT/'src/simulation/worlds').glob('*.sdf')}
    ids=[trial['id'] for trial in manifest['trials']]
    assert manifest['schema_version'] == 2 and len(ids) == len(set(ids))
    assert manifest['duration_seconds'] > 0 and '/imu/data' in manifest['topics']
    for trial in manifest['trials']:
        assert trial['world'] in worlds and trial['seed'] >= 0
        defaults={'camera_noise_stddev':0.003,'gyro_noise_stddev':0.002,'accelerometer_noise_stddev':0.03}
        for key,default in defaults.items():
            assert trial.get(key,default) >= 0

def test_robot_spawns_with_ground_referenced_footprint_and_normalized_imu():
    launch=(ROOT/'src/bringup/launch/simulation.launch.py').read_text()
    bridge=(ROOT/'src/bringup/config/bridge.yaml').read_text()
    sensors=(ROOT/'src/robot/xacro/sensors.xacro').read_text()
    assert "'-z','0.0'" in launch
    assert "executable='imu_normalizer'" in launch
    assert 'ros_topic_name: /imu/gz/data' in bridge
    assert 'gz_topic_name: /camera_info' in bridge
    assert '<camera_info_topic>camera_info</camera_info_topic>' in sensors

def test_camera_tag_covariance_and_visibility_configuration_are_consistent():
    sensors=(ROOT/'src/robot/xacro/sensors.xacro').read_text()
    apriltag=(ROOT/'src/perception/config/apriltag.yaml').read_text()
    covariance=(ROOT/'src/perception/config/covariance.yaml').read_text()
    observations=(ROOT/'src/perception/src/observation_manager.cpp').read_text()
    backend=(ROOT/'src/mapping/src/slam_backend.cpp').read_text()
    assert '<update_rate>10</update_rate>' in sensors
    assert '<width>640</width><height>360</height>' in sensors
    assert '<fx>350</fx><fy>350</fy><cx>320</cx><cy>180</cy>' in sensors
    assert 'size: 0.20' in apriltag and 'sizes: [0.20, 0.20, 0.20, 0.20, 0.20, 0.20]' in apriltag
    assert 'declare_parameter<double>("tag_size", .2)' in observations
    assert 'translation_sigma_base: 0.02' in covariance
    assert 'rotation_sigma_base: 0.03' in covariance
    assert 'std::pow(554.0 * .2 / z, 2)' in backend
    assert 'm.predicted_projected_area > 400' in backend

def test_publication_manifest_has_balanced_primary_and_bounded_comparators():
    module=load('localization_tools/datasets.py')
    diagnosis=module.generate('diagnosis',10,5)
    repair=module.generate('repair',10,5)
    assert len([row for row in diagnosis['trials'] if row['observation_robust_model']=='least_squares']) == 520
    assert len(diagnosis['trials']) == 700
    assert len(repair['trials']) == 1120
    cluttered=[row for row in diagnosis['trials'] if row['world']=='cluttered_office_world']
    assert all(row['trajectory_config']=='trajectory_cluttered_office.yaml' for row in cluttered)
