import importlib.util, json, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]

def test_stage_matrix_covers_a_through_h_and_records_truth():
    matrix=json.loads((ROOT/'src/tools/datasets/scenarios/baseline_matrix.json').read_text())
    assert [t['id'][:7] for t in matrix['trials']] == [f'stage_{c}' for c in 'abcdefgh']
    assert '/simulator_ground_truth' in matrix['topics']
    assert all('expected' in trial and 'event' in trial for trial in matrix['trials'])

def test_quantitative_evaluator_reports_safety_metrics():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('evaluation',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    metrics=module.evaluate([
      {'truth':'healthy','prediction':'healthy','repair_committed':False},
      {'truth':'moved','prediction':'moved','repair_committed':True,'translation_error':0.1,'rotation_error':0.02,'localized_factor_count':8,'optimization_duration_seconds':0.01}])
    assert metrics['accuracy']==1.0 and metrics['false_repair_rate']==0.0
    assert metrics['translation_rmse']==0.1

def test_evaluator_reports_calibration_slam_consistency_and_ablations():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('evaluation_extended',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[
      {'truth':'healthy','prediction':'healthy','probabilities':{'healthy':.9,'moved':.1},'ablation':'proposed','trajectory_absolute_error':[.1,0,0],'relative_translation_error':.05,'relative_rotation_error':.01,'nis':5.8,'nees':5.5},
      {'truth':'moved','prediction':'moved','probabilities':{'healthy':.05,'moved':.95},'ablation':'proposed','repair_committed':True,'localized_factor_count':10,'global_factor_count':100,'local_error':1.1,'global_oracle_error':1.0,'local_to_global_error_ratio':1.1,'region_policy':'graph_hop'}]
    metrics=module.evaluate(rows,bootstrap_iterations=20,seed=7)
    assert metrics['expected_calibration_error'] is not None
    assert metrics['ate_rmse']==0.1
    assert metrics['localized_graph_fraction_mean']==0.1
    assert 'proposed' in metrics['ablations'] and 'graph_hop' in metrics['repair_region_policies']
    assert 'accuracy' in metrics['confidence_intervals']

def test_repair_audit_reports_held_out_pixels_and_runtime_ratio():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('repair_evaluation',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'truth':'moved','prediction':'moved','repair_committed':True,
           'localized_factor_count':20,'global_factor_count':100,
           'local_error':1.01,'global_oracle_error':1.0,
           'local_to_global_error_ratio':1.01,'local_to_global_runtime_ratio':.4,
           'held_out_pixel_rmse_before':5.,'held_out_pixel_rmse_after':2.}]
    metrics=module.evaluate(rows,bootstrap_iterations=5,seed=1)
    assert metrics['local_to_global_runtime_ratio_mean']==.4
    assert metrics['held_out_pixel_rmse_before_mean']==5.
    assert metrics['held_out_pixel_rmse_after_mean']==2.

def test_safety_rate_counts_no_proposal_trials_as_safe_evidence():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('safety_evaluation',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'trial_id':'healthy-a','truth':'healthy','repair_committed':False,
           'outcome':'no_proposal'},
          {'trial_id':'fault-a','truth':'robot_fault','repair_committed':False,
           'outcome':'rejected'}]
    assert module.evaluate(rows,bootstrap_iterations=0)['false_repair_rate']==0.0

def test_static_control_drift_reference_is_reported_for_h2_gate():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('drift_evaluation',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'trial_id':'static-a','truth':'healthy','repair_committed':False,
           'static_control_drift_reference':.02},
          {'trial_id':'moved-a','truth':'moved','repair_committed':True,
           'unaffected_state_drift':.01}]
    result=module.evaluate(rows,bootstrap_iterations=0)
    assert result['static_control_drift_p95']==.02
    assert result['unaffected_state_drift_p95']==.01

def test_repair_trial_rates_distinguish_no_proposal_rejection_and_commit():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('repair_rates',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'trial_id':'healthy','truth':'healthy','repair_committed':False,'outcome':'no_proposal'},
          {'trial_id':'moved-rejected','truth':'moved','repair_committed':False,'outcome':'rejected'},
          {'trial_id':'moved-committed','truth':'moved','repair_committed':True,
           'outcome':'committed','position_error_before':.2,'position_error_after':.08}]
    result=module.evaluate(rows,bootstrap_iterations=0)
    assert result['proposal_trial_rate']==2/3
    assert result['rejection_trial_rate']==.5
    assert result['moved_repair_success_rate']==.5
    assert result['moved_repair_opportunity_rate']==1.0

    rows.append({'trial_id':'moved-unobservable','truth':'moved',
                 'repair_committed':False,'outcome':'no_proposal'})
    conditional=module.evaluate(rows,bootstrap_iterations=0)
    assert conditional['moved_repair_success_rate']==.5
    assert conditional['moved_repair_opportunity_rate']==2/3

def test_false_alarm_rate_counts_episodes_not_repeated_frames():
    path=ROOT/'src/tools/evaluation/evaluate.py';spec=importlib.util.spec_from_file_location('alarm_episodes',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'trial_id':'a','run_id':'a','landmark_id':1,'timestamp':t,
           'truth':'healthy','prediction':prediction}
          for t,prediction in [(0,'healthy'),(1,'moved'),(2,'moved'),(3,'healthy'),(3600,'healthy')]]
    assert module.evaluate(rows,bootstrap_iterations=0)['false_moved_alarms_per_simulated_hour']==1.0

    transient=[{'trial_id':'b','run_id':'b','landmark_id':1,'timestamp':t,
                'truth':'healthy','prediction':prediction}
               for t,prediction in [(0,'healthy'),(.1,'moved'),(.9,'moved'),(3600,'healthy')]]
    assert module.evaluate(transient,bootstrap_iterations=0)['false_moved_alarms_per_simulated_hour']==0.0

def test_repair_proposals_retain_fit_data_and_reserve_three_held_out_observations():
    source=(ROOT/'src/mapping/src/landmark_health_estimator.cpp').read_text()
    state_machine=(ROOT/'src/mapping/src/health_state_machine.cpp').read_text()
    config=(ROOT/'src/mapping/config/health.yaml').read_text()
    assert 'minimum_repair_observations' in source
    assert 'minimum_repair_observations: 6' in config
    assert 'minimum_moved_viewpoints' in source
    assert 'minimum_moved_viewpoints: 3' in config
    assert 'post_repair_miss_grace_seconds: 10.0' in config
    assert 'miss_confirmation_count: 6' in config
    assert 'preceding_misses >= miss_confirmation_count_' in source
    assert 'diagnostic.innovation_mahalanobis <= residual_threshold_' in source
    assert 'diagnostic.innovation_mahalanobis > residual_threshold_' in source
    assert 'timestamp > grace->second' in state_machine

def test_health_evidence_updates_are_rate_invariant_in_simulated_time():
    source=(ROOT/'src/mapping/src/landmark_health_estimator.cpp').read_text()
    config=(ROOT/'src/mapping/config/health.yaml').read_text()
    state=(ROOT/'src/mapping/include/robot_mapping/health_state_machine.hpp').read_text()
    assert 'evidence_update_period' in source
    assert 'timestamp - state.last_evidence_update_timestamp < evidence_update_period_' in source
    assert 'last_evidence_update_timestamp{-1.}' in state
    assert 'evidence_update_period: 0.10' in config


def test_static_and_fault_calibration_produces_conditioned_thresholds():
    path=ROOT/'src/tools/evaluation/calibrate_thresholds.py';spec=importlib.util.spec_from_file_location('calibration',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    static=[{'truth':'healthy','innovation_mahalanobis':i/10,'detection_margin':30+i,'projected_area':500+i,'neighbor_inconsistency_fraction':0.0} for i in range(20)]
    faults=[{'truth':'moved','innovation_mahalanobis':30,'detection_margin':50,'projected_area':800} for _ in range(5)]
    params=module.calibrate(static+faults)['landmark_health_estimator']['ros__parameters']
    assert params['residual_threshold']>1.0 and params['confirmation_count']==4

def test_health_model_calibration_is_invariant_to_same_bin_frame_duplicates():
    path=ROOT/'src/tools/evaluation/calibrate_models.py';spec=importlib.util.spec_from_file_location('rate_invariant_calibration',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for state_index,state in enumerate(module.STATES):
        for sample in range(5):
            rows.append({'trial_id':state,'landmark_id':0,'timestamp':sample*.2,
                         'truth':state,'innovation_mahalanobis':state_index+sample*.1,
                         'quality_score':.8,'neighbor_inconsistency_fraction':.1,
                         'candidate_pose_dispersion':.01,'was_detected':True})
    duplicated=[]
    for row in rows:
        duplicated.extend([row,{**row,'timestamp':row['timestamp']+.01}])
    assert module.hmm_model(rows)==module.hmm_model(duplicated)

def test_threshold_calibration_ignores_missing_and_nonfinite_residuals():
    path=ROOT/'src/tools/evaluation/calibrate_thresholds.py';spec=importlib.util.spec_from_file_location('calibration_missing',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    static=[{'truth':'healthy','innovation_mahalanobis':i/10} for i in range(20)]
    incomplete=[{'truth':'healthy','innovation_mahalanobis':value}
                for value in (None, float('nan'), float('inf'))]
    params=module.calibrate(static+incomplete)['landmark_health_estimator']['ros__parameters']
    assert params['residual_threshold']>1.0

def test_threshold_calibration_uses_unmutated_healthy_controls():
    path=ROOT/'src/tools/evaluation/calibrate_thresholds.py';spec=importlib.util.spec_from_file_location('calibration_controls',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    controls=[{'truth':'healthy','event_expected':False,
               'innovation_mahalanobis':1+i/10} for i in range(20)]
    coupled=[{'truth':'healthy','event_expected':True,
              'innovation_mahalanobis':500+i} for i in range(20)]
    calibrated=module.calibrate(controls+coupled)
    health=calibrated['landmark_health_estimator']['ros__parameters']
    backend=calibrated['slam_backend']['ros__parameters']
    assert health['residual_threshold'] == 3.0
    assert backend['health_candidate_residual_threshold'] == health['residual_threshold']

def test_threshold_calibration_uses_sustained_sequence_baselines():
    path=ROOT/'src/tools/evaluation/calibrate_thresholds.py';spec=importlib.util.spec_from_file_location('calibration_sequences',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    controls=[]
    for trial in range(20):
        for sample, residual in enumerate((1., 2., 60.)):
            controls.append({'truth':'healthy','event_expected':False,
                             'trial_id':f'control-{trial}','landmark_id':0,
                             'timestamp':sample,'innovation_mahalanobis':residual})
    health=module.calibrate(controls)['landmark_health_estimator']['ros__parameters']
    assert health['residual_threshold'] == 3.0

def test_study_merges_backend_and_estimator_threshold_sections():
    source=(ROOT/'src/tools/evaluation/run_study.py').read_text()
    assert 'for node_name, node_config in thresholds.items()' in source
    assert 'calibrated.setdefault(node_name, {}).setdefault("ros__parameters", {}).update' in source

def test_covariance_and_hmm_models_are_fit_from_labeled_data():
    path=ROOT/'src/tools/evaluation/calibrate_models.py';spec=importlib.util.spec_from_file_location('model_calibration',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for state_index,state in enumerate(module.STATES):
      for index in range(8):
        rows.append({'truth':state,'sequence_id':state,'timestamp':index,'range':1+index/10,'incidence_angle':.1*index,'projected_area':500-index*10,'detection_margin':30+index,'blur_score':.5,'illumination_score':.5,'visible_fraction':1.,'translation_error_xyz':[.01*(index+1)]*3,'rotation_error_rpy':[.005*(index+1)]*3,'innovation_mahalanobis':state_index+index/10,'quality_score':max(.1,1-state_index/10),'neighbor_inconsistency_fraction':state_index/10})
    calibrated=module.calibrate(rows)
    covariance=calibrated['observation_manager']['ros__parameters'];hmm=calibrated['landmark_health_estimator']['ros__parameters']
    assert hmm['minimum_repair_observations'] == 6
    assert hmm['minimum_moved_viewpoints'] == 3
    assert len(covariance['translation_log_variance_coefficients'])==8
    assert len(hmm['transition_matrix'])==25 and len(hmm['emission_feature_means'])==25
    assert module.canonical_state('translated')=='moved'

def test_covariance_fit_prefers_recorded_observation_covariance_over_graph_error():
    path=ROOT/'src/tools/evaluation/calibrate_models.py';spec=importlib.util.spec_from_file_location('covariance_target',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for index in range(30):
        rows.append({'range':1+index/100,'incidence_angle':.1,
                     'projected_area':500.,'detection_margin':40.,
                     'translation_error_xyz':[10.,10.,10.],
                     'rotation_error_rpy':[3.,3.,3.],
                     'measurement_covariance_diagonal':[.002,.002,.002,.003,.003,.003]})
    fitted=module.covariance_model(rows)
    feature=np.asarray(module.features(rows[0]))
    translation=math.exp(float(feature @ np.asarray(fitted['translation_log_variance_coefficients'])))
    rotation=math.exp(float(feature @ np.asarray(fitted['rotation_log_variance_coefficients'])))
    assert translation < .01
    assert rotation < .01
    assert module.canonical_state('removed')=='missing'


def test_quantitative_evaluation_reports_safety_metrics():
    path = ROOT / 'src/tools/evaluation/evaluate.py'
    spec = importlib.util.spec_from_file_location('quantitative_safety', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        {'trial_id': 'moved', 'run_id': 'moved', 'truth': 'moved',
         'prediction': 'moved', 'probabilities': {'moved': .95},
         'repair_committed': True, 'position_error_before': .12,
         'position_error_after': .08,
         'recovery_improvement': .2},
        {'trial_id': 'healthy', 'run_id': 'healthy', 'truth': 'healthy',
         'prediction': 'healthy', 'probabilities': {'moved': .01},
         'repair_committed': False},
    ]
    metrics = module.evaluate(rows, bootstrap_iterations=0)
    assert metrics['false_repair_rate'] == 0.0
    assert metrics['position_error_after_max'] == .08
    assert metrics['positive_recovery_rate'] == 1.0
    assert metrics['absolute_accuracy_nonworsening_rate'] == 1.0


def test_headline_metrics_exclude_repair_comparator_rows():
    path = ROOT / 'src/tools/evaluation/evaluate.py'
    spec = importlib.util.spec_from_file_location('publication_eval_primary', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        {'trial_id': 'proposed', 'truth': 'moved', 'prediction': 'moved',
         'ablation': 'proposed', 'repair_strategy': 'new_landmark_epoch',
         'region_policy': 'observation_induced', 'repair_committed': True,
         'position_error_before': .2, 'position_error_after': .05,
         'localized_factor_count': 10, 'global_factor_count': 100},
        {'trial_id': 'global', 'truth': 'moved', 'prediction': 'healthy',
         'ablation': 'proposed', 'repair_strategy': 'global_epoch_optimization',
         'region_policy': 'global_graph', 'repair_committed': True,
         'position_error_before': .2, 'position_error_after': .3,
         'localized_factor_count': 100, 'global_factor_count': 100},
    ]
    metrics = module.evaluate(rows, bootstrap_iterations=20, seed=3)
    assert metrics['moved_recall'] == 1.0
    assert metrics['localized_graph_fraction_mean'] == .1
    assert 'global_epoch_optimization' in metrics['repair_strategies']


def test_decision_metrics_join_dynamic_simulator_truth():
    source = (ROOT / 'localization_tools/extract_features.py').read_text()
    decision_block = source[source.index('decisions = []'):source.index('repairs = []')]
    assert 'ground_truth = nearest(truth, timestamp, alignment_tolerance)' in decision_block
    assert 'ground_truth.tag_poses[index]' in decision_block


def test_global_oracle_does_not_fit_held_out_repair_factors():
    source = (ROOT / 'src/mapping/src/repair/repair_planner.cpp').read_text()
    assert 'global_training.graph.remove(factor_index)' in source
    assert 'comparable_training_graph.error(global_snapshot.values)' in source
    assert 'comparable_training_graph.error(plan.candidate.values)' in source
    assert 'repaired_landmark_key' in source


def test_health_reference_is_stabilized_then_guardedly_updated_per_epoch():
    source = (ROOT / 'src/mapping/src/slam_backend.cpp').read_text()
    config = (ROOT / 'src/mapping/config/repair.yaml').read_text()
    assert 'health_reference_warmup_observations' in source
    assert 'health_reference_observation_count_' in source
    assert 'prefit_innovation <= health_candidate_residual_threshold_' in source
    assert 'health_reference_update_gain: 0.1' in config


def test_diagnosis_and_repair_use_separate_viewpoint_geometry():
    source = (ROOT / 'src/mapping/src/slam_backend.cpp').read_text()
    config = (ROOT / 'src/mapping/config/repair.yaml').read_text()
    assert 'health_minimum_viewpoint_translation' in source
    assert 'health_minimum_viewpoint_rotation' in source
    assert 'health_minimum_viewpoint_translation: 0.0' in config
    assert 'health_minimum_viewpoint_rotation: 0.0' in config
    assert 'repair_minimum_viewpoint_translation: 0.03' in config
    assert 'repair_minimum_viewpoint_rotation: 0.02' in config
    assert 'health_reference_warmup_observations: 6' in config


def test_health_launch_layers_complete_defaults_before_calibrated_model():
    source = (ROOT / 'src/bringup/launch/repair_pipeline.launch.py').read_text()
    assert "parameters=[health, LaunchConfiguration('health_config')" in source


def test_repair_fit_uses_only_post_change_observations_and_matching_poses():
    source = (ROOT / 'src/mapping/src/landmark_health_estimator.cpp').read_text()
    assert 'last_healthy_timestamp' in source
    assert 'for (const auto& observation_id : diagnostic.observation_ids)' in source
    assert 'high_residual_boundary_observation' in source
    assert 'observation_timestamp <= epoch_start_timestamp' in source
    assert 'last_healthy_moved_probability >= repair_boundary_moved_probability_' in source
    assert 'last_healthy_moved_probability < repair_boundary_moved_probability_' in source
    assert 'proposal.observation_ids = std::move(post_change_observation_ids)' in source
    assert 'proposal.adjustable_robot_pose_indices.assign(post_change_pose_indices.begin()' in source


def test_connected_pose_region_contains_intervening_odometry_states():
    source = (ROOT / 'src/mapping/src/repair/repair_planner.cpp').read_text()
    assert 'std::minmax_element(' in source
    assert 'request.adjustable_robot_pose_indices.begin()' in source
    assert "symbol.chr() == 'x'" in source
    assert 'estimated_local_factor_count' in source
    assert 'maximum_local_factor_fraction' in source
    assert 'minimum connected repair region exceeds factor budget' in source


def test_local_repair_budget_retains_bounded_development_margin():
    config = (ROOT / 'src/mapping/config/repair.yaml').read_text()
    assert 'repair_maximum_local_factor_fraction: 0.35' in config


def test_robot_fault_evidence_requires_measured_inconsistent_neighbors():
    message = (ROOT / 'src/interfaces/msg/GraphDiagnostic.msg').read_text()
    backend = (ROOT / 'src/mapping/src/slam_backend.cpp').read_text()
    estimator = (ROOT / 'src/mapping/src/landmark_health_estimator.cpp').read_text()
    evidence = (ROOT / 'src/mapping/src/health_evidence.cpp').read_text()
    assert 'inconsistent_neighbor_landmark_count' in message
    assert 'inconsistent_neighbor_landmarks.insert(other_id)' in backend
    assert 'signals.inconsistent_neighbors >= thresholds.minimum_robot_fault_neighbors' in evidence
    assert 'recent_high_residuals_.size() >=' in estimator
    assert 'robot_fault_consensus_window_seconds_' in estimator
    assert 'shared_pose_inconsistency' not in backend
    assert 'supported_shared_count' not in backend
    assert 'pose-correction-based override' in backend


def test_committed_repair_resets_superseded_landmark_health_epoch():
    estimator = (ROOT / 'src/mapping/src/landmark_health_estimator.cpp').read_text()
    state_machine = (ROOT / 'src/mapping/src/health_state_machine.cpp').read_text()
    assert 'RepairStatus::COMMITTED' in estimator
    assert 'state_machine_.commit_repair(landmark_id' in estimator
    assert 'states_.erase(landmark_id)' in state_machine


def test_moved_evidence_separates_propagated_neighbors_from_global_fault():
    evidence = (ROOT / 'src/mapping/src/health_evidence.cpp').read_text()
    assert 'result.target_local_displacement' in evidence
    assert 'thresholds.minimum_robot_fault_neighbor_inconsistency' in evidence
    assert 'thresholds.maximum_target_local_neighbor_inconsistency' in evidence
    assert 'result.target_local_displacement || result.shared_robot_fault' in evidence
    assert 'result.supported_innovation = signals.innovation' in evidence


def test_target_local_evidence_is_not_suppressed_by_stale_run_context():
    estimator = (ROOT / 'src/mapping/src/landmark_health_estimator.cpp').read_text()
    assert 'recent_shared_fault_timestamps_' not in estimator
    assert 'if (evidence.target_local_displacement && !post_fault_incoherent_candidate)' in estimator
    assert 'previous_state == HealthState::ROBOT_FAULT' in estimator
    assert 'diagnostic.candidate_pose_dispersion > maximum_single_neighbor_candidate_dispersion_' in estimator
    assert 'evidence.shared_robot_fault || post_fault_incoherent_candidate' in estimator


def test_feature_extraction_sorts_duplicate_timestamps_without_comparing_messages():
    source = (ROOT / 'localization_tools/extract_features.py').read_text()
    assert source.count('key=lambda item: item[0]') >= 4
    assert 'decision_identity_counts = {}' in source
    assert '"decision_id": f"{decision_identity_base}:{decision_ordinal}"' in source
    assert 'odometry_by_stamp[timestamp] = (bag_time, message)' in source
    assert 'for timestamp in sorted(odometry_by_stamp)' in source
    assert 'observations = sorted(observation_rows_by_id.values()' in source
