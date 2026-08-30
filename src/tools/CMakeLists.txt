cmake_minimum_required(VERSION 3.16)
project(robot_tools)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  evaluation/evaluate.py
  evaluation/calibrate_thresholds.py
  evaluation/calibrate_models.py
  evaluation/analyze_qualification_failures.py
  evaluation/check_remediation_readiness.py
  evaluation/generate_remediation_report.py
  evaluation/generate_remediation_manifest.py
  evaluation/run_study.py
  evaluation/publication_study.py
  evaluation/generate_manuscript.py
  evaluation/check_manuscript.py
  evaluation/capture_environment.py
  evaluation/experiment_dashboard.py
  gnn/build_graph_dataset.py
  gnn/calibrate.py
  gnn/compare.py
  gnn/tune_bayesian.py
  gnn/train.py
  gnn/evaluate.py
  gnn/explain.py
  gnn/verify_parity.py
  gnn/visualize.py
  gnn/report.py
  gnn/split_guard.py
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY evaluation datasets/scenarios datasets/schemas gnn DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_remediation_tools test/test_remediation_tools.py)
endif()

ament_package()
