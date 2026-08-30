cmake_minimum_required(VERSION 3.16)
project(robot_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LandmarkObservation.msg"
  "msg/GraphDiagnostic.msg"
  "msg/LandmarkHealth.msg"
  "msg/LearnedLandmarkHealth.msg"
  "msg/RepairProposal.msg"
  "msg/RepairStatus.msg"
  "msg/SimulatorGroundTruth.msg"
  "msg/VisibilityExpectation.msg"
  "srv/CommitRepair.srv"
  DEPENDENCIES builtin_interfaces geometry_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
