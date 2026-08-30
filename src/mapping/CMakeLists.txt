cmake_minimum_required(VERSION 3.16)
# Build the mapping package as two reusable logic libraries plus ROS executables.
# Keeping health inference separate from GTSAM lets its unit tests run cheaply.
project(robot_mapping)
find_package(ament_cmake REQUIRED)
find_package(GTSAM REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(robot_interfaces REQUIRED)
find_package(nav_msgs REQUIRED)

# Pure temporal/causal health logic; this target has no ROS dependency.
add_library(robot_mapping_health_model src/landmark_health_model.cpp src/health_evidence.cpp
  src/health_state_machine.cpp)
target_include_directories(robot_mapping_health_model PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(robot_mapping_health_model PUBLIC cxx_std_17)

# Graph mechanics, custom factors, repair planning, and transaction validation.
add_library(robot_mapping_gtsam_backend
  src/slam/diagnostic_coordinator.cpp
  src/slam/graph_update_coordinator.cpp
  src/slam/gtsam_backend.cpp
  src/slam/tag_observation_factor.cpp
  src/slam/tag_corner_factor.cpp
  src/slam/switchable_tag_observation_factor.cpp
  src/repair/repair_observation_selection.cpp
  src/repair/repair_coordinator.cpp
  src/repair/repair_planner.cpp
  src/repair/repair_transaction.cpp)
target_include_directories(robot_mapping_gtsam_backend PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(robot_mapping_gtsam_backend PUBLIC gtsam geometry_msgs::geometry_msgs
  robot_interfaces::robot_interfaces)
target_compile_features(robot_mapping_gtsam_backend PUBLIC cxx_std_17)

# These lightweight nodes use the health library but do not own the factor graph.
foreach(component landmark_health_estimator localized_repair_manager)
  add_executable(${component} src/${component}.cpp)
  target_include_directories(${component} PRIVATE include)
  target_link_libraries(${component} PRIVATE rclcpp::rclcpp robot_interfaces::robot_interfaces)
  target_compile_features(${component} PUBLIC cxx_std_17)
  install(TARGETS ${component} DESTINATION lib/${PROJECT_NAME})
endforeach()
target_link_libraries(landmark_health_estimator PRIVATE robot_mapping_health_model)
target_link_libraries(localized_repair_manager PRIVATE robot_mapping_gtsam_backend)

# The SLAM node links both policy layers and exposes the repair commit service.
add_executable(slam_backend src/slam_backend.cpp)
target_include_directories(slam_backend PRIVATE include)
target_link_libraries(slam_backend PRIVATE
  robot_mapping_gtsam_backend rclcpp::rclcpp robot_interfaces::robot_interfaces nav_msgs::nav_msgs)
target_compile_features(slam_backend PUBLIC cxx_std_17)

install(TARGETS robot_mapping_health_model robot_mapping_gtsam_backend slam_backend
  EXPORT robot_mapping_gtsam_targets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
# Export public headers and runtime configuration to the ROS installation tree.
install(DIRECTORY include/ DESTINATION include)
install(PROGRAMS src/gnn_health_node.py DESTINATION lib/${PROJECT_NAME})
ament_export_targets(robot_mapping_gtsam_targets HAS_LIBRARY_TARGET)
ament_export_dependencies(GTSAM)
# Unit tests exercise graph/repair and health logic without launching Gazebo.
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_gtsam_backend test/test_gtsam_backend.cpp)
  target_link_libraries(test_gtsam_backend robot_mapping_gtsam_backend)
  ament_add_gtest(test_landmark_health_model test/test_landmark_health_model.cpp)
  target_link_libraries(test_landmark_health_model robot_mapping_health_model)
endif()
ament_package()
