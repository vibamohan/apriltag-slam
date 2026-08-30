cmake_minimum_required(VERSION 3.16)
project(robot_perception)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(apriltag_msgs REQUIRED)
find_package(robot_interfaces REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
add_executable(observation_manager src/observation_manager.cpp)
target_include_directories(observation_manager PRIVATE include)
target_link_libraries(observation_manager PRIVATE
  rclcpp::rclcpp
  apriltag_msgs::apriltag_msgs
  robot_interfaces::robot_interfaces
  tf2_ros::tf2_ros
  tf2::tf2
  geometry_msgs::geometry_msgs)
target_link_libraries(observation_manager PRIVATE sensor_msgs::sensor_msgs)
target_compile_features(observation_manager PUBLIC cxx_std_17)
install(TARGETS observation_manager DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_observation_fields test/test_observation_fields.cpp)
  target_include_directories(test_observation_fields PRIVATE include)
  target_link_libraries(test_observation_fields robot_interfaces::robot_interfaces)
endif()
ament_package()
