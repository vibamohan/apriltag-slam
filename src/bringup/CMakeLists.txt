cmake_minimum_required(VERSION 3.16)
project(robot_bringup)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch config rviz DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)
  ament_add_pytest_test(test_package_contracts ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/test_package_contracts.py)
  ament_add_pytest_test(test_world_contracts ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/simulation/test_world_contracts.py)
  set(SIMULATION_CONTRACT_TEST ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/simulation/test_simulation_launch.py)
  file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/ros_logs)
  function(add_scenario_smoke_test target world seed camera_noise gyro_noise accelerometer_noise)
    add_launch_test(${SIMULATION_CONTRACT_TEST}
      TARGET ${target}
      # The collector permits 120 s for software-rendered camera evidence.
      # Reserve separate startup and orderly-shutdown margin so CTest cannot
      # kill a scientifically valid slow-rendering run before JUnit is written.
      TIMEOUT 180
      LABELS "launch_test;scenario_smoke"
      ARGS
        "world:=${world}"
        "seed:=${seed}"
        "camera_noise_stddev:=${camera_noise}"
        "gyro_noise_stddev:=${gyro_noise}"
        "accelerometer_noise_stddev:=${accelerometer_noise}")
    set_tests_properties(${target} PROPERTIES
      RUN_SERIAL TRUE
      ENVIRONMENT "ROS_LOG_DIR=${CMAKE_CURRENT_BINARY_DIR}/ros_logs/${target}")
  endfunction()
  add_scenario_smoke_test(smoke_static_0042 static_world 42 0.003 0.002 0.03)
  add_scenario_smoke_test(smoke_static_0043 static_world 43 0.003 0.002 0.03)
  add_scenario_smoke_test(smoke_camera_noise_0101 noisy_camera_world 101 0.015 0.002 0.03)
  add_scenario_smoke_test(smoke_imu_noise_0201 static_world 201 0.003 0.008 0.12)
  add_launch_test(${CMAKE_CURRENT_SOURCE_DIR}/../../tests/integration/test_repair_pipeline_launch.py TIMEOUT 45)
endif()
ament_package()
