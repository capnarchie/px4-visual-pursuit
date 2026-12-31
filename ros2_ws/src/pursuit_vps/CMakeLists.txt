cmake_minimum_required(VERSION 3.8)
project(pursuit_vps)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

include_directories(include ${EIGEN3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})

add_executable(vps_node src/vps_node.cpp)
ament_target_dependencies(vps_node
  rclcpp px4_msgs sensor_msgs geometry_msgs std_msgs cv_bridge)
target_link_libraries(vps_node ${OpenCV_LIBRARIES})

add_executable(mission_node src/mission_node.cpp)
ament_target_dependencies(mission_node
  rclcpp px4_msgs geometry_msgs std_msgs)

add_executable(ew_spoof_node src/ew_spoof_node.cpp)
ament_target_dependencies(ew_spoof_node
  rclcpp geometry_msgs std_msgs)

install(TARGETS vps_node mission_node ew_spoof_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY include/
  DESTINATION include)

ament_export_include_directories(include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_vps test/test_vps.cpp)
  target_include_directories(test_vps PRIVATE include ${EIGEN3_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(test_vps ${OpenCV_LIBRARIES})

  ament_add_gtest(test_gnss_integrity test/test_gnss_integrity.cpp)
  target_include_directories(test_gnss_integrity PRIVATE include ${EIGEN3_INCLUDE_DIR})
endif()

ament_package()
