cmake_minimum_required(VERSION 3.20)
project(pursuit_detector)

# Standard C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

# Executable: color_detector
add_executable(color_detector src/color_detector.cpp)
ament_target_dependencies(color_detector
  rclcpp
  sensor_msgs
  vision_msgs
  cv_bridge
)
target_link_libraries(color_detector ${OpenCV_LIBRARIES})

install(TARGETS
  color_detector
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
