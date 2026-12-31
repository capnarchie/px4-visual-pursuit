cmake_minimum_required(VERSION 3.20)
project(pursuit_detector)

# Standard C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(OpenVINO REQUIRED)

# Executable: color_detector (Week 3 baseline)
add_executable(color_detector src/color_detector.cpp)
ament_target_dependencies(color_detector
  rclcpp
  sensor_msgs
  vision_msgs
  cv_bridge
)
target_link_libraries(color_detector ${OpenCV_LIBRARIES})

# Executable: yolo_detector (Week 4 OpenVINO FP32)
add_executable(yolo_detector src/yolo_detector.cpp)
ament_target_dependencies(yolo_detector
  rclcpp
  sensor_msgs
  std_msgs
  vision_msgs
  cv_bridge
)
target_link_libraries(yolo_detector ${OpenCV_LIBRARIES} openvino::runtime)

# Executable: sky_detector (v3.0 Counter-UAV sky-silhouette detector)
add_executable(sky_detector src/sky_detector.cpp)
ament_target_dependencies(sky_detector
  rclcpp
  sensor_msgs
  vision_msgs
  cv_bridge
)
target_link_libraries(sky_detector ${OpenCV_LIBRARIES})

install(TARGETS
  color_detector
  yolo_detector
  sky_detector
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
