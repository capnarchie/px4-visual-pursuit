cmake_minimum_required(VERSION 3.20)
project(pursuit_guidance)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(px4_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(guidance_node src/guidance_node.cpp)
ament_target_dependencies(guidance_node
  rclcpp
  vision_msgs
  px4_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  std_msgs
)

install(TARGETS
  guidance_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
