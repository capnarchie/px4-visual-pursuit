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
find_package(pursuit_localizer REQUIRED)
find_package(Eigen3 REQUIRED)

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

add_executable(cuav_interceptor_node src/cuav_interceptor_node.cpp)
ament_target_dependencies(cuav_interceptor_node
  rclcpp
  vision_msgs
  px4_msgs
  geometry_msgs
  nav_msgs
  std_msgs
  pursuit_localizer
)
target_link_libraries(cuav_interceptor_node Eigen3::Eigen)

install(TARGETS
  guidance_node
  cuav_interceptor_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
