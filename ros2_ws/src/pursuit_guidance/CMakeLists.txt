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
target_include_directories(cuav_interceptor_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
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

add_executable(swarm_coordinator_node src/swarm_coordinator_node.cpp)
target_include_directories(swarm_coordinator_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(swarm_coordinator_node
  rclcpp
  px4_msgs
  geometry_msgs
  std_msgs
)
target_link_libraries(swarm_coordinator_node Eigen3::Eigen)

ament_export_include_directories(include)

install(DIRECTORY include/
  DESTINATION include
)

install(TARGETS
  guidance_node
  cuav_interceptor_node
  swarm_coordinator_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_swarm_allocator test/test_swarm_allocator.cpp)
  target_include_directories(test_swarm_allocator PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(test_swarm_allocator Eigen3::Eigen)
endif()

ament_package()
