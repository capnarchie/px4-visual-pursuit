cmake_minimum_required(VERSION 3.20)
project(drone_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(px4_msgs REQUIRED)

add_executable(offboard_square src/offboard_square.cpp)
ament_target_dependencies(offboard_square rclcpp px4_msgs)

add_executable(offboard_hover src/offboard_hover.cpp)
ament_target_dependencies(offboard_hover rclcpp px4_msgs)

install(TARGETS
  offboard_square
  offboard_hover
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
