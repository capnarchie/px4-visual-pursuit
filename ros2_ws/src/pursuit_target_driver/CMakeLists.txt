cmake_minimum_required(VERSION 3.20)
project(pursuit_target_driver)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(target_driver src/target_driver.cpp)
ament_target_dependencies(target_driver rclcpp geometry_msgs std_msgs)

install(TARGETS
  target_driver
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  pursuit_target_driver/aerial_target_driver.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME aerial_target_driver
)

ament_package()
