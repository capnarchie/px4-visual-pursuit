cmake_minimum_required(VERSION 3.20)
project(pursuit_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  worlds
  config
  launch
  models
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
