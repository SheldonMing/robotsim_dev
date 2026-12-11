# 独立编译（不需要 colcon 工作空间）：
#   source /opt/ros/humble/setup.bash
#   cd ~/Projects/robosim-dev/moveit_practice
#   mkdir -p build && cd build && cmake .. && make
cmake_minimum_required(VERSION 3.16)
project(move_group_demo CXX)

set(CMAKE_CXX_STANDARD 17)

find_package(rclcpp REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(shape_msgs REQUIRED)

add_executable(move_group_demo move_group_demo.cpp)
ament_target_dependencies(move_group_demo
    rclcpp
    moveit_ros_planning_interface
    moveit_msgs
    shape_msgs
)