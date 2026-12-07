#!/usr/bin/env bash
source /opt/ros/noetic/setup.bash
for package in gazebo_ros move_base dwa_local_planner turtlebot3_gazebo turtlebot3_navigation; do
    if rospack find "$package" >/dev/null 2>&1; then
        echo "$package: available"
    else
        echo "$package: missing"
    fi
done
