FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-noetic-move-base \
    ros-noetic-dwa-local-planner \
    ros-noetic-turtlebot3 \
    ros-noetic-turtlebot3-gazebo \
    ros-noetic-turtlebot3-navigation \
    && rm -rf /var/lib/apt/lists/*

ENV TURTLEBOT3_MODEL=burger
RUN apt-get update && apt-get install -y --no-install-recommends xvfb xauth libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*
