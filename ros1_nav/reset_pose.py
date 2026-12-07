#!/usr/bin/env python3
"""只作用于当前 Gazebo 仿真；不适用于实际机器人。"""
import time
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState
from std_srvs.srv import Empty

def reset():
    rospy.wait_for_service("/gazebo/set_model_state", timeout=15)
    state = ModelState()
    state.model_name = "turtlebot3_burger"
    state.pose.orientation.w = 1.0
    state.reference_frame = "world"
    response = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)(state)
    if not response.success:
        raise RuntimeError(response.status_message)
    rospy.wait_for_service("/move_base/clear_costmaps", timeout=15)
    rospy.ServiceProxy("/move_base/clear_costmaps", Empty)()
    time.sleep(1.5)

if __name__ == "__main__":
    rospy.init_node("stage1_reset", anonymous=True)
    reset()
