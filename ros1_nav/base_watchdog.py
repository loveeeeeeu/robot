#!/usr/bin/env python3
"""仅供 Gazebo：以单调时钟检查仲裁节点心跳；本节点是 /cmd_vel 唯一发布者。"""
import math
import threading
import time

import rospy
from geometry_msgs.msg import Twist

rospy.init_node("base_command_watchdog")
timeout = rospy.get_param("~timeout_s", 0.12)
lock = threading.Lock()
latest = None
received = None
publisher = rospy.Publisher("/cmd_vel", Twist, queue_size=1)


def on_command(msg):
    global latest, received
    with lock:
        if all(math.isfinite(value) for value in (msg.linear.x, msg.angular.z)):
            latest = msg
            received = time.monotonic()
        else:
            latest = None
            received = None


input_topic = rospy.get_param("~input_topic", "/cmd_vel_arbiter")
rospy.Subscriber(input_topic, Twist, on_command, queue_size=1)
try:
    while not rospy.is_shutdown():
        with lock:
            command = latest if received is not None and time.monotonic() - received <= timeout else None
        publisher.publish(command if command is not None else Twist())
        time.sleep(0.02)
finally:
    publisher.publish(Twist())
