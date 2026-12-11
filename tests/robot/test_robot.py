from robot.robot import Robot
from config.constants import *
import time
import numpy as np
import zmq
import os


def test_robot_send_control():
    state_transport = os.environ.get(
        "TELEOP_STATE_TRANSPORT", ROBOT_STATE_TRANSPORT
    ).strip()
    state_host = os.environ.get("TELEOP_STATE_HOST", ROBOT_ADDR).strip()
    state_right_port = int(os.environ.get("TELEOP_STATE_RIGHT_PORT", "5555"))
    state_left_port = int(os.environ.get("TELEOP_STATE_LEFT_PORT", "5565"))
    # convert to enum
    robot = Robot(
        state_transport=state_transport,
        control_endpoint=ROBOT_CONTROL_SERVER_ADDR,
        secondary_control_endpoint=ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
        robot_ip=state_host,
        right_port=state_right_port,
        left_port=state_left_port,
        control_mode=zmq.DEALER,
    )
    run_cnt = 100
    robot.send_start()
    robot.send_back_zero()
    for i in range(run_cnt):
        state = robot.get_state()
        print(state)
        time.sleep(0.1)
    #     robot.send_body_control(np.array([1, 2, 3, 4, 5, 6, 7, 8]) + i)
    #     time.sleep(0.01)


if __name__ == "__main__":
    test_robot_send_control()
