import xrobotoolkit_sdk as xrt
import time
import scipy
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import sys
import time 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from utils.read_motion import read_motion, read_body, read_waist, angle_vs_xoz_with_offset

xrt.init()

while True:
    # Check if body tracking data is available
    if xrt.is_body_data_available():
        # Get body joint poses (24 joints, 7 values each: x,y,z,qx,qy,qz,qw)
        poses = xrt.get_body_joints_pose()
        body_velocities = xrt.get_body_joints_velocity()
        body_accelerations = xrt.get_body_joints_acceleration()
        imu_timestamps = xrt.get_body_joints_timestamp()
        body_timestamp = xrt.get_body_timestamp_ns()
        pine2 = poses[6]
        spine3 = poses[9]
        left_foot = poses[10]
        right_foot = poses[11]
        head = poses[15]
        right_hand = poses[23]
        left_hand = poses[22]

        spine3_v = body_velocities[9]
        right_hand_v = body_velocities[23]

        print(spine3_v, right_hand_v)
        
         # 获取运动追踪器位置

    else:
        print("Body tracking data not available. Make sure:")
        print("1. PICO headset is connected")
        print("2. Body tracking is enabled in the control panel")
        print("3. At least two Pico Swift devices are connected and calibrated")

xrt.close()