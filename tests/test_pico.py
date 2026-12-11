import xrobotoolkit_sdk as xrt
import time
import scipy
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from utils.read_motion import read_motion, read_body, read_waist, angle_vs_xoz_with_offset

xrt.init()

while True:
    # Check if body tracking data is available
    if xrt.is_body_data_available():
        # Get body joint poses (24 joints, 7 values each: x,y,z,qx,qy,qz,qw)
        poses = xrt.get_body_joints_pose()
        poses_np = np.array(poses)
        pine2 = poses[6]
        spine3 = poses[9]
        left_foot = poses[10]
        right_foot = poses[11]
        head = poses[15]
        right_hand = poses[23]
        left_hand = poses[22]
        
         # 获取运动追踪器位置

        # pos = xrt.get_motion_tracker_pose()
        # print(pos)

        a = xrt.get_right_trigger()
        b = xrt.get_X_button()
        lx = xrt.get_left_grip()
        body_poses = xrt.get_body_joints_pose()
        body_velocities = xrt.get_body_joints_velocity()
        body_accelerations = xrt.get_body_joints_acceleration()
        imu_timestamps = xrt.get_body_joints_timestamp()
        body_timestamp = xrt.get_body_timestamp_ns()
        print("right_hand:", right_hand)
        # print(lx)
        # print(a, b)
        # print(body_accelerations)
        # print(body_velocities)

        # 转换为rpy
        # head_rpy = R.from_quat([head[3], head[4], head[5], head[6]]).as_euler('xyz', degrees=True)
        # spine3_rpy = R.from_quat([spine3[3], spine3[4], spine3[5], spine3[6]]).as_euler('xyz', degrees=True)
        # print(f"head_rpy: {head_rpy}")
        # right_hand_rpy = R.from_quat([right_hand[3], right_hand[4], right_hand[5], right_hand[6]]).as_euler('xyz', degrees=True)
        # print(right_hand[3:])
        # left_hand_rpy = R.from_quat([left_hand[3], left_hand[4], left_hand[5], left_hand[6]]).as_euler('xyz', degrees=True)
        # print(left_hand[3:])
        # print(right_hand_rpy)
        # print(f"head_rpy: {spine3_rpy}")

        # print(f"head_rpy: {left_foot[:3]}")
        # print(f"head_rpy: {right_foot[:3]}")
        # print(f"head_rpy: {pine2[:3]}")

        # 腰部角度
        rpy_pine2 = R.from_quat([pine2[3], pine2[4], pine2[5], pine2[6]]).as_euler('xyz', degrees=True)
        # waist_ang = angle_vs_xoz_with_offset(pine2[:3], spine3[:3], offset_rotation=np.array([0.0, rpy_pine2[1], 0.0]))
        # print(f"waist angle: {rpy_pine2}")
        # print(f"Spine2 position: {pine2[:7]}, Spine3 position: {spine3[:7]}")
        # print(f"spine2_rpy: {rpy_pine2}")
        time.sleep(0.2)
        # print(f"Body joints pose data: {body_poses}")
        
        # Get body joint velocities (24 joints, 6 values each: vx,vy,vz,wx,wy,wz)
        # body_velocities = xrt.get_body_joints_velocity()
        # print(f"Body joints velocity data: {body_velocities}")
        
        # # Get body joint accelerations (24 joints, 6 values each: ax,ay,az,wax,way,waz)
        # body_accelerations = xrt.get_body_joints_acceleration()
        # print(f"Body joints acceleration data: {body_accelerations}")
        
        # # Get IMU timestamps for each joint
        # imu_timestamps = xrt.get_body_joints_timestamp()
        # print(f"IMU timestamps: {imu_timestamps}")
        
        # # Get body data timestamp
        # body_timestamp = xrt.get_body_timestamp_ns()
        # print(f"Body data timestamp: {body_timestamp}")
        
        # # Example: Get specific joint data (Head joint is index 15)
        # head_pose = body_poses[15]  # Head joint
        # x, y, z, qx, qy, qz, qw = head_pose
        # print(f"Head pose: Position({x:.3f}, {y:.3f}, {z:.3f}) Rotation({qx:.3f}, {qy:.3f}, {qz:.3f}, {qw:.3f})")
    else:
        print("Body tracking data not available. Make sure:")
        print("1. PICO headset is connected")
        print("2. Body tracking is enabled in the control panel")
        print("3. At least two Pico Swift devices are connected and calibrated")

xrt.close()