import zmq
import time
import numpy as np
import xrobotoolkit_sdk as xrt
import time
import scipy
import numpy as np
# from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Rotation as R, Slerp
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *

SAFE_POINT_JOINTS = [8.643159594215076e-06, 1.556061432789572, -0.3928234805441009, 8.49269929944166e-06, -1.1630006119735972, -4.289270110650944e-06, 0]

xml_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"  # 替换为实际路径
urdf_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"  # 替换为实际路径
kinematics = MinkIKKinematics(
    urdf_path=urdf_path,
    xml_path=xml_path,
    base_link="base_link",
    ee_link="link6",
    ee_site="attachment_site",
)
SAFE_POINT_MATRIX = kinematics.forward_kinematics(SAFE_POINT_JOINTS)

def quat_to_rpy(quat, degrees=False):
    """
    quat: (4,) [qx, qy, qz, qw]
    return: (3,) [roll, pitch, yaw]
    """
    r = R.from_quat(quat)
    rpy = r.as_euler('xyz', degrees=degrees)
    return rpy

def quat_to_axis_angle(quat, degrees=True):
    r = R.from_quat(quat)
    rotvec = r.as_rotvec()
    angle = np.linalg.norm(rotvec)
    axis = rotvec / (angle + 1e-8)

    if degrees:
        angle = np.degrees(angle)

    return axis, angle

def quat_to_rotvec(quat, degrees=True):
    """
    quat: (4,) [qx, qy, qz, qw]
    return: (3,) rotation vector [rx, ry, rz]
            表示绕 x/y/z 轴的旋转量
    """
    r = R.from_quat(quat)
    rotvec = r.as_rotvec()  # 单位：rad

    if degrees:
        rotvec = np.degrees(rotvec)

    return rotvec



def relative_xyzquat(current, base):
    """
    current, base: (7,) -> [x,y,z,qx,qy,qz,qw]
    return: (7,) relative xyzquat
    """
    # position
    dp = current[:3] - base[:3]

    # rotation
    r_cur = R.from_quat(current[3:])
    r_base = R.from_quat(base[3:])
    r_rel = r_base.inv() * r_cur

    return np.concatenate([dp, r_rel.as_quat()])

def msg_to_piper_pose(
    msg,
    *,
    pos_offset=(0, 0.0, 0),   # mm，机械臂基坐标偏移
    pos_scale=1.0,                # m → mm
    quat_order="xyzw",               # "xyzw" or "wxyz"
    sensor_to_base_rot=None,         # 3x3 旋转矩阵
    degrees=True,
):
    """
    将 msg 中的 pos + quat 转换为 Piper 所需的 [x, y, z, roll, pitch, yaw]

    msg: [px, py, pz, q?, q?, q?, q?]
    """

    # ---------- 1. position ----------
    px, py, pz = msg[0:3]

    pos_sensor = np.array([px, py, pz]) * pos_scale

    # ---------- 2. quaternion ----------
    if quat_order == "xyzw":
        qx, qy, qz, qw = msg[3:7]
    elif quat_order == "wxyz":
        qw, qx, qy, qz = msg[3:7]
    else:
        raise ValueError("quat_order must be 'xyzw' or 'wxyz'")

    rot_sensor = R.from_quat([qx, qy, qz, qw])

    # ---------- 3. 坐标系转换 ----------
    if sensor_to_base_rot is not None:
        sensor_to_base_rot = np.asarray(sensor_to_base_rot)

        # 位置
        pos_base = sensor_to_base_rot @ pos_sensor

        # 姿态
        rot_base = R.from_matrix(sensor_to_base_rot) * rot_sensor
    else:
        pos_base = pos_sensor
        rot_base = rot_sensor

    # ---------- 4. 加基座偏移 ----------
    pos_base += np.array(pos_offset)

    # ---------- 5. quat → rpy ----------
    roll, pitch, yaw = rot_base.as_euler("xyz", degrees=degrees)

    return [
        float(pos_base[0]),
        float(pos_base[1]),
        float(pos_base[2]),
        float(roll),
        float(pitch),
        float(yaw),
    ]

class RelativeLowPassFilter:
    def __init__(self, alpha=0.2):
        """
        alpha 越小越平滑，越大越灵敏
        推荐 0.1 ~ 0.3
        """
        self.alpha = alpha
        self.pos = None        # (3,)
        self.rot = None        # scipy Rotation

    def reset(self):
        self.pos = None
        self.rot = None

    def update(self, xyzquat):
        """
        xyzquat: (7,) [x,y,z,qx,qy,qz,qw]
        """
        p = xyzquat[:3]
        r = R.from_quat(xyzquat[3:])

        if self.pos is None:
            self.pos = p.copy()
            self.rot = r
            return xyzquat

        # position EMA
        self.pos = self.alpha * p + (1 - self.alpha) * self.pos

        # rotation slerp
        # rotation slerp
        key_times = [0, 1]
        key_rots = R.from_quat([
            self.rot.as_quat(),
            r.as_quat()
        ])
        slerp = Slerp(key_times, key_rots)
        self.rot = slerp([self.alpha])[0]


        return np.concatenate([self.pos, self.rot.as_quat()])

class GripRelativeTracker:
    def __init__(self, alpha=0.2):
        self.base_pose = None
        self.gripping = False
        self.filter = RelativeLowPassFilter(alpha)

    def update(self, pose_xyzquat, grip):
        """
        pose_xyzquat: (7,)
        grip: 标量（1 表示抓住）
        """
        # ===== 松开状态 =====
        if grip < 1:
            self.base_pose = pose_xyzquat.copy()
            self.gripping = False
            self.filter.reset()
            res = np.zeros(7, dtype=np.float32)
            res[6] = 1.0
            return res

        # ===== 刚刚抓住 =====
        if not self.gripping:
            self.base_pose = pose_xyzquat.copy()
            self.gripping = True
            self.filter.reset()   # ⭐ 极其重要
            rel = relative_xyzquat(pose_xyzquat, self.base_pose)
            return self.filter.update(rel)

        # ===== 抓住中 =====
        rel = relative_xyzquat(pose_xyzquat, self.base_pose)
        return self.filter.update(rel)


context = zmq.Context()
socket = context.socket(zmq.PUB)

# 绑定本机端口（所有局域网设备都能连）
socket.bind("tcp://*:6789")

time.sleep(1)  # ⚠️ 很重要，等订阅者连上
xrt.init()
right_tracker = GripRelativeTracker()
left_tracker  = GripRelativeTracker()

while True:
    if xrt.is_body_data_available():
        poses = xrt.get_body_joints_pose()

        right_hand = np.array(poses[23])  # (7,)
        left_hand  = np.array(poses[22])  # (7,)

        right_grip = xrt.get_right_grip()
        left_grip  = xrt.get_left_grip()

        right_rel = right_tracker.update(right_hand, right_grip)
        left_rel  = left_tracker.update(left_hand, left_grip)

        # ===== position =====
        right_pos = right_rel[:3]
        left_pos  = left_rel[:3]

        # ===== rotation (rotvec) =====
        right_rotvec = quat_to_rotvec(right_rel[3:], degrees=True)
        left_rotvec  = quat_to_rotvec(left_rel[3:], degrees=True)
        
        sensor_to_base_rot = np.array([
            [1,  0,  1],   
            [0, 0,  -1],   
            [0,  1,  0],   
        ])
        r_pose = msg_to_piper_pose(right_rel, sensor_to_base_rot=sensor_to_base_rot)
        # print("Piper right hand pose:", r_pose)
        l_pose = msg_to_piper_pose(left_rel, sensor_to_base_rot=sensor_to_base_rot)
        print("Piper left hand pose:", l_pose)

        msg = np.concatenate([
            right_rel,          # 3
            left_rel,       # 3  ← rx, ry, rz
            [right_grip],
            [left_grip]
        ])

        socket.send_pyobj(msg)
        print("left rotvec:", msg)

        time.sleep(0.1)
    else:
        msg = np.zeros(14, dtype=np.float32)
        socket.send_pyobj(msg)
        print("No body data available.")
        time.sleep(0.1)