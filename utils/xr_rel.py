"""XR（Pico VR）体感数据 → 机器人控制指令的核心变换。

流程：读全身关节位姿 → 手部相对腰部解算（消除人体站位差异）→ 轴置换到机器人坐标系
→ 腰高/俯仰/侧倾与头部角度提取 → 拼 24 维控制向量 → IK→FK 回投影保证目标可达。
无 XR SDK 时自动退化为零数据 stub，供无硬件后台评测。
"""
import zmq
import time
import numpy as np
try:
    import xrobotoolkit_sdk as xrt  # type: ignore
except ModuleNotFoundError:
    # 没有 XR SDK 时，退化为全零/空数据，用于让评测脚本能在后台跑（无遥操作介入）。
    class _XrtStub:
        @staticmethod
        def get_body_joints_pose():
            return np.zeros((0,), dtype=np.float64)

        @staticmethod
        def get_body_joints_velocity():
            return np.zeros((0,), dtype=np.float64)

        @staticmethod
        def get_body_joints_acceleration():
            return np.zeros((0,), dtype=np.float64)

        @staticmethod
        def get_body_joints_timestamp():
            return 0

        @staticmethod
        def get_body_timestamp_ns():
            return 0

        @staticmethod
        def get_right_trigger():
            return 0.0

        @staticmethod
        def get_left_trigger():
            return 0.0

        @staticmethod
        def get_right_grip():
            return 0.0

        @staticmethod
        def get_left_grip():
            return 0.0

    xrt = _XrtStub()  # type: ignore
import time
import scipy
import numpy as np
# from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Rotation as R, Slerp
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 28 维 6D 位姿中两个夹爪的维度索引（不参与最近点距离计算）
GRIPPER_DIMS_28 = ()

# 手部相对腰部的平移量缩放（仅 xyz 位移，不影响四元数）
HAND_RELATIVE_POS_SCALE = 1.25


def find_nearest_point_in_chunk(point: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """
    在 chunk 中找出离给定点位最近的那一行（点）。按 28 维 6D 位姿处理，距离计算时排除两个夹爪维度。

    Args:
        point: 参考点位，形状 (28,) 或 (D,)
        chunk: 轨迹片段，形状 (N, 28) 或 (N, D)，每行是一个状态/控制向量

    Returns:
        与 point 距离最小的那一行，形状 (D,)；若 chunk 为空则返回空数组。
    """
    point = np.asarray(point).ravel()
    chunk = np.asarray(chunk)
    if chunk.size == 0:
        return np.array([], dtype=point.dtype)
    if chunk.ndim == 1:
        return chunk.copy()
    D = point.shape[0]
    # 排除夹爪维度：28 维下为 17、27；其他维度时只排除在范围内的
    mask = np.ones(D, dtype=bool)
    for i in GRIPPER_DIMS_28:
        if i < D:
            mask[i] = False
    # (N,) 每行到 point 的 L2 距离（仅用非夹爪维度）
    diff = chunk[:, mask] - point[mask]
    dists = np.linalg.norm(diff, axis=1)
    idx = np.argmin(dists)
    return chunk[idx].copy()


def find_nearest_index_in_chunk(point: np.ndarray, chunk: np.ndarray) -> int:
    """
    返回 chunk 中与给定 point 最近的那一行的下标。
    逻辑与 find_nearest_point_in_chunk 保持一致。
    """
    point = np.asarray(point).ravel()
    chunk = np.asarray(chunk)
    if chunk.size == 0 or chunk.ndim == 1:
        return 0

    D = point.shape[0]
    mask = np.ones(D, dtype=bool)
    for i in GRIPPER_DIMS_28:
        if i < D:
            mask[i] = False

    diff = chunk[:, mask] - point[mask]
    dists = np.linalg.norm(diff, axis=1)
    return int(np.argmin(dists))


def quat_to_rpy(quat, degrees=False):
    """
    quat: (4,) [qx, qy, qz, qw]
    return: (3,) [roll, pitch, yaw]
    """
    r = R.from_quat(quat)
    rpy = r.as_euler('xyz', degrees=degrees)
    return rpy

def quat_to_axis_angle(quat, degrees=True):
    """四元数 → (转轴单位向量, 转角)"""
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
    """位姿低通滤波：位置用 EMA，旋转用球面插值（slerp），抑制 VR 抖动"""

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
    """离合式（clutch）相对跟踪：扣住 grip 时以按下瞬间位姿为零点输出相对位移，
    松开即归零并重置锚点——像鼠标抬起再放下，可分段移动机械臂而不受臂展限制。"""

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


def hand_relative_to_waist(p_waist, q_waist, p_hand, q_hand):
    """
    计算手部在腹部局部坐标系下的位姿
    :param p_waist: 腹部位置 (3,)
    :param q_waist: 腹部四元数 (4,)
    :param p_hand: 手部位置 (3,)
    :param q_hand: 手部四元数 (4,)
    :return: 手部在腹部坐标系下的 xyz + quat
    """
    p_b = np.eye(4)
    p_b[:3, :3] = R.from_quat(q_waist).as_matrix()
    p_b[:3, 3] = p_waist

    p_a = np.eye(4)
    p_a[:3, :3] = R.from_quat(q_hand).as_matrix()
    p_a[:3, 3] = p_hand

    t_b_a = np.linalg.inv(p_b) @ p_a
    q_hand_rel = R.from_matrix(t_b_a[:3, :3]).as_quat()
    p_hand_rel = t_b_a[:3, 3]

    return p_hand_rel, q_hand_rel, t_b_a


def transform_right_hand_poses(right_hand_diff_rot, original_quat, quat_format="xyzw"):
    """
    同步处理XYZ位移和四元数的坐标变换（X→Y、Y→Z、Z→X），输出完整的right_hand_poses
    :param right_hand_diff_rot: 源XYZ位移，格式 [x, y, z]
    :param original_quat: 源四元数，格式与quat_format一致（默认xyzw）
    :param quat_format: 四元数格式，"xyzw"（机器人常用）或"wxyz"（数学常用）
    :return: right_hand_poses，格式 [变换后X, 变换后Y, 变换后Z, 变换后x, 变换后y, 变换后z, 变换后w]
    """
    x1, y1, z1 = right_hand_diff_rot

    target_xyz = np.array(
        [
            y1,  # 目标X = 源Y
            z1,  # 目标Y = 源Z
            x1,  # 目标Z = 源X
        ],
        dtype=float,
    )

    if quat_format == "xyzw":
        x_q, y_q, z_q, w_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format仅支持'xyzw'或'wxyz'")

    rot_source = R.from_quat(quat_xyzw)
    R_source = rot_source.as_matrix()

    P = np.array(
        [
            [0, 1, 0],  # 目标X轴 = 源Y轴
            [0, 0, 1],  # 目标Y轴 = 源Z轴
            [1, 0, 0],  # 目标Z轴 = 源X轴
        ]
    )

    # 轴置换相似变换 R' = P·R·Pᵀ：把旋转从源坐标系整体搬到目标坐标系
    R_target = P @ R_source @ P.T

    rot_target = R.from_matrix(R_target)
    quat_target_wxyz = rot_target.as_quat()  # scipy返回xyzw格式

    if quat_format == "xyzw":
        target_quat = np.array(
            [
                quat_target_wxyz[0],  # x
                quat_target_wxyz[1],  # y
                quat_target_wxyz[2],  # z
                quat_target_wxyz[3],  # w
            ]
        )
    else:
        target_quat = quat_target_wxyz

    target_quat = target_quat / np.linalg.norm(target_quat)

    right_hand_poses = np.concatenate([target_xyz, target_quat])
    return right_hand_poses


def transform_left_hand_poses(right_hand_diff_rot, original_quat, quat_format="xyzw"):
    """
    同步处理XYZ位移和四元数的坐标变换（X→Y、Y→Z、Z→X），输出完整的right_hand_poses
    :param right_hand_diff_rot: 源XYZ位移，格式 [x, y, z]
    :param original_quat: 源四元数，格式与quat_format一致（默认xyzw）
    :param quat_format: 四元数格式，"xyzw"（机器人常用）或"wxyz"（数学常用）
    :return: right_hand_poses，格式 [变换后X, 变换后Y, 变换后Z, 变换后x, 变换后y, 变换后z, 变换后w]
    """
    x1, y1, z1 = right_hand_diff_rot

    target_xyz = np.array(
        [
            y1,  # 目标X = 源Y
            z1,  # 目标Y = 源Z
            x1,  # 目标Z = 源X
        ],
        dtype=float,
    )

    if quat_format == "xyzw":
        x_q, y_q, z_q, w_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format仅支持'xyzw'或'wxyz'")

    rot_source = R.from_quat(quat_xyzw)
    R_source = rot_source.as_matrix()

    P = np.array(
        [
            [0, -1, 0],  # 目标X轴 = 源Y轴
            [0, 0, 1],  # 目标Y轴 = 源Z轴
            [-1, 0, 0],  # 目标Z轴 = 源X轴
        ]
    )

    R_target = P @ R_source @ P.T

    rot_target = R.from_matrix(R_target)
    quat_target_wxyz = rot_target.as_quat()  # scipy返回xyzw格式

    if quat_format == "xyzw":
        target_quat = np.array(
            [
                quat_target_wxyz[0],  # x
                quat_target_wxyz[1],  # y
                quat_target_wxyz[2],  # z
                quat_target_wxyz[3],  # w
            ]
        )
    else:
        target_quat = quat_target_wxyz

    target_quat = target_quat / np.linalg.norm(target_quat)

    right_hand_poses = np.concatenate([target_xyz, target_quat])
    return right_hand_poses


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    四元数乘法：q1 × q2
    :param q1: 四元数1，格式 [w, x, y, z]
    :param q2: 四元数2，格式 [w, x, y, z]
    :return: 乘积四元数，格式 [w, x, y, z]
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.array([x, y, z, w], dtype=np.float32)


def get_action(kinematics):
    """读一帧 VR 全身数据，生成 24 维控制向量。

    返回 (control_action, control_origin)：前者手部位姿经 IK→FK 回投影（保证可达），
    后者为原始 VR 映射值（录制时两者都存）。
    """
    poses = xrt.get_body_joints_pose()
    body_velocities = xrt.get_body_joints_velocity()
    body_accelerations = xrt.get_body_joints_acceleration()
    imu_timestamps = xrt.get_body_joints_timestamp()
    body_timestamp = xrt.get_body_timestamp_ns()

    # XRoboToolkit 全身关节索引：6/9=脊柱，10/11=双脚，15=头，22/23=左右手
    spine2 = np.array(poses[6])
    spine3 = np.array(poses[9])
    left_foot = np.array(poses[10])
    right_foot = np.array(poses[11])
    head = np.array(poses[15])
    left_hand = np.array(poses[22])  # [x,y,z,qx,qy,qz,qw]
    right_hand = np.array(poses[23])  # [x,y,z,qx,qy,qz,qw]
    ng_flag = False

    # 跟踪丢失时四元数为全零：兜底置单位四元数并标记本帧异常
    if np.all(right_hand[3:] == 0):
        right_hand[3:] = [0, 0, 0, 1]
        ng_flag = True

    if np.all(left_hand[3:] == 0):
        left_hand[3:] = [0, 0, 0, 1]
        ng_flag = True

    if np.all(spine3[3:] == 0):
        spine3[3:] = [0, 0, 0, 1]
        ng_flag = True

    if np.all(spine2[3:] == 0):
        spine2[3:] = [0, 0, 0, 1]
        ng_flag = True

    if np.all(head[3:] == 0):
        head[3:] = [0, 0, 0, 1]
        ng_flag = True

    # 右手：相对腰部位姿 → 位移放大 1.25 倍（人臂展小于动作幅度需求）→ 轴置换
    right_hand_diff_rot, right_hand_diff_quat, _ = hand_relative_to_waist(
        spine3[:3], spine3[3:], right_hand[:3], right_hand[3:]
    )
    right_hand_diff_rot = right_hand_diff_rot * HAND_RELATIVE_POS_SCALE
    right_hand_transformed_poses = transform_right_hand_poses(
        right_hand_diff_rot, right_hand_diff_quat, quat_format="xyzw"
    )
    # 再绕 z 轴 -90°（[0,0,-0.707,0.707]）对齐 VR 手柄与机器人夹爪朝向
    right_hand_diff_quat = quat_multiply(
        right_hand_transformed_poses[3:], np.array([0, 0, -0.707, 0.707])
    )

    right_hand_poses = np.array(
        [
            right_hand_diff_rot[1],  # y分量
            right_hand_diff_rot[2],  # z分量
            right_hand_diff_rot[0],  # x分量
            right_hand_diff_quat[3],
            right_hand_diff_quat[0],
            right_hand_diff_quat[1],
            right_hand_diff_quat[2],
        ],
        dtype=float,
    )

    # 左手：同右手流程，轴置换带镜像（P 矩阵符号不同），夹爪朝向 +90°
    left_hand_diff_rot, left_hand_diff_quat, _ = hand_relative_to_waist(
        spine3[:3], spine3[3:], left_hand[:3], left_hand[3:]
    )
    left_hand_diff_rot = left_hand_diff_rot * HAND_RELATIVE_POS_SCALE
    left_hand_transformed_poses = transform_left_hand_poses(
        left_hand_diff_rot, left_hand_diff_quat, quat_format="xyzw"
    )
    left_hand_diff_quat = quat_multiply(
        left_hand_transformed_poses[3:], np.array([0, 0, 0.707, 0.707])
    )

    left_hand_poses = np.array(
        [
            -left_hand_diff_rot[1],  # -y分量
            left_hand_diff_rot[2],  # z分量
            -left_hand_diff_rot[0],  # -x分量
            left_hand_diff_quat[3],
            left_hand_diff_quat[0],
            left_hand_diff_quat[1],
            left_hand_diff_quat[2],
        ],
        dtype=float,
    )

    right_trigger = xrt.get_right_trigger()
    left_trigger = xrt.get_left_trigger()

    # 腰高 = 脊柱2 高度 - 双脚最低点（地面），消除身高差异
    floor = np.min([left_foot[1], right_foot[1]])
    waist_height = spine2[1] - floor

    # 侧倾 roll：取脊柱2 旋转矩阵的"右"轴，看其 z 分量
    R_mat = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_matrix()
    right = R_mat[:, 1]
    roll = np.arctan2(right[2], np.linalg.norm(right[[0, 1]]))
    rpy_spine2 = R.from_quat(
        [spine2[3], spine2[4], spine2[5], spine2[6]]
    ).as_euler("xyz", degrees=True)
    waist_ang = rpy_spine2[0]
    waist_rad = np.radians(waist_ang)

    R_mat = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_matrix()
    forward = R_mat[:, 0]
    x, y, z = forward[0], forward[1], forward[2]

    # 俯仰 pitch：由脊柱2"前"轴的仰角推得，并归一化到 [-π, π]
    elevation = np.arctan2(-z, np.linalg.norm([x, y]))

    if x >= 0:
        pitch = elevation
    else:
        pitch = np.pi - elevation

    pitch = np.mod(pitch + np.pi, 2 * np.pi) - np.pi

    # 底盘/腰部指令：VR 的 z→机器人 x、x→机器人 y；腰高减去 0.6m 基准
    action = np.zeros(26)
    action[3] = pitch
    action[0] = spine2[2]
    action[1] = spine2[0]
    action[4] = 0.1
    action[6] = waist_height - 0.6
    action[7] = -roll

    action[24] = action[25] = -0.04 * (1 - right_trigger)
    action[16] = action[17] = -0.04 * (1 - left_trigger)

    # 头部 2 关节 = 头相对脊柱的角度差（度转弧度）
    rpy_spine3 = R.from_quat(
        [spine3[3], spine3[4], spine3[5], spine3[6]]
    ).as_euler("xyz", degrees=True)
    rpy_head = R.from_quat(
        [head[3], head[4], head[5], head[6]]
    ).as_euler("xyz", degrees=True)
    head_rx = waist_ang - rpy_head[0]
    action[8] = (rpy_head[1] - rpy_spine3[1]) / 180 * np.pi
    action[9] = head_rx / 180 * np.pi

    forward = R_mat[:, 0]
    x, y, z = forward[0], forward[1], forward[2]

    control_action = np.concatenate(
        [
            action[0:4],  # base_xyz_pitch (4)
            action[6:8],  # waist_height_roll (2)
            action[8:10],  # head_action (2)
            right_hand_poses,  # (7)
            np.array([right_trigger]),
            left_hand_poses,  # (7)
            np.array([left_trigger]),
        ],
        axis=0,
    )

    control_origin = control_action.copy()

    # IK→FK 回投影：先求逆解再正解回位姿，把不可达目标"夹"到工作空间边界，
    # 保证下发的手部位姿一定是机械臂能到达的
    rightcontrol = control_action[8:15]
    leftcontrol = control_action[16:23]
    rightcontrol_angles = kinematics.inverse_kinematics_from_xyz_wxyz(
        rightcontrol[:3],
        rightcontrol[3:],
        init_joints=np.array([0, 0, 0, 0, 0, 0]),
    )[0]
    leftcontrol_angles = kinematics.inverse_kinematics_from_xyz_wxyz(
        leftcontrol[:3],
        leftcontrol[3:],
        init_joints=np.array([0, 0, 0, 0, 0, 0]),
    )[0]
    rightcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(rightcontrol_angles)
    leftcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(leftcontrol_angles)
    control_action[8:15] = rightcontrol_ikfk.tolist()
    control_action[16:23] = leftcontrol_ikfk.tolist()

    return control_action, control_origin