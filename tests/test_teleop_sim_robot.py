import os
import sys
import time
import csv
import glfw
import numpy as np
from tqdm import tqdm
from datetime import datetime
from scipy.spatial.transform import Rotation as R

# 第三方库
import mujoco
import xrobotoolkit_sdk as xrt
import cv2

# 自定义模块导入
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.matrix_compute import compute_relative_pose
from utils.read_motion import read_action_csv
from utils.data_saver import DataSaver
from utils.eaik_sdk import EAKinematics
from utils.action_delta import compute_action
from utils.bind import quat_mul, quat_inv, compute_relative_bind_pose, apply_relative_bind_pose
from utils.rigidbind import RigidBind
from robot.base import SimEnv

# ===================== 常量定义 =====================
class Constants:
    """常量配置类，集中管理所有常量"""
    HAND_OFFSET = 0.0  # 手部偏移量
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    CSV_PATH = "assets/body_tracking_data_dedup.csv"
    ROOT_DATA_DIR = "./data"
    CAMERA_NAMES = ("ground_cam", "eye_cam1", "eye_cam2", "l_cam", "r_cam")
    CONTROL_ACTION_FIELDS = [str(i) for i in range(12)]
    WINDOW_SIZE = (1280, 720)
    FILTER_ALPHA = 0.2  # IK滤波系数
    FILTER_BETA = 0.8   # IK滤波系数
    WAIST_HEIGHT_BASE = 0.6
    GRIPPER_BASE_VALUE = -0.04
    BASE_SPEED = 0.1

# ===================== 工具函数 =====================
def hand_relative_to_waist(p_waist: np.ndarray, q_waist: np.ndarray, 
                          p_hand: np.ndarray, q_hand: np.ndarray) -> tuple:
    """
    计算手部在腹部局部坐标系下的位姿
    
    Args:
        p_waist: 腹部位置 (3,)
        q_waist: 腹部四元数 (4,)
        p_hand: 手部位置 (3,)
        q_hand: 手部四元数 (4,)
    
    Returns:
        tuple: (手部相对位置, 手部相对四元数, 变换矩阵)
    """
    # 构建变换矩阵
    p_b = np.eye(4)
    p_b[:3, :3] = R.from_quat(q_waist).as_matrix()
    p_b[:3, 3] = p_waist

    p_a = np.eye(4)
    p_a[:3, :3] = R.from_quat(q_hand).as_matrix()
    p_a[:3, 3] = p_hand

    # 计算相对变换
    t_b_a = np.linalg.inv(p_b) @ p_a
    q_hand_rel = R.from_matrix(t_b_a[:3, :3]).as_quat()
    p_hand_rel = t_b_a[:3, 3]

    return p_hand_rel, q_hand_rel, t_b_a

def rotate_point(x: float, y: float, angle_deg: float) -> tuple:
    """2D旋转函数（对齐映射关系，仅旋转x/z分量）"""
    angle_rad = np.radians(angle_deg)
    x_new = x * np.cos(angle_rad) - y * np.sin(angle_rad)
    y_new = x * np.sin(angle_rad) + y * np.cos(angle_rad)
    return x_new, y_new

def get_xz_rotation_matrix(angle_deg: float) -> np.ndarray:
    """生成绕Y轴旋转的3D旋转矩阵（对应x/z平面旋转）"""
    angle_rad = np.radians(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    return np.array([
        [cos_a,    0,  sin_a],
        [0,        1,     0],
        [-sin_a,   0,  cos_a]
    ])

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    四元数乘法：q1 × q2
    Args:
        q1: 四元数1 [x, y, z, w]
        q2: 四元数2 [x, y, z, w]
    
    Returns:
        np.ndarray: 乘积四元数 [x, y, z, w]
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    result = np.array([x, y, z, w], dtype=np.float32)
    return result / np.linalg.norm(result)  # 归一化

def transform_hand_poses(hand_diff_rot: np.ndarray, original_quat: np.ndarray, 
                        quat_format: str = "xyzw", is_left: bool = False) -> np.ndarray:
    """
    统一处理左右手的坐标变换
    
    Args:
        hand_diff_rot: 源XYZ位移 [x, y, z]
        original_quat: 源四元数
        quat_format: 四元数格式 "xyzw" 或 "wxyz"
        is_left: 是否为左手
    
    Returns:
        np.ndarray: 变换后的完整位姿 [X, Y, Z, x, y, z, w]
    """
    # 位移变换
    x1, y1, z1 = hand_diff_rot
    target_xyz = np.array([y1, z1, x1], dtype=float)
    
    # 四元数格式转换
    if quat_format == "xyzw":
        quat_xyzw = original_quat.copy()
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format仅支持'xyzw'或'wxyz'")
    
    # 构建置换矩阵
    if is_left:
        P = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    else:
        P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    
    # 旋转矩阵变换
    rot_source = R.from_quat(quat_xyzw)
    R_target = P @ rot_source.as_matrix() @ P.T
    
    # 转回四元数并归一化
    rot_target = R.from_matrix(R_target)
    target_quat = rot_target.as_quat()
    target_quat = target_quat / np.linalg.norm(target_quat)
    
    # 拼接结果
    return np.concatenate([target_xyz, target_quat])

def is_contact(geom2_list: list, target_geom2: list, 
              geom1_list: list, target_geom1: int) -> bool:
    """
    检查是否发生指定的接触
    
    Args:
        geom2_list: contact.geom2列表
        target_geom2: 目标geom2值列表
        geom1_list: contact.geom1列表
        target_geom1: 目标geom1值
    
    Returns:
        bool: 是否发生指定接触
    """
    targets_set = set(target_geom2)
    for i, geom2 in enumerate(geom2_list):
        if geom2 in targets_set and geom1_list[i] == target_geom1:
            return True
    return False

def calculate_pitch(forward_vector: np.ndarray) -> float:
    """
    计算修正后的俯仰角（解决前后方向判断问题）
    
    Args:
        forward_vector: 前向向量 [x, y, z]
    
    Returns:
        float: 归一化到[-π, π]的俯仰角（弧度）
    """
    x, y, z = forward_vector
    # 基础垂直仰角
    elevation = np.arctan2(-z, np.linalg.norm([x, y]))
    
    # 根据x分量判断前后方向
    if x >= 0:
        pitch = elevation
    else:
        pitch = np.pi - elevation
    
    # 归一到[-π, π]范围
    pitch = np.mod(pitch + np.pi, 2 * np.pi) - np.pi
    
    return pitch

# ===================== 核心控制类 =====================
class RobotController:
    """机器人控制器主类"""
    def __init__(self):
        # 初始化xrt
        xrt.init()
        
        # 加载仿真环境
        self.env = SimEnv(Constants.XML_PATH, 
                         camera_names=Constants.CAMERA_NAMES, 
                         viewer_flag=True)
        self.env.reset()
        self.model = self.env.model
        self.data = self.env.data
        
        # 初始化运动学求解器
        self.kinematics = EAKinematics(Constants.URDF_PATH)
        
        # 初始化数据保存器
        self._init_data_saver()
        
        # 初始化状态变量
        self.frame_idx = 0
        self.task_id = 0
        self.pre_state = None
        self.frames = []
        self.start_flag = False
        self.end_flag = False
        self.right_grab = False
        self.left_grab = False
        
        # IK滤波缓存
        self.left_hand_prev = None
        self.right_hand_prev = None
        
        # 绑定器初始化
        self.right_bind = RigidBind(self.env, 26, 0)
        self.left_bind = RigidBind(self.env, 18, 0)
        
        # 加载姿态数据
        self.all_poses = read_action_csv(Constants.CSV_PATH)
        
        # 初始化GLFW（如果需要可视化）
        self._init_glfw()

    def _init_glfw(self):
        """初始化GLFW窗口"""
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(self.model, maxgeom=20000)
        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjv_defaultCamera(self.cam)

    def _init_data_saver(self):
        """初始化数据保存器"""
        # 创建数据根目录
        os.makedirs(Constants.ROOT_DATA_DIR, exist_ok=True)
        
        # 生成带时间戳的保存路径
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dataset_save_path = os.path.join(
            Constants.ROOT_DATA_DIR, 
            f"data_{timestamp}"
        )
        self.data_saver = DataSaver(dataset_path=self.dataset_save_path)

    def solve_ik(self, target_xyz: np.ndarray, target_quat: np.ndarray, 
                current_joints: np.ndarray, is_left: bool = False) -> np.ndarray:
        """
        求解逆运动学并应用滤波
        
        Args:
            target_xyz: 目标位置 [x, y, z]
            target_quat: 目标四元数 [x, y, z, w]
            current_joints: 当前关节角度
            is_left: 是否为左手
        
        Returns:
            np.ndarray: 滤波后的IK解
        """
        # 转换为变换矩阵
        target_matrix = self.kinematics.quaternion_to_matrix(target_xyz, target_quat)
        
        # IK求解
        ik_solutions = self.kinematics.inverse_kinematics(
            target_matrix, 
            filter_limits=False, 
            filter_ls=False
        )
        
        # 处理求解结果
        if not ik_solutions:
            # 求解失败，使用当前关节角度
            return current_joints
        
        # 选择最接近当前状态的解
        ik_array = np.array(ik_solutions)
        diffs = np.linalg.norm(ik_array - current_joints, axis=1)
        closest_idx = np.argmin(diffs)
        ik_solution = ik_array[closest_idx]
        
        # 应用指数移动平均滤波
        cache = self.left_hand_prev if is_left else self.right_hand_prev
        if cache is None:
            filtered_solution = ik_solution
        else:
            filtered_solution = (Constants.FILTER_ALPHA * ik_solution + 
                               Constants.FILTER_BETA * cache)
        
        # 更新缓存
        if is_left:
            self.left_hand_prev = filtered_solution
        else:
            self.right_hand_prev = filtered_solution
            
        return filtered_solution

    def process_hand_poses(self, spine3: np.ndarray, left_hand: np.ndarray, 
                          right_hand: np.ndarray) -> tuple:
        """
        处理左右手位姿变换
        
        Args:
            spine3: 脊柱3位置和姿态
            left_hand: 左手原始位姿
            right_hand: 右手原始位姿
        
        Returns:
            tuple: (left_hand_poses, right_hand_poses)
        """
        # 右手位姿处理
        right_diff_rot, right_diff_quat, _ = hand_relative_to_waist(
            spine3[:3], spine3[3:], right_hand[:3], right_hand[3:]
        )
        right_transformed = transform_hand_poses(
            right_diff_rot, right_diff_quat, is_left=False
        )
        right_diff_quat = quat_multiply(right_transformed[3:], np.array([0, 0, -0.707, 0.707]))
        
        right_hand_poses = np.array([
            right_diff_rot[1],
            right_diff_rot[2],
            right_diff_rot[0],
            right_diff_quat[3], right_diff_quat[0], 
            right_diff_quat[1], right_diff_quat[2]
        ], dtype=float)
        
        # 左手位姿处理
        left_diff_rot, left_diff_quat, _ = hand_relative_to_waist(
            spine3[:3], spine3[3:], left_hand[:3], left_hand[3:]
        )
        left_transformed = transform_hand_poses(
            left_diff_rot, left_diff_quat, is_left=True
        )
        left_diff_quat = quat_multiply(left_transformed[3:], np.array([0, 0, 0.707, 0.707]))
        
        left_hand_poses = np.array([
            -left_diff_rot[1],
            left_diff_rot[2],
            -left_diff_rot[0],
            left_diff_quat[3], left_diff_quat[0],
            left_diff_quat[1], left_diff_quat[2]
        ], dtype=float)
        
        return left_hand_poses, right_hand_poses

    def build_control_action(self, poses: np.ndarray) -> np.ndarray:
        """
        构建完整的控制指令
        
        Args:
            poses: 人体关节姿态数据
        
        Returns:
            np.ndarray: 26维控制动作
        """
        # 提取关键部位数据
        spine2 = np.array(poses[6])
        spine3 = np.array(poses[9])
        left_foot = np.array(poses[10])
        right_foot = np.array(poses[11])
        head = np.array(poses[15])
        left_hand = np.array(poses[22])
        right_hand = np.array(poses[23])
        
        # 处理手部位姿
        left_hand_poses, right_hand_poses = self.process_hand_poses(
            spine3, left_hand, right_hand
        )
        
        # 求解IK
        current_state = self.data.qpos.copy()
        right_ik = self.solve_ik(
            right_hand_poses[:3], right_hand_poses[3:],
            current_state[18:24], is_left=False
        )
        left_ik = self.solve_ik(
            left_hand_poses[:3], left_hand_poses[3:],
            current_state[10:16], is_left=True
        )
        
        # 获取控制器输入
        right_trigger = xrt.get_right_trigger()
        left_trigger = xrt.get_left_trigger()
        
        # 初始化动作指令
        action = np.zeros(26)
        action[4] = Constants.BASE_SPEED  # 基础速度
        
        # 设置关节角度
        action[10:16] = left_ik    # 左手关节
        action[18:24] = right_ik   # 右手关节
        
        # 腰部控制
        floor = np.min([left_foot[1], right_foot[1]])
        waist_height = spine2[1] - floor
        action[6] = waist_height - Constants.WAIST_HEIGHT_BASE
        
        R_mat = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_matrix()
        right = R_mat[:, 1]
        roll = np.arctan2(right[2], np.linalg.norm(right[[0, 1]]))
        action[7] = -roll  # 腰部滚转
        
        # 夹爪控制
        action[24] = action[25] = Constants.GRIPPER_BASE_VALUE * (1 - right_trigger)
        action[16] = action[17] = Constants.GRIPPER_BASE_VALUE * (1 - left_trigger)
        
        # 头部控制
        rpy_spine3 = R.from_quat([spine3[3], spine3[4], spine3[5], spine3[6]]).as_euler('xyz', degrees=True)
        rpy_head = R.from_quat([head[3], head[4], head[5], head[6]]).as_euler('xyz', degrees=True)
        
        rpy_spine2 = R.from_quat([spine2[3], spine2[4], spine2[5], spine2[6]]).as_euler('xyz', degrees=True)
        waist_ang = rpy_spine2[0]
        head_rx = waist_ang - rpy_head[0]
        
        action[8] = (rpy_head[1] - rpy_spine3[1]) / 180 * np.pi
        action[9] = head_rx / 180 * np.pi
        
        # 俯仰角控制
        forward = R_mat[:, 0]
        action[3] = calculate_pitch(forward)
        
        # 位置偏移
        action[0] = spine2[2]
        action[1] = spine2[0]
        
        return action, left_hand_poses, right_hand_poses, right_trigger, left_trigger

    def handle_gripper_binding(self, right_trigger: float, left_trigger: float):
        """处理夹爪绑定逻辑"""
        # 右手绑定
        if not self.right_grab and right_trigger > 0.5 and not self.left_grab:
            if is_contact(self.data.contact.geom2, [32, 33], 
                         self.data.contact.geom1, 2):
                self.right_grab = True
                self.right_bind.bind()
        
        if right_trigger < 0.5 and self.right_grab:
            self.right_grab = False
            self.right_bind.release()
        
        self.right_bind.step()
        
        # 左手绑定
        if not self.left_grab and left_trigger > 0.5 and not self.right_grab:
            if is_contact(self.data.contact.geom2, [23, 24], 
                         self.data.contact.geom1, 2):
                self.left_grab = True
                self.left_bind.bind()
        
        if left_trigger < 0.5 and self.left_grab:
            self.left_grab = False
            self.left_bind.release()
        
        self.left_bind.step()
        
        # 接触地面处理
        if is_contact(self.data.contact.geom2, [2], self.data.contact.geom1, 0):
            self.data.qvel[:7] = 0

    def save_frame_data(self, obs: dict, control_action: np.ndarray):
        """保存单帧数据"""
        # 计算动作增量
        if self.pre_state is None:
            self.pre_state = control_action.copy()
            action = np.zeros_like(control_action)
        else:
            action = compute_action(control_action, self.pre_state)
            self.pre_state = control_action.copy()
        
        # 构建帧数据
        frame_data = {
            "observation.images.head_right": obs["rgb"][2],
            "observation.images.head_left": obs["rgb"][1],
            "observation.images.hand_right": obs["rgb"][3],
            "observation.images.hand_left": obs["rgb"][4],
            "observation.state": control_action,
            "action": action,
            "control": control_action,
            "task": f"task_{self.task_id}"
        }
        
        self.frames.append(frame_data)

    def run(self):
        """主运行循环"""
        try:
            while True:
                # 等待开始指令
                if not self.start_flag:
                    print(f"Task ID: {self.task_id} - Waiting for start (Press A)...")
                    
                    while not xrt.get_A_button() and not self.start_flag:
                        if xrt.get_X_button():
                            print("User pressed X - Stopping recording")
                            self.data_saver.finalize()
                            self.end_flag = True
                            break
                        time.sleep(0.05)
                    
                    if self.end_flag:
                        break
                    self.start_flag = True
                
                # 获取人体姿态数据
                poses = xrt.get_body_joints_pose()
                # poses = self.all_poses[self.frame_idx]  # 离线数据备用
                
                # 构建控制动作
                action, left_hand_poses, right_hand_poses, right_trigger, left_trigger = \
                    self.build_control_action(poses)
                
                # 处理夹爪绑定
                self.handle_gripper_binding(right_trigger, left_trigger)
                
                # 步进仿真
                obs, reward, done, _ = self.env.step(action)
                self.frame_idx += 1
                
                # 构建控制状态
                control_action = np.concatenate([
                    action[0:4],        # base_xyz_pitch (4)
                    action[6:8],        # waist_height_roll (2)
                    action[8:10],       # head_action (2)
                    right_hand_poses,   # (7)
                    np.array([right_trigger]),
                    left_hand_poses,    # (7)
                    np.array([left_trigger]),
                ], axis=0)
                
                # 保存帧数据
                self.save_frame_data(obs, control_action)
                
                # 检查保存指令 (Y按钮)
                if xrt.get_Y_button():
                    print("User pressed Y - Saving episode")
                    self.data.qpos[:7] = np.array([1, 2, 0, 1, 0, 0, 0])
                    self.data.qvel = 0
                    
                    # 保存所有帧
                    for frame in tqdm(self.frames, desc="Saving frames"):
                        self.data_saver.add_frame(frame)
                    
                    self.data_saver.save_episode()
                    self.start_flag = False
                    self.frames = []
                    self.task_id += 1
                
                # 检查退出指令 (X按钮)
                if xrt.get_X_button():
                    print("User pressed X - Exiting")
                    # 保存剩余帧
                    for frame in tqdm(self.frames, desc="Saving remaining frames"):
                        self.data_saver.add_frame(frame)
                    
                    self.data_saver.save_episode()
                    self.data_saver.finalize()
                    break
                
                # 循环计数
                self.frame_idx = self.frame_idx % len(self.all_poses)
                
        finally:
            # 资源清理
            glfw.terminate()
            print("Controller stopped - Resources released")

# ===================== 主程序入口 =====================
if __name__ == "__main__":
    # 创建并运行控制器
    controller = RobotController()
    controller.run()