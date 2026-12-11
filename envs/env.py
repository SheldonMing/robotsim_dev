import mujoco
import glfw
import numpy as np
import csv
import sys
import os
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.matrix_compute import compute_relative_pose
from utils.read_motion import read_action_csv
from utils.data_saver import DataSaver
from utils.eaik_sdk import EAKinematics
from utils.action_delta import compute_action
from utils.rigidbind import RigidBind
from utils.is_success import *
from robot.base import SimEnv
import xrobotoolkit_sdk as xrt
from scipy.spatial.transform import Rotation as R
import cv2
import time
from datetime import datetime 
from utils.action_delta import compute_action, apply_action_to_state

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ===================== 常量定义 =====================
HAND_OFFSET = 0.0  # 你设置的偏移量为0，保留常量便于后续调整
ROOT_DATA_DIR = "./data"

class RobotController:
    """仿真机器人控制器：笛卡尔目标 → IK → 关节驱动，含抓取绑定、成功判定与数据录制。

    控制协议（24 维，target_control 前 24 位）：
      [0:4]   底盘 x/y/z/pitch
      [4:8]   腰部 height/roll + 头部 2 关节
      [8:15]  右手位姿 xyz + quat(wxyz)
      [15]    右手扳机（>0.5 视为抓取）
      [16:23] 左手位姿 xyz + quat(wxyz)
      [23]    左手扳机
    """

    def __init__(self, xml_path, urdf_path, viewer_flag=True, socket_flag=True, save_flag=False, init=True):
        """
        初始化机器人控制器
        :param xml_path: mujoco模型xml路径
        :param urdf_path: 机械臂URDF路径
        :param init: 是否初始化 VR SDK（纯仿真传 False 或用 stub）
        """
        # 初始化xrt（VR 遥操作 SDK；纯仿真环境下为 stub 空操作）
        if init:
            xrt.init()
            pass
        
        # 初始化帧索引和任务ID
        self.frame_idx = 0
        self.task_id = 0
        self.pre_state = None
        self.frames = []
        self.ng_flag = False
        self.save_flag = save_flag
        if save_flag:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 年-月-日_时-分-秒
            dataset_save_path = os.path.join(
                ROOT_DATA_DIR, 
                f"data_{timestamp}"  # 拼接时间戳，避免文件覆盖
            )
            self.data_saver = DataSaver(dataset_path=dataset_save_path)
        
        # 加载仿真环境
        self.env = SimEnv(xml_path, camera_names=("ground_cam", "eye_cam1",  "eye_cam2", "l_cam", "r_cam"), viewer_flag=viewer_flag, socket_flag=socket_flag)
        self.env.reset()
        self.model = self.env.model
        self.data = self.env.data

        self.target_control = np.zeros(26)
        # 初始手部位姿四元数必须为单位四元数（wxyz 格式，槽位 11:15 / 19:23），
        # 否则 apply_action_to_state 中 scipy R.from_quat 会因零范数报错
        self.target_control[11] = 1.0
        self.target_control[19] = 1.0
        
        # 加载数据集
        # self.dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')
        
        # 初始化GLFW（可视化）
        # self._init_glfw()
        
        # 初始化运动学求解器（eaik 解析 IK，按 URDF 求全部逆解）
        self.kinematics = EAKinematics(urdf_path)
        
        # 初始化滤波缓存（IK 解低通滤波用）与抓取状态标记
        self.left_hand_prev = None
        self.right_hand_prev = None
        self.right_grab = False
        self.left_grab = False
        self.start_flag = False
        self.end_flag = False
        
        # 初始化刚性绑定：26/18 为右/左夹爪 body id，0 为被操作物体
        self.right_bind = RigidBind(self.env, 26, 0)
        self.left_bind = RigidBind(self.env, 18, 0)

    def reset(self, action=None):
        self.env.reset(action)
        
    def _init_glfw(self):
        """初始化GLFW可视化"""
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        self.width, height = 1280, 720
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(self.model, maxgeom=20000)
        self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjv_defaultCamera(self.cam)
    
    @staticmethod
    def hand_relative_to_waist(p_waist, q_waist, p_hand, q_hand):
        """
        计算手部在腹部局部坐标系下的位姿
        :param p_waist: 腹部位置 (3,)
        :param q_waist: 腹部四元数 (4,)
        :param p_hand: 手部位置 (3,)
        :param q_hand: 手部四元数 (4,)
        :return: 手部在腹部坐标系下的 xyz + quat + 变换矩阵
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

    @staticmethod
    def rotate_point(x, y, angle_deg):
        """2D旋转函数（对齐你的映射关系，仅旋转x/z分量）"""
        angle_rad = np.radians(angle_deg)
        x_new = x * np.cos(angle_rad) - y * np.sin(angle_rad)
        y_new = x * np.sin(angle_rad) + y * np.cos(angle_rad)
        return x_new, y_new

    @staticmethod
    def get_xz_rotation_matrix(angle_deg):
        """
        生成绕Y轴旋转的3D旋转矩阵（对应x/z平面旋转）
        :param angle_deg: 旋转角度（度）
        :return: 3x3旋转矩阵
        """
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        # 绕Y轴旋转的3D旋转矩阵（右手定则）
        rot_mat = np.array([
            [cos_a,    0,  sin_a],
            [0,        1,     0],
            [-sin_a,   0,  cos_a]
        ])
        return rot_mat

    @staticmethod
    def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """
        四元数乘法：q1 × q2
        :param q1: 四元数1，格式 [w, x, y, z]
        :param q2: 四元数2，格式 [w, x, y, z]
        :return: 乘积四元数，格式 [w, x, y, z]
        """
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        
        # 四元数乘法公式
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        
        return np.array([x, y, z, w], dtype=np.float32)

    @staticmethod
    def transform_left_hand_poses(right_hand_diff_rot, original_quat, quat_format="xyzw"):
        """
        同步处理XYZ位移和四元数的坐标变换（X→Y、Y→Z、Z→X），输出完整的right_hand_poses
        :param right_hand_diff_rot: 源XYZ位移，格式 [x, y, z]
        :param original_quat: 源四元数，格式与quat_format一致（默认xyzw）
        :param quat_format: 四元数格式，"xyzw"（机器人常用）或"wxyz"（数学常用）
        :return: right_hand_poses，格式 [变换后X, 变换后Y, 变换后Z, 变换后x, 变换后y, 变换后z, 变换后w]
        """
        # ---------------------- 第一步：处理XYZ位移变换 ----------------------
        x1, y1, z1 = right_hand_diff_rot

        target_xyz = np.array([
            y1,  # 目标X = 源Y
            z1,  # 目标Y = 源Z
            x1   # 目标Z = 源X
        ], dtype=float)

        if quat_format == "xyzw":
            x_q, y_q, z_q, w_q = original_quat
            quat_xyzw = np.array([x_q, y_q, z_q, w_q])
        elif quat_format == "wxyz":
            w_q, x_q, y_q, z_q = original_quat
            quat_xyzw = np.array([x_q, y_q, z_q, w_q])
        else:
            raise ValueError("quat_format仅支持'xyzw'或'wxyz'")
        
        # 2. 源四元数 → 源旋转矩阵
        rot_source = R.from_quat(quat_xyzw)
        R_source = rot_source.as_matrix()
        
        # 3. 构建置换矩阵P（对应X→Y、Y→Z、Z→X的映射）
        P = np.array([
            [0, -1, 0],  # 目标X轴 = 源Y轴
            [0, 0, 1],  # 目标Y轴 = 源Z轴
            [-1, 0, 0]   # 目标Z轴 = 源X轴
        ])
        
        # 4. 正交变换得到目标旋转矩阵
        R_target = P @ R_source @ P.T
        
        # 5. 目标旋转矩阵 → 目标四元数，并转回输入格式
        rot_target = R.from_matrix(R_target)
        quat_target_wxyz = rot_target.as_quat()  # scipy返回xyzw格式
        
        if quat_format == "xyzw":
            target_quat = np.array([
                quat_target_wxyz[0],  # x
                quat_target_wxyz[1],  # y
                quat_target_wxyz[2],  # z
                quat_target_wxyz[3]   # w
            ])
        else:
            target_quat = quat_target_wxyz

        # 归一化消除浮点误差（四元数必须为单位长度）
        target_quat = target_quat / np.linalg.norm(target_quat)
        
        # ---------------------- 第三步：拼接最终结果 ----------------------
        right_hand_poses = np.concatenate([target_xyz, target_quat])
        return right_hand_poses

    @staticmethod
    def transform_right_hand_poses(right_hand_diff_rot, original_quat, quat_format="xyzw"):
        """
        同步处理XYZ位移和四元数的坐标变换（X→Y、Y→Z、Z→X），输出完整的right_hand_poses
        :param right_hand_diff_rot: 源XYZ位移，格式 [x, y, z]
        :param original_quat: 源四元数，格式与quat_format一致（默认xyzw）
        :param quat_format: 四元数格式，"xyzw"（机器人常用）或"wxyz"（数学常用）
        :return: right_hand_poses，格式 [变换后X, 变换后Y, 变换后Z, 变换后x, 变换后y, 变换后z, 变换后w]
        """
        # ---------------------- 第一步：处理XYZ位移变换 ----------------------
        x1, y1, z1 = right_hand_diff_rot

        target_xyz = np.array([
            y1,  # 目标X = 源Y
            z1,  # 目标Y = 源Z
            x1   # 目标Z = 源X
        ], dtype=float)

        if quat_format == "xyzw":
            x_q, y_q, z_q, w_q = original_quat
            quat_xyzw = np.array([x_q, y_q, z_q, w_q])
        elif quat_format == "wxyz":
            w_q, x_q, y_q, z_q = original_quat
            quat_xyzw = np.array([x_q, y_q, z_q, w_q])
        else:
            raise ValueError("quat_format仅支持'xyzw'或'wxyz'")
        
        # 2. 源四元数 → 源旋转矩阵
        rot_source = R.from_quat(quat_xyzw)
        R_source = rot_source.as_matrix()
        
        # 3. 构建置换矩阵P（对应X→Y、Y→Z、Z→X的映射）
        P = np.array([
            [0, 1, 0],  # 目标X轴 = 源Y轴
            [0, 0, 1],  # 目标Y轴 = 源Z轴
            [1, 0, 0]   # 目标Z轴 = 源X轴
        ])
        
        # 4. 正交变换得到目标旋转矩阵
        R_target = P @ R_source @ P.T
        
        # 5. 目标旋转矩阵 → 目标四元数，并转回输入格式
        rot_target = R.from_matrix(R_target)
        quat_target_wxyz = rot_target.as_quat()  # scipy返回xyzw格式
        
        if quat_format == "xyzw":
            target_quat = np.array([
                quat_target_wxyz[0],  # x
                quat_target_wxyz[1],  # y
                quat_target_wxyz[2],  # z
                quat_target_wxyz[3]   # w
            ])
        else:
            target_quat = quat_target_wxyz

        # 归一化消除浮点误差（四元数必须为单位长度）
        target_quat = target_quat / np.linalg.norm(target_quat)
        
        # ---------------------- 第三步：拼接最终结果 ----------------------
        right_hand_poses = np.concatenate([target_xyz, target_quat])
        return right_hand_poses

    @staticmethod
    def is_contcat(concats1, targets1, concats2, target2):
        """检查接触是否满足条件"""
        targets_set1 = set(targets1)
        for i, concat in enumerate(concats1):
            if concat in targets_set1:
                if concats2[i] == target2:
                    return True
        return False
    
    def solve_ik(self, target_xyz, target_quat, current_joints, is_right=True):
        """
        求解逆运动学
        :param target_xyz: 目标位置 [x,y,z]
        :param target_quat: 目标四元数 [x,y,z,w]
        :param current_joints: 当前关节角度
        :param is_right: 是否是右手
        :return: 滤波后的IK解
        """
        # 构建目标变换矩阵
        target_matrix = self.kinematics.quaternion_to_matrix(target_xyz, target_quat)
        
        # IK求解
        ik_solutions = self.kinematics.inverse_kinematics(target_matrix, filter_limits=False, filter_ls=False)
        
        if ik_solutions:
            ik_array = np.array(ik_solutions)
            # 找离当前关节最近的解
            diffs = np.linalg.norm(ik_array - current_joints, axis=1)
            closest_idx = np.argmin(diffs)
            ik_sol = ik_array[closest_idx]
            
            # 滤波
            prev = self.right_hand_prev if is_right else self.left_hand_prev
            if prev is None:
                prev = ik_sol
            ik_sol = 0.2 * ik_sol + 0.8 * prev
            
            # 更新缓存
            if is_right:
                self.right_hand_prev = ik_sol
            else:
                self.left_hand_prev = ik_sol
            
            return ik_sol
        else:
            # 求解失败，使用当前关节
            self.ng_flag = True
            return current_joints
    
    def step(self, action=None, delta_flag=True):
        """
        执行单步仿真
        :param action: 外部输入的action（可选，None则从数据集读取）
        :return: obs, reward, done, success_flag
        """
        # 1. 获取控制指令：delta 模式把增量动作叠加到当前目标；绝对模式直接覆盖
        if delta_flag:
            action = action.cpu().numpy()
            self.target_control = apply_action_to_state(self.target_control, action)
        else:
            self.target_control = action.cpu().numpy()
        
        # 2. 解析手部位姿
        right_hand_poses = self.target_control[8:15]
        left_hand_poses = self.target_control[16:23]
        
        # 拆分位置和姿态
        right_target_xyz = right_hand_poses[:3]
        right_target_quat = right_hand_poses[3:]
        left_target_xyz = left_hand_poses[:3]
        left_target_quat = left_hand_poses[3:]
        
        # 3. 获取当前关节状态（qpos 布局：前 7 维物体自由关节；左臂 10:16，右臂 18:24）
        current_state = self.env.data.qpos.copy()
        current_right_joints = current_state[18:24]
        current_left_joints = current_state[10:16]
        
        # 4. 求解IK
        self.ng_flag = False
        right_ik_sol = self.solve_ik(right_target_xyz, right_target_quat, current_right_joints, is_right=True)
        left_ik_sol = self.solve_ik(left_target_xyz, left_target_quat, current_left_joints, is_right=False)
        
        # 5. 构建动作指令
        action = np.zeros(26)
        action[0:4] = self.target_control[0:4]               # base_xyz_pitch
        action[6:10] = self.target_control[4:8]              # waist_height_roll
        action[10:16] = left_ik_sol                     # 左手关节
        action[18:24] = right_ik_sol                    # 右手关节
        
        # 抓取控制：扳机 1→夹爪闭合(0)，扳机 0→张开(-0.04)，两指对称
        right_trigger = self.target_control[15]
        left_trigger = self.target_control[23]
        action[24] = action[25] = -0.04 * (1 - right_trigger)  # 右手抓取
        action[16] = action[17] = -0.04 * (1 - left_trigger)    # 左手抓取
        
        # 6. 刚性绑定处理（单手互斥：另一只手已抓住时不允许再抓）
        # 右手绑定：右指 geom(32/33) 碰到物体 geom(2) 且扳机扣下 → 建立绑定
        if not self.right_grab and right_trigger > 0.5 and not self.left_grab:
            if self.is_contcat(self.data.contact.geom2, [32, 33], self.data.contact.geom1, 2):
                self.right_grab = True
                self.right_bind.bind()
        if right_trigger < 0.5 and self.right_grab:
            self.right_grab = False
            self.right_bind.release()
        self.right_bind.step()
        
        # 左手绑定：左指 geom(23/24) 碰到物体 → 建立绑定
        if not self.left_grab and left_trigger > 0.5 and not self.right_grab:
            if self.is_contcat(self.data.contact.geom2, [23, 24], self.data.contact.geom1, 2):
                self.left_grab = True
                self.left_bind.bind()
        if left_trigger < 0.5 and self.left_grab:
            self.left_grab = False
            self.left_bind.release()
        self.left_bind.step()
        
        # 碰撞处理：物体碰到地面/桌面时清零其速度，防止弹跳
        if self.is_contcat(self.data.contact.geom2, [2], self.data.contact.geom1, 0):
            self.env.data.qvel[:7] = 0
        
        # 7. 执行仿真步进
        obs, reward, done, _ = self.env.step(action)
        obs['state'] = self.target_control
        
        # 8. 检查任务成功：物体位置进入目标点 0.5m 范围内即算成功
        # self.env.data.qpos[:3] = np.array([-1.43650353, 0.64757623,  2.70245912])
        success_flag = is_pos_close(self.env.data.qpos[:3], np.array([-1.43650353, 0.64757623,  2.70245912]), 0.50)
        # print(self.env.data.qpos[:3], success_flag)
        # # 9. 数据记录：拼 22 维控制向量，算相邻帧增量动作，组 LeRobot 格式帧
        if True:
            control_action_full = np.concatenate([
                action[0:4],        # base_xyz_pitch (4)
                action[6:8],        # waist_height_roll (2)
                action[8:10],       # head_action (2)
                right_hand_poses,   # (7)
                np.array([right_trigger]),
                left_hand_poses,    # (7)
                np.array([left_trigger]),
            ], axis=0)              # -> (22,)
            
            # 计算动作增量
            if self.pre_state is None:
                self.pre_state = control_action_full.copy()
                delta_action = np.zeros_like(control_action_full)
            else:
                delta_action = compute_action(control_action_full, self.pre_state)
                self.pre_state = control_action_full.copy()
            
            # 保存帧数据
            frame = {
                "observation.images.head_right": obs["rgb"][2],  # eye_cam2
                "observation.images.head_left": obs["rgb"][1],   # eye_cam1
                "observation.images.hand_right": obs["rgb"][3],  # r_cam
                "observation.images.hand_left": obs["rgb"][4],   # l_cam
                "observation.state": control_action_full,
                "action": delta_action,
                "control": control_action_full,
                "task": f"task_{self.task_id}"
            }
            obs['state'] = control_action_full
            obs['frame_data'] = frame
            if self.save_flag:
                self.data_saver.add_frame(frame)
                pass
        
        # 10. 更新帧索引
        return obs, reward, done, success_flag
    
    def save_episode(self):
        self.data_saver.save_episode()
    
    def finalize(self):
        if self.save_flag:
            self.data_saver.finalize()
            pass
        pass
    
    def run(self, max_steps=None):
        """
        运行主循环
        :param max_steps: 最大步数（None则无限运行）
        """
        step_count = 0
        # try:
        while max_steps is None or step_count < max_steps:
            # 执行单步
            obs, reward, done, success_flag = self.step()
            
            # 打印状态
            print(f"Step: {step_count}, Base pos: {self.env.data.qpos[:7]}, Success: {success_flag}")
            
            step_count += 1
            
            # 按ESC退出
            # if glfw.window_should_close(glfw.get_primary_monitor()):
            #     break
                    
        # finally:
        #     # 释放资源
        #     self.cleanup()
    
    def cleanup(self):
        """清理资源"""
        glfw.terminate()
        # print("资源已释放，仿真结束")


# ===================== 使用示例：数据集回放 =====================
if __name__ == "__main__":
    # 配置路径（DATASET_PATH 需指向真实 LeRobot 数据集，仓库内 test_data 为占位）
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    DATASET_PATH = 'data18/data_20251218_215457'

    # dataset = LeRobotDataset(DATASET_PATH)
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    
    # 创建控制器实例
    controller = RobotController(XML_PATH, URDF_PATH)
    print('start!')

    # 逐帧回放采集时的 control 指令，在仿真中复现轨迹
    for i in range(len(dataset)):
        controller.step(dataset[i]['control'])
    