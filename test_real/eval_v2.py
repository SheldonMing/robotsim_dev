try:
    import mujoco  # type: ignore
except ModuleNotFoundError:
    mujoco = None  # Mujoco 在本脚本中仅用于可选渲染
import numpy as np
import time
import zmq
import threading
import queue
import json
import cv2
try:
    from tqdm import tqdm
except ModuleNotFoundError:
    # tqdm 仅用于进度条；缺失时退化为普通迭代
    def tqdm(iterable, *args, **kwargs):  # type: ignore
        return iterable
from datetime import datetime
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ModuleNotFoundError:
    LeRobotDataset = None  # type: ignore
from scipy.spatial.transform import Rotation as R, Slerp
from typing import Any, Dict, List, Optional, Sequence, Tuple

import os
import logging
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
try:
    import xrobotoolkit_sdk as xrt  # type: ignore
except ModuleNotFoundError:
    # 没有 XR 设备/SDK 时，把按钮都视为未按下（用于后台批量跑）。
    class _XrtStub:
        @staticmethod
        def init() -> None:
            return

        @staticmethod
        def get_A_button() -> bool:
            return False

        @staticmethod
        def get_B_button() -> bool:
            return False

        @staticmethod
        def get_X_button() -> bool:
            return False

        @staticmethod
        def get_Y_button() -> bool:
            return False

    xrt = _XrtStub()  # type: ignore

# ===================== 日志配置 =====================
LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"eval_robot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)

# ===================== 常量定义 =====================
# 路径配置
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
SIM_XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
ROOT_DATA_DIR = "./real_data"
REPLAY_DATA_DIR = "/home/nvidia/Documents/ZED/sim/real_data/data_20260113_184014"

TARGET_CONTROL_CURRENT = np.array([-1.0476e-06, -3.8138e-01,  4.5667e-01,  7.0711e-01,  7.0711e-01,
         1.2073e-17,  3.0000e-06, -5.0000e-01,  0.0000e+00,  0.0000e+00,
         0.0000e+00,  1.0000e+00,  0.0000e+00,  0.0000e+00,  0.0000e+00,
         0.0000e+00])

SIM_ENV = False

# 控制参数
CONTROL_FREQUENCY = 10
RECORD_FREQUENCY = 10  # 30Hz落盘
DURATION_TIME = 300
RECORD_INTERVAL = 1.0 / RECORD_FREQUENCY
IK_POSITION_COST = 0.5
IK_ORIENTATION_COST = 0.1
IK_LM_DAMPING = 0.5
TRACKER_ALPHA = 1.0
MEGER_WEIGHT = 1 # 1new 0old
NOSUM = True
WAIT_FLAG = True

# body_ctl 腰部(4,5)与头部(6,7)固定值：与 run() 里下发序列一致。
# 说明：前几帧若未固定，(1) together 阶段用的是录制数据里的 observation.state，腰/头会跟数据走；
# (2) 模型闭环后 build_robot_target_control_sequence_* 里 apply_action_to_state 对 0:8 做 state+delta，
# 仅覆盖 [:,4] 时腰 roll(5) 仍会随模型 action 变化。
FIXED_BODY_WAIST_HEIGHT = 0.5  # dim 4 waist_height
FIXED_BODY_WAIST_ROLL = 0.0  # dim 5 waist_roll
FIXED_BODY_HEAD_RX = 0.0  # dim 6
FIXED_BODY_HEAD_RZ = 0.6  # dim 7

# 首次发出观测后，若模型尚未返回动作，主循环是否阻塞直到收到（避免无预测时空转 _step）
EVAL_BLOCK_UNTIL_FIRST_ACTION = os.environ.get("EVAL_BLOCK_UNTIL_FIRST_ACTION", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)

ORBBEC_ZMQ_ADDR = "tcp://127.0.0.1:5301"

# 与 teleop.RosCameraManager 一致：ROS2 sensor_msgs/CompressedImage。
# 本脚本仅保留 ROS 相机取图路径。


def _eval_ros_camera_manager_config():
    """与 test_real/test_teleop_robot.py 中 RosCameraManagerConfig 默认 topic 一致；可用 TELEOP_ROS_TOPIC_* / EVAL_ROS_TOPIC_* 覆盖。"""
    from teleop.ros_camera_manager import RosCameraManagerConfig

    # 默认与 test_teleop_robot.py 硬编码相同
    _defaults = {
        "head_color": "/phi/camera/head/color/image_raw/compressed",
        "head_depth": "/phi/camera/head/depth/image_raw/compressedDepth",
        "right_arm_color": "/phi/camera/right_arm/color/image_raw/compressed",
        "right_arm_depth": "/phi/camera/right_arm/depth/image_rect_raw/compressedDepth",
        "left_arm_color": "/phi/camera/left_arm/color/image_raw/compressed",
        "left_arm_depth": "/phi/camera/left_arm/depth/image_rect_raw/compressedDepth",
    }

    def _t(teleop_key: str, eval_key: str, default: str) -> str:
        v = os.environ.get(teleop_key, "").strip()
        if v:
            return v
        v = os.environ.get(eval_key, "").strip()
        return v if v else default

    return RosCameraManagerConfig(
        head_color_topic=_t("TELEOP_ROS_TOPIC_HEAD_COLOR", "EVAL_ROS_TOPIC_HEAD_COLOR", _defaults["head_color"]),
        head_depth_topic=_t("TELEOP_ROS_TOPIC_HEAD_DEPTH", "EVAL_ROS_TOPIC_HEAD_DEPTH", _defaults["head_depth"]),
        left_arm_color_topic=_t(
            "TELEOP_ROS_TOPIC_LEFT_ARM_COLOR", "EVAL_ROS_TOPIC_LEFT_ARM_COLOR", _defaults["left_arm_color"]
        ),
        right_arm_color_topic=_t(
            "TELEOP_ROS_TOPIC_RIGHT_ARM_COLOR", "EVAL_ROS_TOPIC_RIGHT_ARM_COLOR", _defaults["right_arm_color"]
        ),
        right_arm_depth_topic=_t(
            "TELEOP_ROS_TOPIC_RIGHT_ARM_DEPTH", "EVAL_ROS_TOPIC_RIGHT_ARM_DEPTH", _defaults["right_arm_depth"]
        ),
        left_arm_depth_topic=_t(
            "TELEOP_ROS_TOPIC_LEFT_ARM_DEPTH", "EVAL_ROS_TOPIC_LEFT_ARM_DEPTH", _defaults["left_arm_depth"]
        ),
    )


def _ros_images_has_data(imgs: Dict[str, Any]) -> bool:
    """get_images 是否已有至少一路解码完成的图像（非空 ndarray）。"""
    if not imgs:
        return False
    for v in imgs.values():
        if v is None:
            continue
        if isinstance(v, np.ndarray) and v.size > 0:
            return True
    return False


def _wait_ros_first_frame(ros_mgr: Any, *, timeout_sec: float = 15.0, poll_interval: float = 0.05) -> bool:
    """
    connect 后等待首帧。RosCamera 在回调里把解码丢进线程池，首条消息到达后仍可能短暂 get_images 为空，
    必须轮询直到解码写入 _images（与 test_teleop 主循环里「晚一点再取」效果相同）。
    """
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        imgs = ros_mgr.get_images()
        if _ros_images_has_data(imgs):
            keys = [k for k, v in imgs.items() if isinstance(v, np.ndarray) and v.size > 0]
            logger.info("ROS 相机已收到解码图像: %s", keys)
            return True
        time.sleep(poll_interval)
    logger.warning(
        "ROS 相机 %.1fs 内仍无图像；请检查 topic、ROS_DOMAIN_ID、发布端是否在播。可用环境变量 EVAL_ROS_FIRST_FRAME_TIMEOUT 调整等待秒数。",
        timeout_sec,
    )
    return False


def _poll_ros_images(ros_mgr: Any, *, max_attempts: int = 50, interval_sec: float = 0.006) -> Dict[str, Any]:
    """每步取图：解码异步完成前多试几次（通常 <50ms）。"""
    imgs: Dict[str, Any] = {}
    for _ in range(max_attempts):
        imgs = ros_mgr.get_images()
        if _ros_images_has_data(imgs):
            return imgs
        time.sleep(interval_sec)
    return imgs


def _obs_u8_rgb_hwc_to_model_chw(img: np.ndarray) -> np.ndarray:
    """
    single_obs 用：与 build_frame_data_from_ros_images 一致先得到 uint8 HWC（该函数内彩色已为 RGB），
    再对每路图像 cv2.cvtColor 后归一化为 float32 CHW [0,1]。
    默认 RGB→BGR，与常见按 BGR 三通道序推理的接口一致；若模型训练为 RGB CHW，可改为不调用 cvt 或改用 BGR2RGB。
    """
    x = np.asarray(img, dtype=np.uint8)
    if x.ndim != 3 or x.shape[2] != 3:
        return np.zeros((3, 256, 256), dtype=np.float32)
    x = cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
    return (x.astype(np.float32) / 255.0).transpose(2, 0, 1)


# 坐标系变换矩阵
R_CHANGE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
R_CHANGE2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])


# 模型观测窗口长度：一次送入 n_obs 帧
N_OBS = 1  # 可按需修改，表示“前看的数量”

# test args
IS_TRAIN_DATA = False
IS_6D_POSE = True

DATA_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/pick_sofa_32"


# ===================== 导入依赖模块 =====================
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from model.model_cli import ModelMonitor
from model.model_cli_v2 import ModelMonitor

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import *

from utils.camera.realsense import resize_pad_square
from robot.robot import Robot, RobotType
from utils.action_delta import (
    compute_arm_action, 
    apply_arm_action_to_state, 
    build_target_control_sequence, 
    build_robot_target_control_sequence, 
    build_robot_target_control_sequence_nosum,
    compute_action,
    compute_action_6d,
    apply_action_to_state,
    rot6d2origin,
    origin2rot6d,
    rot6d2origin_batch,
    find_nearest_point_in_chunk,
)
from utils.recording_utils import (
    init_data_saver as init_common_data_saver,
    save_episode_frames,
    build_frame_data_from_ros_images,
)
from config.constants import (
    ROBOT_ADDR,
    ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
    ROBOT_CONTROL_SERVER_ADDR,
    ROBOT_CONTROL_SIM_ADDR,
    ROBOT_STATE_TRANSPORT,
    ROBOT_TYPE,
    MODEL_IP,
    MODEL_OBS_PORT,
    MODEL_ACTION_PORT,
)

# ===================== 线程安全的数据共享类 =====================
class SharedData:
    """线程安全的数据共享容器，用于各线程间数据交换"""
    def __init__(self):
        # 状态数据
        self.state_data = {
            "arm_state": np.zeros(24),
            "timestamp": 0.0
        }
        # 控制指令队列（sequence指令）
        self.control_queue = queue.Queue(maxsize=1000)
        # 记录每条控制所属的“当前预测序列中的第几帧”索引
        self.control_index_queue = queue.Queue(maxsize=1000)
        # 控制状态
        self.control_state = {
            "pre_control": np.zeros(24),
            "current_control": np.zeros(24),
            "current_action": np.zeros(24),
            "current_index": -1,  # 当前下发控制在该次预测序列中的帧索引
        }
        # 抓手数据
        self.gripper_data = None
        # 运行控制
        self.running = True
        self.recording = False
        # 锁
        self.camera_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.gripper_lock = threading.Lock()

    def update_state_data(self, data: Dict):
        """更新状态数据（线程安全）"""
        with self.state_lock:
            self.state_data.update(data)

    def get_state_data(self) -> Dict:
        """获取状态数据（线程安全）"""
        with self.state_lock:
            return self.state_data.copy()

    def update_control_state(self, data: Dict):
        """更新控制状态（线程安全）"""
        with self.control_lock:
            self.control_state.update(data)

    def get_control_state(self) -> Dict:
        """获取控制状态（线程安全）"""
        with self.control_lock:
            return self.control_state.copy()

    def update_gripper_data(self, data: Dict):
        """更新抓手数据（线程安全）"""
        with self.gripper_lock:
            self.gripper_data = data

    def get_gripper_data(self) -> Optional[Dict]:
        """获取最新抓手数据（立即返回，不阻塞）"""
        with self.gripper_lock:
            return self.gripper_data.copy() if isinstance(self.gripper_data, dict) else self.gripper_data

    def add_control_sequence(self, sequence, indices: Optional[np.ndarray] = None):
        """
        添加控制指令序列到队列
        sequence: (N, D) 数组或可迭代，每一项是一个 control 向量
        indices:  (N,) 数组，可选，表示该控制在本次预测中的帧编号；若为 None，则使用 -1
        """
        sequence = np.asarray(sequence)
        if indices is None:
            indices = -np.ones(sequence.shape[0], dtype=int)
        for cmd, idx in zip(sequence, indices):
            try:
                self.control_queue.put(cmd, timeout=0.1)
                self.control_index_queue.put(int(idx), timeout=0.1)
            except queue.Full:
                logger.warning("控制指令队列已满，丢弃部分指令")

    def get_next_control_cmd(self) -> Optional[Dict]:
        """获取下一个控制指令（非阻塞）"""
        try:
            return self.control_queue.get_nowait()
        except queue.Empty:
            return None

    def get_next_control_index(self) -> int:
        """获取下一个控制指令对应的预测帧索引（非阻塞）；若不存在则返回 -1"""
        try:
            return self.control_index_queue.get_nowait()
        except queue.Empty:
            return -1

    def clear_control_queue(self):
        """清空控制指令队列"""
        with self.control_lock:
            try:
                while True:
                    self.control_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                while True:
                    self.control_index_queue.get_nowait()
            except queue.Empty:
                pass

    def get_pending_controls_array(self) -> np.ndarray:
        """
        获取当前队列中尚未发送的 control 向量快照，按 FIFO 顺序返回为 (N, D) 数组。
        不会破坏队列顺序。
        """
        with self.control_lock:
            items = []
            idx_items = []
            try:
                while True:
                    cmd = self.control_queue.get_nowait()
                    items.append(cmd)
            except queue.Empty:
                pass

            # 将元素按原顺序放回队列
            for cmd in items:
                self.control_queue.put(cmd)

            if not items:
                return np.empty((0, 0), dtype=np.float32)

            return np.stack(items, axis=0)

    def reset(self):
        self.clear_control_queue()
        self.control_state = {
            "pre_control": np.zeros(24),
            "current_control": np.zeros(24),
            "current_action": np.zeros(24),
            "current_index": -1,  # 当前下发控制在该次预测序列中的帧索引
        }
        # 状态数据
        self.state_data = {
            "arm_state": np.zeros(24),
            "timestamp": 0.0
        }
        
    def stop(self):
        """停止所有线程"""
        self.running = False
        self.recording = False

# ===================== 轨迹记录与可视化工具 =====================
class TrajectoryRecorder:
    """轨迹记录器：保存target_control_sequence、old/new action序列"""
    def __init__(self, save_dir: str = "./trajectory_records"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.trajectory_history = []  # 存储所有target_control_sequence
        self.sequence_history = []    # 存储每次的old/new/merged序列

    def record_target_sequence(self, control_seq: np.ndarray, step: int):
        """记录target_control_sequence
        Args:
            control_seq: (N,16) 控制序列数组
            step: 当前主循环步数
        """
        record = {
            "step": step,
            "timestamp": time.time(),
            "sequence": control_seq.copy(),
            "shape": control_seq.shape
        }
        self.trajectory_history.append(record)
        logger.info(f"记录轨迹序列: step={step}, shape={control_seq.shape}")

    def record_sequence_pair(self, old_seq: np.ndarray, new_seq: np.ndarray, merged_seq: np.ndarray, step: int):
        """记录old/new/merged序列用于对比
        Args:
            old_seq: 旧动作序列 (N,16)
            new_seq: 新模型输出序列 (N,16)
            merged_seq: 融合后的序列 (N,16)
            step: 当前主循环步数
        """
        record = {
            "step": step,
            "timestamp": time.time(),
            "old_sequence": old_seq.copy(),
            "new_sequence": new_seq.copy(),
            "merged_sequence": merged_seq.copy(),
            "shape": old_seq.shape
        }
        self.sequence_history.append(record)
        # logger.info(f"记录序列对比: step={step}, shape={old_seq.shape}")

    def save_all_records(self):
        """保存所有记录到pkl文件（便于后续分析）"""
        save_path = self.save_dir / f"trajectory_records_{self.timestamp}.pkl"
        data = {
            "trajectory_history": self.trajectory_history,
            "sequence_history": self.sequence_history,
            "timestamp": self.timestamp
        }
        with open(save_path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"所有轨迹记录已保存到: {save_path}")

    def plot_3d_trajectory(self, save_fig: bool = True):
        """绘制3D轨迹对比图（仅展示位置x/y/z）"""
        if not self.trajectory_history:
            logger.warning("无轨迹数据，无法绘制3D图")
            return

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        colors = plt.cm.rainbow(np.linspace(0, 1, len(self.trajectory_history)))

        # 绘制所有target轨迹
        for i, record in enumerate(self.trajectory_history):
            seq = record["sequence"]
            pos = seq[:, :3]  # 提取x/y/z位置
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 
                    color=colors[i], label=f"Step {record['step']}", linewidth=2)

        ax.set_xlabel("X (m)", fontsize=12)
        ax.set_ylabel("Y (m)", fontsize=12)
        ax.set_zlabel("Z (m)", fontsize=12)
        ax.set_title(f"3D Trajectory History (Total: {len(self.trajectory_history)})", fontsize=14)
        ax.legend()
        plt.tight_layout()

        if save_fig:
            fig_path = self.save_dir / f"3d_trajectory_{self.timestamp}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            logger.info(f"3D轨迹图已保存到: {fig_path}")
        # plt.show()

    def plot_sequence_comparison(self, sequence_idx: int = -1, save_fig: bool = True):
        """绘制old/new/merged序列的位置对比图
        Args:
            sequence_idx: 要对比的序列索引，默认-1表示最新一次
        """
        if not self.sequence_history:
            logger.warning("无序列对比数据")
            return
        if sequence_idx >= len(self.sequence_history):
            logger.error(f"序列索引超出范围，最大索引: {len(self.sequence_history)-1}")
            return

        record = self.sequence_history[sequence_idx]
        old_pos = record["old_sequence"][:, :3]
        new_pos = record["new_sequence"][:, :3]
        merged_pos = record["merged_sequence"][:, :3]
        steps = np.arange(len(old_pos))

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        axes[0].plot(steps, old_pos[:, 0], label="Old", color="blue", marker=".")
        axes[0].plot(steps, new_pos[:, 0], label="New", color="red", marker=".")
        axes[0].plot(steps, merged_pos[:, 0], label="Merged", color="green", marker=".")
        axes[0].set_ylabel("X (m)")
        axes[0].set_title(f"Sequence Comparison (Step {record['step']}) - X Axis")
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(steps, old_pos[:, 1], label="Old", color="blue", marker=".")
        axes[1].plot(steps, new_pos[:, 1], label="New", color="red", marker=".")
        axes[1].plot(steps, merged_pos[:, 1], label="Merged", color="green", marker=".")
        axes[1].set_ylabel("Y (m)")
        axes[1].set_title("Y Axis")
        axes[1].grid(True)

        axes[2].plot(steps, old_pos[:, 2], label="Old", color="blue", marker=".")
        axes[2].plot(steps, new_pos[:, 2], label="New", color="red", marker=".")
        axes[2].plot(steps, merged_pos[:, 2], label="Merged", color="green", marker=".")
        axes[2].set_xlabel("Sequence Step")
        axes[2].set_ylabel("Z (m)")
        axes[2].set_title("Z Axis")
        axes[2].grid(True)

        plt.tight_layout()
        if save_fig:
            fig_path = self.save_dir / f"sequence_comparison_step_{record['step']}_{self.timestamp}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            logger.info(f"序列对比图已保存到: {fig_path}")
        # plt.show()



class StateReceiverThread(threading.Thread):
    """状态接收线程：通过 Robot.get_state() 获取状态（与 test_teleop_robot 一致）。"""

    def __init__(self, shared_data: SharedData, robot: Robot):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.robot = robot

    def run(self):
        logger.info("状态接收线程已启动（Robot.get_state）")
        while self.shared_data.running:
            try:
                state = self.robot.get_state()
                state = np.asarray(state, dtype=np.float64)
                self.shared_data.update_state_data({
                    "arm_state": state,
                    "timestamp": time.time(),
                })
            except Exception as e:
                logger.error(f"状态线程异常: {e}")
                time.sleep(0.01)
            time.sleep(0.001)

    def stop(self) -> None:
        """Robot 在 RealEnvTester.stop 中统一 close。"""
        return

class ControlSenderThread(threading.Thread):
    """控制发送线程：从队列取 control，经 Robot 下发（与 replay/test_teleop 同一 ZMQ DEALER 身份与队列）。"""
    def __init__(self, shared_data: SharedData, kinematics: MinkIKKinematics, robot: Robot):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.kinematics = kinematics
        self.robot = robot
        # 初始化控制状态
        self.pre_control = np.zeros(24)
        self.pre_control[11] = self.pre_control[19] = 1.0
        self.init_control_status = None

        try:
            time.sleep(0.5)
            # 发送开始标识
            self.robot.send_start()
            self.robot.send_back_zero()
            time.sleep(2)
            dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou_base'
            # dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_merge72pick'
            # dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260203_190204_20'
            dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple_30_base'
            dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/pick_apple42_10hz_base'
            dataset_path = '/opt/project/ai/datasets/paomo_test040401_data'
            if LeRobotDataset is not None:
                dataset = LeRobotDataset(
                    repo_id='replay',
                    root=dataset_path,
                    video_backend='pyav',
                    episodes=[1],
                )
                control = rot6d2origin(dataset[0]['observation.state'])
            else:
                # 没有 lerobot 依赖时，用全零 control 做启动占位
                control = np.zeros(24, dtype=np.float64)
            # control = np.array([
            #     0.0677, -0.0173, 0.0, 0.0574, 
            #     0.7011, -0.0051, -0.1, 0.5, 
            #     0, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0, 
            #     -1.0476e-06, -0.3814, 0.4567, 0.7071, 0.7071, 1.2073e-17, 3e-06, 0.0])
            # TODO fix head position
            control[4] = FIXED_BODY_WAIST_HEIGHT
            control[5] = FIXED_BODY_WAIST_ROLL
            control[6] = FIXED_BODY_HEAD_RX
            control[7] = FIXED_BODY_HEAD_RZ
            self.init_control_status = control.copy()
            self.robot.send_control_dict(
                {
                    "command": "together",
                    "data": control.tolist(),
                    "grab": 1,
                    "timestamp": time.time(),
                }
            )
            logger.info("发送控制指令")
            time.sleep(2)
        except:
            ...

    
    def reset_status(self):
        """Reset control status to initial state."""
        self.robot.send_control_dict(
            {
                "command": "together",
                "data": self.init_control_status.tolist(),
                "grab": 1,
                "timestamp": time.time(),
            }
        )
    
    def run(self):
        logger.info("控制发送线程已启动")
        
        while self.shared_data.running:
            # 遥操作暂停逻辑：按下 Y 键时清空队列并暂停下发
            try:
                if xrt.get_Y_button():
                    self.shared_data.clear_control_queue()
                    time.sleep(0.05)
                    continue
            except Exception as e:
                logger.error(f"读取遥操作按键状态失败: {e}")

            # 获取下一个控制指令及其在预测序列中的帧索引
            control_cmd = self.shared_data.get_next_control_cmd()
            control_idx = self.shared_data.get_next_control_index()
            
            if control_cmd is not None and len(control_cmd) > 0:
                try:
                    # 无论来源是模型预测还是遥操作介入，统一固定腰部控制
                    control_cmd = np.asarray(control_cmd, dtype=np.float64).copy()
                    if control_cmd.shape[0] > 7:
                        ...
                        # 与 teleop/replay 保持一致：固定腰部两个自由度
                        # control_cmd[6] = 0.8
                        # control_cmd[7] = 0.0

                    # 构造并发送控制消息
                    message = {
                        'command': 'body_ctl',
                        'data': control_cmd.tolist(),
                        'grab': 1,
                        'timestamp': time.time(),
                    }
                    # print(f'send control cmd {control_cmd.tolist()}')
                    self.robot.send_control_dict(message)

                    # 计算action并更新控制状态
                    current_control = np.zeros(24)
                    current_control = control_cmd
                    # action = compute_arm_action(current_control, self.pre_control)
                    
                    # 更新共享状态
                    self.shared_data.update_control_state({
                        "pre_control": self.pre_control,
                        "current_control": current_control,
                        "current_action": np.zeros(24),
                        "current_index": control_idx,
                    })
                    
                    self.pre_control = current_control.copy()
                    
                except Exception as e:
                    logger.error(f"发送控制指令失败: {e}")
            
            time.sleep(1/CONTROL_FREQUENCY)  # 控制发送频率

    def stop(self):
        """停止线程并释放资源"""
        return

# ===================== 核心测试类 =====================
class RealEnvTester:
    """
    真实环境测试类
    - 图像：与 test_teleop_robot 相同，RosCameraManager.connect 后每步 get_images()
    - 状态/控制/抓手：独立线程；以 RECORD_FREQUENCY 整合数据并写入 frames
    - 支持发送 control 指令序列
    """
    def __init__(self):
        # 1. 初始化共享数据容器
        self.shared_data = SharedData()
        self.target_action_sequence = None
        # 保存每次的 target_control_sequence[:EVAL_TIME, :]，最后写入 CSV
        self.target_control_sequence_saved = []
        # 初始化轨迹记录器
        self.trajectory_recorder = TrajectoryRecorder()
        self.left_gripper_flag = False
        self.right_gripper_flag = False
        self.task_name = "task_grab"
        # 2. 初始化运动学求解器
        self.kinematics = MinkIKKinematics(
            urdf_path=URDF_PATH,
            xml_path=XML_PATH,
            base_link="base_link",
            ee_link="link6",
            ee_site="attachment_site",
            position_cost=IK_POSITION_COST,
            orientation_cost=IK_ORIENTATION_COST,
            lm_damping=IK_LM_DAMPING,
        )

        # 与 test_real/test_teleop_robot.py 一致：用 Robot 封装状态（含人形底盘/腰部位姿）
        state_transport = os.environ.get("TELEOP_STATE_TRANSPORT", ROBOT_STATE_TRANSPORT).strip()
        state_host = os.environ.get("TELEOP_STATE_HOST", ROBOT_ADDR).strip()
        state_right_port = int(os.environ.get("TELEOP_STATE_RIGHT_PORT", "5555"))
        state_left_port = int(os.environ.get("TELEOP_STATE_LEFT_PORT", "5565"))
        robot_type_str = os.environ.get("TELEOP_ROBOT_TYPE", ROBOT_TYPE).strip()
        control_model = zmq.DEALER
        control_endpoint=ROBOT_CONTROL_SERVER_ADDR
        if SIM_ENV:
            state_host = "127.0.0.1"
            control_model = zmq.PUB
            control_endpoint = ROBOT_CONTROL_SIM_ADDR
        self.robot = Robot(
            kinematics=self.kinematics,
            robot_type=RobotType(robot_type_str),
            is_joint=False,
            control_endpoint=control_endpoint,
            secondary_control_endpoint=ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
            state_transport=state_transport,
            robot_ip=state_host,
            right_port=state_right_port,
            left_port=state_left_port,
            control_mode=control_model,
        )
        logger.info(
            "Robot 状态: transport=%s host=%s right_port=%d left_port=%d type=%s",
            state_transport,
            state_host,
            state_right_port,
            state_left_port,
            robot_type_str,
        )

        from teleop.ros_camera_manager import RosCameraManager

        self._ros_camera_manager = RosCameraManager(_eval_ros_camera_manager_config())
        # 与 test_teleop_robot.py 一致：主线程 connect，每帧 get_images()，不用后台相机线程
        self._ros_camera_manager.connect()
        logger.info(
            "ROS 相机已 connect（CompressedImage）；topic 默认与 test_teleop_robot 相同，"
            "可用 TELEOP_ROS_TOPIC_* 或 EVAL_ROS_TOPIC_* 覆盖。"
        )
        if os.environ.get("EVAL_SKIP_ROS_WAIT", "").strip().lower() not in ("1", "true", "yes"):
            try:
                t0 = float(os.environ.get("EVAL_ROS_FIRST_FRAME_TIMEOUT", "15"))
            except ValueError:
                t0 = 15.0
            _wait_ros_first_frame(self._ros_camera_manager, timeout_sec=t0)

        if IS_TRAIN_DATA:
            self.train_data = []
            if LeRobotDataset is None:
                logger.warning("IS_TRAIN_DATA=1 但缺少 lerobot 依赖：train_data 将为空。")
            else:
                self.dataset = LeRobotDataset(repo_id='replay', root=DATA_PATH, video_backend='pyav', episodes=[15])
                for i in tqdm(range(min(DURATION_TIME, len(self.dataset)))):
                    if i % EVAL_TIME != 0:
                        # 这里原逻辑会 append `frame`，但 frame 在当前作用域未定义；
                        # 保守处理：跳过非采样帧。
                        continue

                    temp = self.dataset[i]

                # 先把每个字段转成 np.array（或 tensor）
                frame = {
                    "observation.images.head_right": np.array(temp['observation.images.head_right']),
                    "observation.images.head_left": np.array(temp['observation.images.head_left']),
                    "observation.images.hand_right": np.array(temp['observation.images.hand_right']),
                    "observation.images.hand_left": np.array(temp['observation.images.hand_left']),
                    "observation.state": np.array(temp['observation.state']),
                    # "action": np.array(temp['action']),
                    "control": np.array(temp['control']),
                    "idx": i,
                    "task": "task_grab"
                }

                self.train_data.append(frame)

        self.current_step = 0
        self.target_control_current = TARGET_CONTROL_CURRENT

        # 观测历史，用于拼接成 (n_obs, C, H, W) / (n_obs, D)
        self.obs_history = []
        
        # 3. 初始化数据保存器（延迟到开始录制时）
        self.data_saver = None
        self.dataset_save_path = None
        self.model_monitor = ModelMonitor()
        self.model_monitor.start()  # 启动模型通信
        
        # 4. 初始化线程
        self.frames = []
        self.threads = {}
        self._init_threads()

    def _init_data_saver(self):
        """初始化数据保存器"""
        # 新增 Orbbec 256x256 彩色图一张
        extra_features = {
            "observation.images.orbbec": {
                "dtype": "video",
                "shape": (256, 256, 3),
                "names": ["height", "width", "rgb"],
                "fps": 30,
                "info": {
                    "video.height": 256,
                    "video.width": 256,
                    "video.codec": "av1",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": 30,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }
        }
        self.data_saver = init_common_data_saver(
            root_data_dir=ROOT_DATA_DIR,
            dataset_prefix="test_data",
            # extra_features=extra_features,
        )
        self.dataset_save_path = self.data_saver.dataset_path

    def _init_threads(self):
        """初始化所有工作线程（相机在主循环 _step 中同步 get_images，与 test_teleop_robot 一致）"""
        # 状态接收线程（Robot.get_state）
        # TODO 改成机器人 Robot 获取 state
        self.threads["state"] = StateReceiverThread(self.shared_data, self.robot)

        # TODO 改成机器人 Robot send control， 频率对齐
        # 控制发送线程
        self.threads["control"] = ControlSenderThread(self.shared_data, self.kinematics, self.robot)

        # 抓手监控线程（监听 tcp://*:9966，持续更新 SharedData.gripper_data）
        # self.threads["gripper"] = GripperMonitorThread(self.shared_data, port=9966)
        
        # 启动所有线程
        for name, thread in self.threads.items():
            thread.start()
            logger.info(f"{name}线程已启动")
        
        # 等待线程初始化完成
        time.sleep(5)

    def send_control_sequence(self, sequence: List[Dict], start_idx: int = 0):
        """
        发送控制指令序列
        :param sequence: control指令列表，每个指令格式：
            {
                "pose_xyz": [x, y, z],
                "pose_quat": [w, x, y, z],
                "gripper": 0.0,
                "grab": 0.0
            }
        """
        logger.info(f"发送控制序列，共{len(sequence)}条指令")
        # 为该批控制生成在“本次预测序列”中的帧索引
        N = len(sequence)
        indices = np.arange(start_idx, start_idx + N, dtype=int)
        self.shared_data.add_control_sequence(sequence, indices=indices)

    @staticmethod
    def _depth_vis_to_rgb(d: Optional[np.ndarray]) -> np.ndarray:
        if d is None:
            return np.zeros((256, 256, 3), dtype=np.uint8)
        d = resize_pad_square(d, 256)
        if d.ndim == 2:
            return cv2.cvtColor(d, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(d, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _model_hand_array(img: Optional[np.ndarray]) -> np.ndarray:
        if img is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        return img

    def _pack_visual_obs(self, camera_data: Dict[str, Any], *, for_train: bool) -> Dict[str, Any]:
        z = np.zeros((256, 256, 3), dtype=np.uint8)
        _ = for_train  # 仅保留 ROS 图像路径，参数用于兼容旧调用
        hc = camera_data.get("head_color")
        hd = camera_data.get("head_depth")
        if hc is not None:
            head_right = cv2.cvtColor(resize_pad_square(hc, 256), cv2.COLOR_BGR2RGB)
            head_left = head_right.copy()
        else:
            head_right = head_left = z
        head_depth_rgb = self._depth_vis_to_rgb(hd) if hd is not None else z.copy()
        hand_right = camera_data.get("orbbec_color")
        hand_left = camera_data.get("realsense_color")
        hand_right_depth = camera_data.get("orbbec_depth")
        hand_left_depth = camera_data.get("realsense_depth")
        if hand_right is None:
            orbbec_rgb_256 = z.copy()
        else:
            orbbec_rgb_256 = cv2.cvtColor(resize_pad_square(hand_right, 256), cv2.COLOR_BGR2RGB)
        return {
            "head_right": head_right,
            "head_left": head_left,
            "head_depth_rgb": head_depth_rgb,
            "orbbec_rgb_256": orbbec_rgb_256,
            "hand_right": hand_right,
            "hand_left": hand_left,
            "hand_right_depth": hand_right_depth,
            "hand_left_depth": hand_left_depth,
        }

    def _step(self) -> Dict:
        """
        主步进函数 - 30Hz调用，整合所有线程数据并返回frame
        :return: libero格式的frame数据
        """
        # 1. 获取各线程数据（图像与 test_teleop_robot 相同：每步 RosCameraManager.get_images）
        try:
            imgs = _poll_ros_images(self._ros_camera_manager)
        except Exception as e:
            logger.error(f"获取 ROS 图像失败: {e}")
            imgs = {}
        state_data = self.shared_data.get_state_data()
        control_state = self.shared_data.get_control_state()

        state_data["arm_state"] = origin2rot6d(state_data["arm_state"])
        control_state["current_control"] = origin2rot6d(control_state["current_control"])
        control_state["current_action"] = origin2rot6d(control_state["current_action"])

        # 2. 模型观测：与录制同源——由 build_frame_data_from_ros_images 得到 uint8 RGB，再转 CHW float；
        # 不再用 _pack_visual_obs 拼模型输入，避免与 imgs 解码路径不一致（BGR/RGB、/256）导致发黑或偏色。

        if IS_TRAIN_DATA:
            frame = self.train_data[self.current_step]
            state_data["arm_state"][0] = int(self.current_step)

        state_6d = np.asarray(state_data["arm_state"], dtype=np.float64)
        control_6d = np.asarray(control_state["current_control"], dtype=np.float64)
        action_6d = compute_action_6d(control_6d, state_6d)
        tid = int(control_state.get("current_index", -1))
        if tid < 0:
            tid = 0
        record_frame = build_frame_data_from_ros_images(
            imgs or {},
            state_6d,
            action_6d,
            control_6d,
            control_6d,
            tid,
            is_teleop=False,
            task_prefix="eval_task",
        )
        # record_frame["observation.images.orbbec"] = np.asarray(
        #     record_frame["observation.images.hand_right"], dtype=np.uint8, copy=True
        # )

        if not IS_TRAIN_DATA:

            single_obs = {
                "observation.images.head_right": _obs_u8_rgb_hwc_to_model_chw(
                    record_frame["observation.images.head_right"]
                ),
                "observation.images.head_left": _obs_u8_rgb_hwc_to_model_chw(
                    record_frame["observation.images.head_left"]
                ),
                "observation.images.hand_right": _obs_u8_rgb_hwc_to_model_chw(
                    record_frame["observation.images.hand_right"]
                ),
                "observation.images.hand_left": _obs_u8_rgb_hwc_to_model_chw(
                    record_frame["observation.images.hand_left"]
                ),
                # "observation.images.orbbec": _obs_u8_rgb_hwc_to_model_chw(
                #     record_frame["observation.images.orbbec"]
                # ),
                "observation.state": np.array(state_data["arm_state"], dtype=np.float32),
            }

            # 更新观测历史
            self.obs_history.append(single_obs)
            if len(self.obs_history) > N_OBS:
                self.obs_history.pop(0)

            # 不足 N_OBS 帧时，用最早一帧进行前向填充
            if len(self.obs_history) == 0:
                history = [single_obs]
            else:
                history = list(self.obs_history)
            while len(history) < N_OBS:
                history.insert(0, history[0])

            # 按时间维度堆叠成 (N_OBS, C, H, W) / (N_OBS, D)
            def stack_key(key):
                if N_OBS == 1:
                    # n_obs=1 时不额外增加时间维度：保持 (C,H,W)/(D)
                    return np.asarray(history[-1][key], dtype=np.float32)
                return np.stack([h[key] for h in history], axis=0).astype(np.float32)

            frame = {
                "observation.images.head_right": stack_key("observation.images.head_right"),
                "observation.images.head_left": stack_key("observation.images.head_left"),
                "observation.images.hand_right": stack_key("observation.images.hand_right"),
                "observation.images.hand_left": stack_key("observation.images.hand_left"),
                # "observation.images.orbbec": stack_key("observation.images.orbbec"),
                "observation.state": stack_key("observation.state"),  # (N_OBS, D)
                "idx": self.current_step,
                "task": self.task_name,
            }

        # 3. 添加到frames（如果正在录制）
        if self.shared_data.recording:
            if not self.pause_flag:
                self.frames.append(record_frame)
            else:
                if xrt.get_A_button():
                    self.frames.append(record_frame)

        if not self.pause_flag:
            self.current_step += 1
            logger.info(f"current step: {self.current_step}")
        # logger.info(f"frame size {len(self.frames)}")
        return frame

    def start_recording(self):
        """开始录制数据"""
        if self.data_saver is None:
            self._init_data_saver()
        self.shared_data.recording = True
        self.frames = []
        logger.info("开始录制数据")

    def stop_recording(self):
        """停止录制并保存数据"""
        self.shared_data.recording = False
        logger.info(f"停止录制，共采集{len(self.frames)}帧数据")
        
        if self.data_saver is None:
            logger.error("data_saver 未初始化，跳过保存。")
            self.frames = []
            return

        # 保存数据
        if self.frames:
            save_episode_frames(self.data_saver, self.frames, mark_last_success=False)
            logger.info(f"数据已保存到: {self.dataset_save_path}")
        self.frames = []

    def reset_status(self):
        """reset status"""
        logger.info("Resetting status...")
        self.current_step = 0
        self.shared_data.reset()
        
        self.robot.reset()
        # reset to original state
        # self.robot.send_start()
        self.threads["control"].reset_status()
        time.sleep(2)
        logger.info("Status reset completed.")
    
    def run(
        self,
        duration: float = None,
        *,
        pause_requests_event: Optional[threading.Event] = None,
        stop_prediction_event: Optional[threading.Event] = None,
        start_recording_event: Optional[threading.Event] = None,
    ):
        """
        运行主循环
        :param duration: 运行时长（秒），None则一直运行
        """
        logger.info("启动主测试循环（30Hz）")
        start = time.time()
        self.target_control_current = None
        waiting_for_action = False
        first_prediction_received = False
        new_action_sequence = None
        run_cnt = 1
        self.pause_flag = False
        self.first_grip_flag = True
        self.control_sequence_saved = []
        self.left_gripper = 0
        self.right_gripper = 0

        pause_requests_event = pause_requests_event or threading.Event()
        stop_prediction_event = stop_prediction_event or threading.Event()
        start_recording_event = start_recording_event or threading.Event()
        recording_started = False

        def latest_obs_state(obs_state: np.ndarray) -> np.ndarray:
            """n_obs 场景下统一取最后一帧状态，单帧输入则原样返回。"""
            obs_state = np.asarray(obs_state)
            return obs_state[-1] if obs_state.ndim >= 2 else obs_state
        
        while self.shared_data.running:
            loop_start = time.time()
            if start_recording_event.is_set() and not recording_started:
                self.start_recording()
                recording_started = True
            if xrt.get_Y_button():
                self.pause_flag = True
            # 非介入模式下，按 B 结束预测循环，交给外层执行保存流程
            if (not self.pause_flag) and xrt.get_X_button():
                logger.info("检测到 B 键，结束预测并准备保存数据")
                break
            
            # 执行步进
            frame = self._step()
            logger.info(f"current_step: {self.current_step} observation.state: {frame['observation.state']}")
            if self.target_control_current is None:
                self.target_control_current = latest_obs_state(frame['observation.state']).copy()
            
            # 如果暂停，则等待A键继续运行，并且接入摇操
            if self.pause_flag:
                if xrt.get_B_button():
                    # 退出遥操作介入：清理介入期残留控制，切回模型预测闭环
                    self.shared_data.clear_control_queue()
                    self.pause_flag = False
                    self.first_grip_flag = True
                    self.base_target_control_current = None
                    self.base_target_state_current = None
                    waiting_for_action = False  # 下一轮立即重新发 obs 请求预测
                    continue
                if xrt.get_A_button():
                    if self.first_grip_flag:
                        self.first_grip_flag = False
                        self.base_target_control_current = get_action(self.kinematics)[1]
                        base_state = frame['observation.state']
                        if IS_6D_POSE:
                            base_state = rot6d2origin(base_state)
                        self.base_target_state_current = latest_obs_state(base_state)
                    start = time.time()
                    control = get_action(self.kinematics)[1]
                    end = time.time()
                    logger.info(f"time: {end - start}")
                    control_delta = compute_action(control, self.base_target_control_current)
                    control_target = apply_action_to_state(self.base_target_state_current, control_delta)
                    logger.info(f"control_target: {control_target}")
                    self.shared_data.control_queue.put(control_target)
                else:
                    self.first_grip_flag = True

                elapsed = time.time() - loop_start
                if elapsed < RECORD_INTERVAL:
                    time.sleep(RECORD_INTERVAL - elapsed)
                else:
                    logger.warning(f"主循环超时: {elapsed:.3f}s")
                continue

            # ===== 动态时间预测：结果一到就发下一帧 =====
            sent_obs_this_iteration = False
            if not waiting_for_action:
                # 还没有在等待模型结果，则用当前 obs 触发一次预测
                if stop_prediction_event.is_set() or pause_requests_event.is_set():
                    # 暂停/停止时不再向模型请求新预测
                    waiting_for_action = True
                else:
                    self.model_monitor.send_observation(frame)
                    self.eval_obs_state = frame['observation.state']
                    logger.info(f"eval_obs_state: {self.eval_obs_state}")
                    if IS_6D_POSE:
                        self.eval_obs_state = rot6d2origin(self.eval_obs_state)
                    waiting_for_action = True
                    sent_obs_this_iteration = True
                    logger.info(f'infer step {run_cnt}')

            # 尝试获取最新动作（非阻塞）；首次预测可阻塞直到有结果
            action_data = self.model_monitor.get_latest_action()
            if (
                EVAL_BLOCK_UNTIL_FIRST_ACTION
                and action_data is None
                and not first_prediction_received
                and waiting_for_action
                and sent_obs_this_iteration
                and self.shared_data.running
            ):
                logger.info("等待首次模型推理结果（阻塞中）…")
                poll = 0.005
                while self.shared_data.running:
                    action_data = self.model_monitor.get_latest_action()
                    if action_data is not None:
                        break
                    time.sleep(poll)
                if action_data is None:
                    continue

            if action_data is not None:
                logger.warning(f"time: {time.time()}")
                logger.info(f'action step {run_cnt}')
                # TODO change to new model
                new_action_sequence = action_data['action']
                if type(new_action_sequence) is not np.ndarray:
                    new_action_sequence = np.array(new_action_sequence)
                success_proba = action_data['success_proba']
                logger.info(f"current_step: {self.current_step} success_proba: {success_proba}")
                # new_action_sequence = np.array(action_data)

                # 记录旧的 action 序列，用于可视化对比
                if self.target_action_sequence is not None:
                    old_action_sequence = self.target_action_sequence
                else:
                    old_action_sequence = new_action_sequence

                # rot6d → origin，并做抓手后处理
                if IS_6D_POSE:
                    new_action_sequence = rot6d2origin_batch(new_action_sequence)
                merge_action_sequence = (new_action_sequence)
                self.target_action_sequence = merge_action_sequence

                # 基于当前 eval_obs_state 生成新的 control 序列
                self.target_control_current = latest_obs_state(self.eval_obs_state)
                # merge_action_sequence = np.zeros((16, 24))
                # merge_action_sequence[:, 11] = 1
                # merge_action_sequence[:, 19] = 1
                if NOSUM:
                    new_control_sequence = build_robot_target_control_sequence_nosum(
                        merge_action_sequence, self.target_control_current
                    )
                else:
                    # TODO delete later
                    new_control_sequence = build_robot_target_control_sequence(
                        merge_action_sequence, self.target_control_current
                    )

                # 从 control_queue 中取出当前尚未发送的控制序列快照
                pending_controls = self.shared_data.get_pending_controls_array()
                if pending_controls.size > 0:
                    earliest = pending_controls[0]
                    # 左右手一起算最近点（双手 8:24 联合距离）
                    hand_dists = np.linalg.norm(new_control_sequence[:, 8:24] - earliest[8:24], axis=1)
                    start_idx = int(np.argmin(hand_dists))
                    # 使用该点的后一帧作为起点（注意边界）
                    if start_idx < new_control_sequence.shape[0] - 1:
                        start_idx += 1
                    new_control_sequence_to_send = new_control_sequence[start_idx:, :].copy()
                else:
                    start_idx = 0
                    new_control_sequence_to_send = new_control_sequence

                # 清空原队列，并从最近点开始把新预测写入队列
                self.shared_data.clear_control_queue()
                new_control_sequence_to_send[:, 4] = FIXED_BODY_WAIST_HEIGHT
                new_control_sequence_to_send[:, 5] = FIXED_BODY_WAIST_ROLL
                new_control_sequence_to_send[:, 6] = FIXED_BODY_HEAD_RX
                new_control_sequence_to_send[:, 7] = FIXED_BODY_HEAD_RZ
                self.send_control_sequence(new_control_sequence_to_send, start_idx=start_idx)

                # 记录用于后处理 / 可视化
                self.target_control_sequence = new_control_sequence
                self.target_control_sequence_saved.append(new_control_sequence)
                self.control_sequence_saved.append(new_control_sequence)
                logger.info(f"target_control_sequence: {new_control_sequence[:, 8]}")

                # 更新夹爪状态
                self.right_gripper = merge_action_sequence[-1][15]
                self.left_gripper = merge_action_sequence[-1][23]

                # 记录 old/new/merged 序列
                self.trajectory_recorder.record_sequence_pair(
                    old_seq=old_action_sequence,
                    new_seq=new_action_sequence,
                    merged_seq=merge_action_sequence,
                    step=self.current_step
                )

                # 记录 target_control_sequence 轨迹
                self.trajectory_recorder.record_target_sequence(
                    control_seq=self.target_control_sequence,
                    step=self.current_step
                )

                # 本次结果已消费完，可以在下一轮再发新的 obs
                waiting_for_action = False
                first_prediction_received = True

            
            # print(end -loop_start)
            run_cnt += 1    
            # 检查运行时长（duration 单位：秒）
            if duration and self.current_step >= duration:
                break
            
            # 控制30Hz频率
            elapsed = time.time() - loop_start
            if elapsed < RECORD_INTERVAL:
                time.sleep(RECORD_INTERVAL - elapsed)
            else:
                logger.warning(f"主循环超时: {elapsed:.3f}s")

    def stop(self):
        skip_post = os.environ.get("EVAL_WEB_WORKER", "0").strip().lower() in ("1", "true", "yes")
        # 保存 target_control_sequence 到 CSV
        if not skip_post:
            if self.target_control_sequence_saved:
                arr = np.vstack(self.target_control_sequence_saved)
                csv_path = "target_control_sequence.csv"
                np.savetxt(csv_path, arr, delimiter=",", fmt="%.6e")
                logger.info(f"已保存 target_control_sequence 到 {csv_path}，形状 {arr.shape}")

            # 保存轨迹记录并生成可视化
            logger.info("保存轨迹记录并生成可视化...")
            self.trajectory_recorder.save_all_records()
            self.trajectory_recorder.plot_3d_trajectory()  # 生成3D轨迹总图
            self.trajectory_recorder.plot_sequence_comparison()  # 生成最新序列对比图

        """停止所有线程并清理资源"""
        logger.info("停止测试器...")
        self.shared_data.stop()
        
        # 停止录制
        if self.shared_data.recording:
            self.stop_recording()
        
        # 停止线程
        for name, thread in self.threads.items():
            if name == "state":
                thread.stop()
            elif name == "control":
                thread.stop()
            thread.join(timeout=2.0)

        rcm = getattr(self, "_ros_camera_manager", None)
        if rcm is not None:
            try:
                rcm.disconnect()
            except Exception as e:
                logger.warning(f"ROS 相机断开异常: {e}")

        robot = getattr(self, "robot", None)
        if robot is not None:
            try:
                robot.close()
            except Exception as e:
                logger.warning(f"Robot 关闭异常: {e}")

        logger.info("测试器已停止")

# ===================== 使用示例 =====================
def demo():
    """演示如何使用RealEnvTester"""
    # 1. 创建测试器实例
    xrt.init()
    tester = RealEnvTester()
    try:        
        # # 4. 开始录制
        tester.start_recording()
        # # 5. 运行10秒（30Hz采集数据）
        tester.run(duration=DURATION_TIME)        
        # 6. 停止录制
        tester.stop_recording()
    finally:
        # 7. 停止测试器
        tester.stop()

if __name__ == "__main__":
    demo()