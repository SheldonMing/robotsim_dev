import numpy as np
import time
import zmq
import threading
import queue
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
from typing import Any, Dict, List, Optional, Tuple

import os
import logging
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
    format='%(asctime)s - %(name)s - %(levelname)s - %(thread)d-%(threadName)s - %(filename)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)

# ===================== 常量定义 =====================
# MinkIKKinematics 用：MuJoCo XML + URDF（mink 需要模型；与纯 MuJoCo 仿真场景 arm.xml 不是同一路径）
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
ROOT_DATA_DIR = "./real_data"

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
NOSUM = True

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


def _latest_obs_state(obs_state: np.ndarray) -> np.ndarray:
    """n_obs>1 时取最后一帧状态，单帧输入则原样返回。"""
    obs_state = np.asarray(obs_state)
    return obs_state[-1] if obs_state.ndim >= 2 else obs_state


# 模型观测窗口长度：一次送入 n_obs 帧
N_OBS = 1  # 可按需修改，表示“前看的数量”

# test args
IS_TRAIN_DATA = False
IS_6D_POSE = True
# IS_TRAIN_DATA=1 时子采样：每 EVAL_TIME 帧取 1 帧写入 train_data
EVAL_TIME = 1

DATA_PATH = "/home/nvidia/Documents/ZED/sim/real_robot_data/pick_sofa_32"


# ===================== 导入依赖模块 =====================
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.model_cli_v2 import ModelMonitor

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import *

from robot.robot import Robot, RobotType
from utils.action_delta import (
    apply_arm_action_to_state,
    build_robot_target_control_sequence,
    build_robot_target_control_sequence_nosum,
    compute_action,
    compute_action_6d,
    apply_action_to_state,
    rot6d2origin,
    origin2rot6d,
    rot6d2origin_batch,
)
from utils.recording_utils import (
    init_data_saver as init_common_data_saver,
    save_episode_frames,
    build_frame_data_from_ros_images,
)
from teleop.recording_pool import submit_save_process
from config.constants import (
    ROBOT_ADDR,
    ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
    ROBOT_CONTROL_SERVER_ADDR,
    ROBOT_CONTROL_SIM_ADDR,
    ROBOT_STATE_TRANSPORT,
    ROBOT_TYPE,
)

# ===================== 线程安全的数据共享类 =====================
class SharedData:
    """线程安全的数据共享容器，用于各线程间数据交换"""
    def __init__(self):
        # 状态数据
        self.state_data = {
            "arm_state": np.zeros(24),
        }
        # 控制指令队列（sequence指令）
        self.control_queue = queue.Queue(maxsize=1000)
        # 记录每条控制所属的“当前预测序列中的第几帧”索引
        self.control_index_queue = queue.Queue(maxsize=1000)
        # 控制状态（录制/观测里的 action 由 _step 内 compute_action_6d 现算，不存 current_action）
        self.control_state = {
            "current_control": np.zeros(24),
            "current_index": -1,  # 当前下发控制在该次预测序列中的帧索引
        }
        # 运行控制
        self.running = True
        self.recording = False
        # 锁
        self.state_lock = threading.Lock()
        self.control_lock = threading.Lock()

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
            "current_control": np.zeros(24),
            "current_index": -1,  # 当前下发控制在该次预测序列中的帧索引
        }
        # 状态数据
        self.state_data = {
            "arm_state": np.zeros(24),
        }
        
    def stop(self):
        """停止所有线程"""
        self.running = False
        self.recording = False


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
    def __init__(self, shared_data: SharedData, robot: Robot):
        super().__init__(daemon=True)
        self.shared_data = shared_data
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
            dataset_path = "/opt/project/ai/datasets/paomo_test040401_data"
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
        if self.init_control_status is None:
            return
        self.robot.send_control_dict(
            {
                "command": "together",
                "data": self.init_control_status.tolist(),
                "grab": 1,
                "timestamp": time.time(),
            }
        )
        # 下次 body_ctl 的 pre_control 与 together 同步，避免跨轮残留引入瞬态抖动
        self.pre_control = np.asarray(self.init_control_status, dtype=np.float64).copy()
    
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
                    current_control = control_cmd

                    # 更新共享状态
                    self.shared_data.update_control_state({
                        "current_control": current_control,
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
    - 状态/控制：独立线程；按 RECORD_INTERVAL 整合数据并写入 frames
    - 支持发送 control 指令序列
    """
    def __init__(self):
        self.shared_data = SharedData()
        self.target_control_sequence_saved: List[np.ndarray] = []
        self.task_name = "task_grab"
        self.pause_flag = False

        self._init_robot_and_kinematics()
        self._init_ros_camera()
        self._init_train_data_optional()

        self.current_step = 0
        self.target_control_current = TARGET_CONTROL_CURRENT
        self.obs_history: List[Dict[str, Any]] = []

        self.data_saver = None
        self.dataset_save_path = None
        self._recording_task_id = 0
        self.model_monitor = ModelMonitor()
        self.model_monitor.start()

        self.frames: List[Dict[str, Any]] = []
        self.threads: Dict[str, threading.Thread] = {}
        self._init_threads()

    def _init_robot_and_kinematics(self) -> None:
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
        state_transport = os.environ.get("TELEOP_STATE_TRANSPORT", ROBOT_STATE_TRANSPORT).strip()
        state_host = os.environ.get("TELEOP_STATE_HOST", ROBOT_ADDR).strip()
        state_right_port = int(os.environ.get("TELEOP_STATE_RIGHT_PORT", "5555"))
        state_left_port = int(os.environ.get("TELEOP_STATE_LEFT_PORT", "5565"))
        robot_type_str = os.environ.get("TELEOP_ROBOT_TYPE", ROBOT_TYPE).strip()
        control_model = zmq.DEALER
        control_endpoint = ROBOT_CONTROL_SERVER_ADDR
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

    def _init_ros_camera(self) -> None:
        from teleop.ros_camera_manager import RosCameraManager

        self._ros_camera_manager = RosCameraManager(_eval_ros_camera_manager_config())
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

    def _init_train_data_optional(self) -> None:
        if not IS_TRAIN_DATA:
            return
        self.train_data: List[Dict[str, Any]] = []
        if LeRobotDataset is None:
            logger.warning("IS_TRAIN_DATA=1 但缺少 lerobot 依赖：train_data 将为空。")
            return
        self.dataset = LeRobotDataset(
            repo_id="replay", root=DATA_PATH, video_backend="pyav", episodes=[15]
        )
        n = min(DURATION_TIME, len(self.dataset))
        for i in tqdm(range(n)):
            if EVAL_TIME > 1 and i % EVAL_TIME != 0:
                continue
            temp = self.dataset[i]
            frame = {
                "observation.images.head_right": np.array(temp["observation.images.head_right"]),
                "observation.images.head_left": np.array(temp["observation.images.head_left"]),
                "observation.images.hand_right": np.array(temp["observation.images.hand_right"]),
                "observation.images.hand_left": np.array(temp["observation.images.hand_left"]),
                "observation.state": np.array(temp["observation.state"]),
                "control": np.array(temp["control"]),
                "idx": i,
                "task": "task_grab",
            }
            self.train_data.append(frame)

    def _init_data_saver(self):
        """初始化 data_saver（仅用于同步保存/兼容；进程保存方案会在 worker 内创建 DataSaver）。"""
        self.data_saver = init_common_data_saver(
            root_data_dir=ROOT_DATA_DIR,
            dataset_prefix="test_data",
        )
        self.dataset_save_path = self.data_saver.dataset_path

    def _init_threads(self):
        """初始化所有工作线程（相机在主循环 _step 中同步 get_images，与 test_teleop_robot 一致）"""
        # 状态接收线程（Robot.get_state）
        # TODO 改成机器人 Robot 获取 state
        self.threads["state"] = StateReceiverThread(self.shared_data, self.robot)

        # TODO 改成机器人 Robot send control， 频率对齐
        # 控制发送线程
        self.threads["control"] = ControlSenderThread(self.shared_data, self.robot)

        # 抓手监控线程（可选：监听 tcp://*:9966）
        # self.threads["gripper"] = GripperMonitorThread(self.shared_data, port=9966)
        
        # 启动所有线程
        for name, thread in self.threads.items():
            thread.start()
            logger.info(f"{name}线程已启动")
        
        # 等待线程初始化完成
        time.sleep(5)

    @staticmethod
    def _apply_fixed_body_dims_inplace(seq: np.ndarray) -> None:
        seq[:, 4] = FIXED_BODY_WAIST_HEIGHT
        seq[:, 5] = FIXED_BODY_WAIST_ROLL
        seq[:, 6] = FIXED_BODY_HEAD_RX
        seq[:, 7] = FIXED_BODY_HEAD_RZ

    def _slice_control_sequence_from_pending(
        self, new_control_sequence: np.ndarray
    ) -> Tuple[int, np.ndarray]:
        """结合队列中待发送首帧，裁剪新预测序列起点。"""
        pending = self.shared_data.get_pending_controls_array()
        if pending.size == 0:
            return 0, new_control_sequence
        earliest = pending[0]
        hand_dists = np.linalg.norm(new_control_sequence[:, 8:24] - earliest[8:24], axis=1)
        start_idx = int(np.argmin(hand_dists))
        if start_idx < new_control_sequence.shape[0] - 1:
            start_idx += 1
        return start_idx, new_control_sequence[start_idx:, :].copy()

    def _handle_new_model_action(self, action_data: Dict[str, Any], run_cnt: int) -> None:
        """将模型返回的 action 转为 control 序列并入队；更新 CSV 缓存。"""
        logger.warning(f"time: {time.time()}")
        logger.info(f"action step {run_cnt}")
        new_action_sequence = action_data["action"]
        if not isinstance(new_action_sequence, np.ndarray):
            new_action_sequence = np.array(new_action_sequence)
        # success_proba = action_data["success_proba"]
        # logger.info(f"current_step: {self.current_step} success_proba: {success_proba}")

        if IS_6D_POSE:
            new_action_sequence = rot6d2origin_batch(new_action_sequence)

        self.target_control_current = _latest_obs_state(self.eval_obs_state)
        if NOSUM:
            new_control_sequence = build_robot_target_control_sequence_nosum(
                new_action_sequence, self.target_control_current
            )
        else:
            new_control_sequence = build_robot_target_control_sequence(
                new_action_sequence, self.target_control_current
            )

        start_idx, to_send = self._slice_control_sequence_from_pending(new_control_sequence)
        self.shared_data.clear_control_queue()
        self._apply_fixed_body_dims_inplace(to_send)
        self.send_control_sequence(to_send, start_idx=start_idx)

        self.target_control_sequence_saved.append(new_control_sequence)
        # logger.info(f"target_control_sequence: {new_control_sequence[:, 8]}")

    def _sleep_record_interval(self, loop_start: float) -> None:
        elapsed = time.time() - loop_start
        if elapsed < RECORD_INTERVAL:
            time.sleep(RECORD_INTERVAL - elapsed)
        else:
            logger.warning(f"主循环超时: {elapsed:.3f}s")

    def _reset_model_monitor_state(self) -> None:
        """清空模型通信残留，避免第二轮读到上一轮动作。"""
        mm = self.model_monitor
        # 清空观测队列
        try:
            while not mm.obs_queue.empty():
                mm.obs_queue.get_nowait()
        except Exception:
            pass
        # 清空动作队列
        try:
            while not mm.action_queue.empty():
                mm.action_queue.get_nowait()
        except Exception:
            pass
        # 重置模型内部状态（若后端支持）
        try:
            mm.reset()
        except Exception as e:
            logger.warning(f"ModelMonitor.reset 失败: {e}")

    def send_control_sequence(self, sequence: Any, start_idx: int = 0) -> None:
        """
        将控制序列写入 SharedData 队列。
        :param sequence: (N, D) 或可转为该形状的数组，每行一条 body_ctl 控制向量
        :param start_idx: 本批控制在「本次预测序列」中的起始帧索引
        """
        logger.info(f"发送控制序列，共{len(sequence)}条指令")
        # 为该批控制生成在“本次预测序列”中的帧索引
        N = len(sequence)
        indices = np.arange(start_idx, start_idx + N, dtype=int)
        self.shared_data.add_control_sequence(sequence, indices=indices)

    def _build_live_model_frame(self, record_frame: Dict[str, Any], state_data: Dict[str, Any]) -> Dict[str, Any]:
        """由 record_frame + 当前状态构造发往模型的 observation（含 N_OBS 堆叠）。"""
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
            "observation.state": np.array(state_data["arm_state"], dtype=np.float32),
        }
        self.obs_history.append(single_obs)
        if len(self.obs_history) > N_OBS:
            self.obs_history.pop(0)
        history = list(self.obs_history)
        while len(history) < N_OBS:
            history.insert(0, history[0])

        def stack_key(key: str) -> np.ndarray:
            if N_OBS == 1:
                return np.asarray(history[-1][key], dtype=np.float32)
            return np.stack([h[key] for h in history], axis=0).astype(np.float32)

        return {
            "observation.images.head_right": stack_key("observation.images.head_right"),
            "observation.images.head_left": stack_key("observation.images.head_left"),
            "observation.images.hand_right": stack_key("observation.images.hand_right"),
            "observation.images.hand_left": stack_key("observation.images.hand_left"),
            "observation.state": stack_key("observation.state"),
            "idx": self.current_step,
            "task": self.task_name,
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

        # 2. 模型观测：与录制同源——由 build_frame_data_from_ros_images 得到 uint8 RGB，再转 CHW float。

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
        if not IS_TRAIN_DATA:
            frame = self._build_live_model_frame(record_frame, state_data)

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
        return frame
    
    def disable_recording(self):
        """Disable recording"""
        self.shared_data.recording = False
        self.frames = []
        
    def start_recording(self):
        """开始录制数据"""
        if self.data_saver is None:
            self._init_data_saver()
        self.shared_data.recording = True
        self.frames = []
        logger.info("开始录制数据")

    def stop_recording(self):
        """停止录制；若有帧则提交后台保存，主线程立即返回以便继续预测。"""
        self.shared_data.recording = False
        n = len(self.frames)
        logger.info("停止录制，共采集 %d 帧数据", n)

        if self.data_saver is None:
            logger.error("data_saver 未初始化，跳过保存。")
            self.frames = []
            return

        if self.frames:
            job_id = submit_save_process(
                self.frames,
                self._recording_task_id,
                root_data_dir=ROOT_DATA_DIR,
                dataset_prefix="test_data",
                mark_last_success=False,
            )
            self._recording_task_id += 1
            logger.info("已启动保存进程 job_id=%s（主循环不等待）", job_id)
        self.frames = []

    def clear_infer_state(self):
        """clear infer state"""
        logger.info("Clearing infer state...")
        # 必须先清空控制队列，阻止 ControlSenderThread 继续下发残留指令
        self.shared_data.clear_control_queue()
        self._reset_model_monitor_state()
        self.robot.reset()
        
        
    def reset_status(self):
        """reset status"""
        logger.info("Resetting status...")
        # 若上轮仍在录制，先收口，避免切轮时丢帧或状态串扰
        if self.shared_data.recording:
            try:
                self.stop_recording()
            except Exception as e:
                logger.warning(f"reset_status 里 stop_recording 异常: {e}")

        self.current_step = 0
        self.target_control_current = TARGET_CONTROL_CURRENT
        self.obs_history = []
        self.frames = []
        # 每轮测试默认独立累计，避免 stop() 导出 CSV 时跨轮拼接
        self.target_control_sequence_saved = []
        self._reset_model_monitor_state()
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
        self.target_control_current = None
        waiting_for_action = False
        first_prediction_received = False
        run_cnt = 1
        self.pause_flag = False
        self.first_grip_flag = True

        pause_requests_event = pause_requests_event or threading.Event()
        stop_prediction_event = stop_prediction_event or threading.Event()
        start_recording_event = start_recording_event or threading.Event()
        recording_started = False

        while self.shared_data.running:
            loop_start = time.time()
            if start_recording_event.is_set() and not recording_started:
                self.start_recording()
                recording_started = True
            if xrt.get_Y_button():
                self.pause_flag = True
            # 非介入模式下，按 X 结束预测循环，交给外层执行保存流程
            if (not self.pause_flag) and xrt.get_X_button():
                logger.info("检测到 X 键，结束预测并准备保存数据")
                break
            
            # 执行步进
            frame = self._step()
            # logger.info(f"current_step: {self.current_step} observation.state: {frame['observation.state']}")
            if self.target_control_current is None:
                self.target_control_current = _latest_obs_state(frame["observation.state"]).copy()
            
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
                        self.base_target_state_current = _latest_obs_state(base_state)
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

                self._sleep_record_interval(loop_start)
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
                    # logger.info(f"eval_obs_state: {self.eval_obs_state}")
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
                self._handle_new_model_action(action_data, run_cnt)
                waiting_for_action = False
                first_prediction_received = True

            run_cnt += 1
            if duration and self.current_step >= duration:
                break

            self._sleep_record_interval(loop_start)

    def stop(self):
        skip_post = os.environ.get("EVAL_WEB_WORKER", "0").strip().lower() in ("1", "true", "yes")
        # 保存 target_control_sequence 到 CSV
        if not skip_post:
            if self.target_control_sequence_saved:
                arr = np.vstack(self.target_control_sequence_saved)
                csv_path = "target_control_sequence.csv"
                np.savetxt(csv_path, arr, delimiter=",", fmt="%.6e")
                logger.info(f"已保存 target_control_sequence 到 {csv_path}，形状 {arr.shape}")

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