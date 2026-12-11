import mujoco
import mujoco.viewer
import numpy as np
import time
import zmq
import sys
import os
import csv
import json
import lerobot
import cv2
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
from datetime import datetime
import queue
import threading
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *
from utils.xr_rel import *
from utils.data_saver import *

# ===================== 常量定义（提取到顶部，便于维护） =====================
# 路径配置
XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"
URDF_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"
SIM_XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
ROOT_DATA_DIR = "./real_data"

# 网络配置
ZMQ_CONTROL_PORT = 8848
ZMQ_STATE_PORT = 5555
ZMQ_ACTION_PORT = 5558
BASE_ZMQ_PORT = 4081
SEND_FPS = 30  # 相机发送帧率
ZMQ_TIMEOUT = 5000  # 5秒超时

# 控制参数
CONTROL_FREQUENCY = 50  # 20Hz -> 50Hz (0.02s)
SIM_LOOP_INTERVAL = 1/30  # 30Hz for simulation
IK_POSITION_COST = 0.5
IK_ORIENTATION_COST = 0.1
IK_LM_DAMPING = 0.5
TRACKER_ALPHA = 1.0

# 坐标系变换矩阵（提前定义，避免重复创建）
R_CHANGE = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
R_CHANGE2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])

# 特征配置
# ARM_FEATURES = [
#     "observation.images.image_color",
#     "observation.images.image_depth",
#     "observation.images.wrist_image_color",
#     "observation.images.wrist_image_depth",
#     "observation.state",
#     "action",
#     "control",
#     "task"
# ]

# ===================== 路径处理 =====================
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.data_saver import *
from realsense_multi import (
    list_realsense_devices,
    realsense_send_loop,
    MultiRealsenseSubscriber
)
from utils.action_delta import compute_arm_action

# ===================== 日志配置（补充缺失的logger） =====================
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===================== 工具函数 =====================
def transform_coordinate(pos_rel: np.ndarray, quat_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    统一的坐标系变换函数，避免重复代码
    :param pos_rel: 相对位置 [x,y,z]
    :param quat_rel: 相对四元数 [x,y,z,w]
    :return: 变换后的位置和旋转矩阵
    """
    # 位置变换
    pos_rel_transformed = R_CHANGE @ pos_rel
    
    # 旋转变换
    rot_rel_src = R.from_quat(quat_rel).as_matrix()
    rot_rel_tgt = R_CHANGE @ rot_rel_src @ R_CHANGE.T
    rot_rel_tgt = R_CHANGE2 @ rot_rel_tgt @ R_CHANGE2.T
    
    return pos_rel_transformed, rot_rel_tgt

def quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """
    将 [x,y,z,w] 四元数转换为 [w,x,y,z] 格式
    """
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

def create_control_message(new_pos: np.ndarray, target_quat: np.ndarray, 
                          right_trigger: float, right_grip: float) -> dict:
    """
    封装控制消息创建逻辑
    """
    return {
        'command': 'pose',
        'pose_xyz': new_pos.tolist() if isinstance(new_pos, np.ndarray) else list(new_pos),
        'pose_quat': target_quat.tolist() if isinstance(target_quat, np.ndarray) else list(target_quat),
        'gripper': right_trigger,
        'grab': right_grip,
        'timestamp': time.time(),
    }

# ===================== 类定义优化 =====================
class StateReceiver:
    """状态接收者类 - 优化版"""
    def __init__(self, addr: str):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.connect(addr)
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.setsockopt(zmq.CONFLATE, 1)  # 只保留最新消息
        self.running = True
        self._lock = threading.Lock()
        self._latest = None
        
        # 启动接收线程
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        """内部循环 - 增加异常处理"""
        while self.running:
            try:
                msg = self.sock.recv(zmq.NOBLOCK)  # 非阻塞接收
                data = json.loads(msg.decode("utf-8"))
                with self._lock:
                    self._latest = data
            except zmq.Again:
                # 无消息时短暂休眠，减少CPU占用
                time.sleep(0.001)
            except json.JSONDecodeError as e:
                logger.error(f"状态消息解析失败: {e}")
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"状态接收异常: {e}")
                time.sleep(0.001)

    def get_latest(self) -> dict | None:
        """获取最新状态 - 增加空值保护"""
        with self._lock:
            return self._latest.copy() if self._latest else None

    def stop(self):
        """优雅停止 - 确保资源释放"""
        self.running = False
        self.thread.join(timeout=1.0)  # 超时保护
        self.sock.close()
        self.ctx.term()
        logger.info("StateReceiver已停止")

class TeleopControlThread(threading.Thread):
    """遥操作控制线程 - 优化版"""
    def __init__(self, stop_event: threading.Event, kinematics: MinkIKKinematics,
                 safe_pos: np.ndarray, safe_rot: np.ndarray):
        super().__init__(daemon=True)
        self.stop_event = stop_event
        self.kinematics = kinematics
        self.safe_pos = safe_pos
        self.safe_rot = safe_rot
        
        # 初始化跟踪器
        self.right_tracker = GripRelativeTracker(alpha=TRACKER_ALPHA)
        self.left_tracker = GripRelativeTracker(alpha=TRACKER_ALPHA)
        
        # 状态变量
        self.right_grip_flag = False
        self.right_state_pos = safe_pos
        self.right_state_rot = safe_rot

    def _init_zmq(self) -> zmq.Socket:
        """初始化ZMQ控制socket"""
        context = zmq.Context()
        control_socket = context.socket(zmq.PUB)
        control_socket.bind(f"tcp://0.0.0.0:{ZMQ_CONTROL_PORT}")
        return control_socket

    def run(self):
        logger.info("[Teleop] 控制线程已启动")
        
        # 初始化ZMQ
        control_socket = self._init_zmq()
        state_rx_t = StateReceiver(f"tcp://192.168.200.20:{ZMQ_STATE_PORT}")
        
        # 等待初始化完成
        time.sleep(3)
        
        # 发送开始命令
        self._send_start_command(control_socket)
        
        # 主控制循环
        try:
            self._main_control_loop(control_socket, state_rx_t)
        finally:
            control_socket.close()
            state_rx_t.stop()
            logger.info("[Teleop] 控制线程已停止")

    def _send_start_command(self, control_socket: zmq.Socket):
        """发送开始命令 - 封装逻辑"""
        try:
            start_message = {"command": "start"}
            control_socket.send_multipart([
                b"control",
                json.dumps(start_message).encode('utf-8')
            ], flags=zmq.NOBLOCK)
            logger.info("已发送开始命令")
        except Exception as e:
            logger.error(f"发送开始命令失败: {e}")

    def _main_control_loop(self, control_socket: zmq.Socket, state_rx_t: StateReceiver):
        """主控制循环 - 拆分逻辑，提高可读性"""
        while not self.stop_event.is_set():
            # 等待A按钮按下
            while not xrt.get_A_button():
                self._handle_idle_mode(control_socket)
                time.sleep(0.001)
            
            # 遥操作模式
            while True:
                if xrt.get_Y_button():
                    break
                
                loop_start = time.time()
                self._handle_teleop_mode(control_socket, state_rx_t)
                
                # 控制频率
                elapsed = time.time() - loop_start
                if elapsed < 1/CONTROL_FREQUENCY:
                    time.sleep(1/CONTROL_FREQUENCY - elapsed)
                else:
                    logger.warning(f"[Teleop] 循环超时: {elapsed:.3f}s")

    def _handle_idle_mode(self, control_socket: zmq.Socket):
        """处理空闲模式（未按下A按钮）"""
        # 获取手柄输入
        right_trigger = xrt.get_right_trigger()
        right_grip = xrt.get_right_grip()
        
        # 触发器值映射
        if right_trigger < 0.2:
            right_trigger = -0.5 + 2.5 * right_trigger
        else:
            right_trigger = 0.625 * right_trigger - 0.125
        
        # 正运动学计算
        right_arm_state = self.kinematics.forward_kinematics(np.zeros(6))
        right_arm_state_pos = right_arm_state[:3, 3]
        right_arm_state_rot = right_arm_state[:3, :3]
        right_arm_state_quat = R.from_matrix(right_arm_state_rot).as_quat()
        target_quat_wxyz = quat_xyzw_to_wxyz(right_arm_state_quat)
        
        # 更新状态
        self.right_state_pos = right_arm_state_pos
        self.right_state_rot = right_arm_state_rot
        
        # B按钮发送消息
        if xrt.get_B_button():
            message = create_control_message(
                right_arm_state_pos, target_quat_wxyz, right_trigger, right_grip
            )
            try:
                control_socket.send_multipart([
                    b"control",
                    json.dumps(message).encode()
                ], flags=zmq.NOBLOCK)
            except Exception as e:
                logger.error(f"发送空闲模式消息失败: {e}")

    def _handle_teleop_mode(self, control_socket: zmq.Socket, state_rx_t: StateReceiver):
        """处理遥操作模式（按下A按钮）"""
        # 获取手柄和追踪数据
        poses = xrt.get_body_joints_pose()
        right_hand = np.array(poses[23])
        right_grip = xrt.get_right_grip()
        right_trigger = xrt.get_right_trigger()
        
        # 触发器值映射
        if right_trigger < 0.2:
            right_trigger = -0.5 + 2.5 * right_trigger
        else:
            right_trigger = 0.625 * right_trigger - 0.125
        
        # 更新相对跟踪
        right_rel = self.right_tracker.update(right_hand, right_grip)
        pos_rel = np.array(right_rel[0:3])
        quat_rel = np.array(right_rel[3:7])
        
        # 坐标系变换
        pos_rel_transformed, rot_rel_tgt = transform_coordinate(pos_rel, quat_rel)
        
        # 更新抓取状态
        if right_grip >= 1:
            self.right_grip_flag = True
        if right_grip < 1 and self.right_grip_flag:
            self.right_grip_flag = False
            self.right_state_pos = self.right_state_pos + pos_rel_transformed
            self.right_state_rot = self.right_state_rot @ rot_rel_tgt
        
        # 计算新位姿
        new_rot = self.right_state_rot @ rot_rel_tgt
        new_pos = self.right_state_pos + pos_rel_transformed
        target_quat_xyzw = R.from_matrix(new_rot).as_quat()
        target_quat_wxyz = quat_xyzw_to_wxyz(target_quat_xyzw)
        
        # 获取最新机械臂状态（增加空值检查）
        latest_state = state_rx_t.get_latest()
        if latest_state:
            right_arm_state_all = latest_state.get('positions', np.zeros(6))
            self.kinematics.forward_kinematics(right_arm_state_all[:6])
        
        # 发送控制消息
        message = create_control_message(new_pos, target_quat_wxyz, right_trigger, right_grip)
        try:
            control_socket.send_multipart([
                b"control",
                json.dumps(message).encode()
            ], flags=zmq.NOBLOCK)
        except Exception as e:
            logger.error(f"发送遥操作消息失败: {e}")

# ===================== 主程序 =====================
def init_kinematics() -> tuple[MinkIKKinematics, np.ndarray, np.ndarray]:
    """初始化运动学求解器和安全位姿"""
    kinematics = MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        base_link="base_link",
        ee_link="link6",
        ee_site="attachment_site",
        position_cost=IK_POSITION_COST,
        orientation_cost=IK_ORIENTATION_COST,
        lm_damping=IK_LM_DAMPING,
    )
    test_joints = np.zeros(6)
    fk_matrix = kinematics.forward_kinematics(test_joints)
    safe_pos = fk_matrix[:3, 3]
    safe_rot = fk_matrix[:3, :3]
    return kinematics, safe_pos, safe_rot

def init_realsense_cameras() -> tuple[dict, list[threading.Thread], MultiRealsenseSubscriber]:
    """初始化多Realsense相机"""
    # 列出所有可用相机
    camera_serials = list_realsense_devices()
    if not camera_serials:
        logger.error("未检测到RealSense相机！")
        sys.exit(1)
    
    # 分配端口
    serial_port_map = {serial: BASE_ZMQ_PORT + idx for idx, serial in enumerate(camera_serials)}
    
    # 启动发送线程
    threads = []
    for serial, port in serial_port_map.items():
        t = threading.Thread(
            target=realsense_send_loop,
            args=(serial, port, SEND_FPS),
            daemon=True
        )
        t.start()
        threads.append(t)
    
    # 等待线程启动
    time.sleep(1)
    
    # 创建订阅者
    sub = MultiRealsenseSubscriber(serial_port_map)
    
    return serial_port_map, threads, sub

def init_zmq_sockets() -> tuple[zmq.Socket, zmq.Socket, StateReceiver]:
    """初始化ZMQ套接字"""
    # Action socket (REQ)
    context = zmq.Context()
    action_socket = context.socket(zmq.REQ)
    action_socket.connect(f"tcp://192.168.200.20:{ZMQ_ACTION_PORT}")
    action_socket.setsockopt(zmq.RCVTIMEO, ZMQ_TIMEOUT)
    
    # State socket (SUB)
    ctx = zmq.Context()
    state_socket = ctx.socket(zmq.SUB)
    state_socket.connect(f"tcp://192.168.200.20:{ZMQ_STATE_PORT}")
    state_socket.setsockopt_string(zmq.SUBSCRIBE, "")
    state_socket.setsockopt(zmq.RCVTIMEO, ZMQ_TIMEOUT)
    state_socket.setsockopt(zmq.CONFLATE, 1)
    
    # State receiver
    state_rx = StateReceiver(f"tcp://192.168.200.20:{ZMQ_STATE_PORT}")
    
    return action_socket, state_socket, state_rx

def send_start_command(action_socket: zmq.Socket):
    """发送开始命令并等待响应"""
    try:
        start_message = {"command": "start"}
        action_socket.send(json.dumps(start_message).encode('utf-8'))
        
        response = action_socket.recv()
        result = json.loads(response.decode('utf-8'))
        if result.get('status') == 'ok':
            logger.info("✓ 服务端已确认开始，开始发送遥操作点位...")
        else:
            logger.warning(f"开始命令确认失败: {result.get('message', 'unknown error')}")
    except zmq.Again:
        logger.error("接收开始响应超时")
    except json.JSONDecodeError as e:
        logger.error(f"开始响应解析错误: {e}")
    except Exception as e:
        logger.error(f"发送开始命令失败: {e}")

def main():
    """主函数"""
    # 初始化
    kinematics, safe_pos, safe_rot = init_kinematics()
    kinematics_thread, safe_pos, safe_rot = init_kinematics()
    action_socket, state_socket, state_rx = init_zmq_sockets()
    serial_port_map, camera_threads, sub = init_realsense_cameras()
    
    # 发送开始命令
    send_start_command(action_socket)
    
    # 初始化MuJoCo
    model = mujoco.MjModel.from_xml_path(SIM_XML_PATH)
    data = mujoco.MjData(model)
    data.qpos[0:6] = np.zeros(6)
    data.qvel[0:6] = np.zeros(6)
    mujoco.mj_step(model, data)
    
    # 初始化XR
    xrt.init()
    
    # 初始化数据保存器
    os.makedirs(ROOT_DATA_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_save_path = os.path.join(ROOT_DATA_DIR, f"data_{timestamp}")
    data_saver = DataSaver(dataset_path=dataset_save_path, features=ARM_FEATURES)
    
    # 启动遥操作线程
    stop_event = threading.Event()
    teleop_thread = TeleopControlThread(stop_event, kinematics_thread, safe_pos, safe_rot)
    teleop_thread.start()
    
    # 主循环
    frames = []
    pre_control = None
    start_time = None
    orbbec_color = orbbec_depth = realsense_color = realsense_depth = None
    
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while True:
                logger.info("🛑 准备开始遥操作采集,按A开始，按X退出")
                
                # 等待A按钮或X退出
                while not xrt.get_A_button():
                    if xrt.get_X_button():
                        logger.info("🛑 退出遥操作采集")
                        data_saver.finalize()
                        return
                
                # 采集循环
                while True:
                    loop_start = time.time()
                    
                    # Y按钮停止采集
                    if xrt.get_Y_button():
                        logger.info("🛑 停止遥操作采集,保存数据...")
                        # 保存数据
                        for frame in tqdm(frames, desc="处理帧数据"):
                            data_saver.add_frame(frame)
                        data_saver.save_episode()
                        frames = []
                        break
                    
                    # 获取相机数据
                    all_frames = sub.get_latest()
                    for serial, (color, depth) in all_frames.items():
                        port = serial_port_map[serial]
                        if port == 4081:
                            orbbec_color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                            orbbec_depth = depth
                        elif port == 4082:
                            realsense_color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                            realsense_depth = depth
                    
                    # 处理XR输入
                    poses = xrt.get_body_joints_pose()
                    right_hand = np.array(poses[23])
                    right_grip = xrt.get_right_grip()
                    right_trigger = xrt.get_right_trigger()
                    
                    # 触发器映射
                    if right_trigger < 0.2:
                        right_trigger = -0.5 + 2.5 * right_trigger
                    else:
                        right_trigger = 0.625 * right_trigger - 0.125
                    
                    # 相对跟踪更新
                    right_tracker = GripRelativeTracker(alpha=TRACKER_ALPHA)
                    right_rel = right_tracker.update(right_hand, right_grip)
                    pos_rel, quat_rel = np.array(right_rel[0:3]), np.array(right_rel[3:7])
                    
                    # 坐标系变换
                    pos_rel_transformed, rot_rel_tgt = transform_coordinate(pos_rel, quat_rel)
                    
                    # 计算新位姿
                    new_rot = safe_rot @ rot_rel_tgt
                    new_pos = safe_pos + pos_rel_transformed
                    target_quat_xyzw = R.from_matrix(new_rot).as_quat()
                    target_quat_wxyz = quat_xyzw_to_wxyz(target_quat_xyzw)
                    
                    # IK求解
                    first_iks = kinematics.inverse_kinematics_from_xyz_wxyz(
                        new_pos, target_quat_wxyz,
                        filter_limits=False,
                        filter_ls=False,
                        debug=False,
                        init_joints=np.zeros(6),
                        dt=0.02,
                    )
                    
                    # 控制频率控制
                    if start_time:
                        elapsed = time.time() - start_time
                        if elapsed < SIM_LOOP_INTERVAL:
                            time.sleep(SIM_LOOP_INTERVAL - elapsed)
                    start_time = time.time()
                    
                    # 创建控制消息
                    message = create_control_message(new_pos, target_quat_wxyz, right_trigger, right_grip)
                    
                    # 构建状态数据
                    arm_state = np.zeros(16)
                    control = np.zeros(16)
                    control[3] = control[11] = 1.0
                    arm_state[3] = arm_state[11] = 1.0
                    
                    # 获取机械臂状态
                    latest_state = state_rx.get_latest()
                    if latest_state:
                        right_arm_state_all = latest_state.get('positions', np.zeros(6))
                        right_arm_state = kinematics.forward_kinematics(right_arm_state_all[:6])
                        arm_state[0:3] = right_arm_state[:3, 3]
                        arm_state_quat = R.from_matrix(right_arm_state[:3, :3]).as_quat()
                        arm_state[3:7] = quat_xyzw_to_wxyz(arm_state_quat)
                    
                    # 计算动作
                    if pre_control is None:
                        pre_control = control.copy()
                    control[0:3] = new_pos
                    control[3:7] = target_quat_wxyz
                    control[7] = right_trigger
                    action = compute_arm_action(control, pre_control)
                    pre_control = control.copy()
                    
                    # 收集帧数据（增加空值检查）
                    if all(v is not None for v in [orbbec_color, orbbec_depth, realsense_color, realsense_depth]):
                        frames.append({
                            "observation.images.image_color": orbbec_color,
                            "observation.images.image_depth": orbbec_depth,
                            "observation.images.wrist_image_color": realsense_color,
                            "observation.images.wrist_image_depth": realsense_depth,
                            "observation.state": arm_state,
                            "action": action,
                            "control": control,
                            "task": "task_grab"
                        })
                    
                    # 控制循环频率
                    elapsed = time.time() - loop_start
                    if elapsed < 1/CONTROL_FREQUENCY:
                        time.sleep(1/CONTROL_FREQUENCY - elapsed)
    
    finally:
        # 优雅退出
        stop_event.set()
        teleop_thread.join(timeout=2.0)
        state_rx.stop()
        data_saver.finalize()
        logger.info("程序已优雅退出")

if __name__ == "__main__":
    main()
