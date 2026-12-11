import mujoco
import numpy as np
import time
import zmq
import threading
import queue
import json
from scipy.spatial.transform import Rotation as R
import logging
import sys
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import MinkIKKinematics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ---------------- ZMQ 配置 ----------------
ZMQ_CONTROL_PORT = 8848
CONTROL_FREQUENCY = 30  # Hz
ZMQ_STATE_IP = "192.168.200.20"
ZMQ_STATE_PORT = 5555
ZMQ_TIMEOUT = 5000

# ---------------- IK 配置 ----------------
XML_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"
URDF_PATH = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"
IK_POSITION_COST = 0.5
IK_ORIENTATION_COST = 0.1
IK_LM_DAMPING = 0.5

# ---------------- 数据共享类 ----------------
class SharedData:
    """线程安全共享数据容器"""
    def __init__(self):
        self.state_data = {
            "arm_state": np.zeros(16),
            "latest_positions": np.zeros(6),
            "timestamp": 0.0
        }
        self.control_queue = queue.Queue(maxsize=1000)
        self.control_state = {
            "pre_control": np.zeros(16),
            "current_control": np.zeros(16),
            "current_action": np.zeros(16)
        }
        self.running = True
        self.state_lock = threading.Lock()
        self.control_lock = threading.Lock()

    # ---- 控制队列 ----
    def add_control_sequence(self, sequence):
        """sequence: List[Dict]"""
        for cmd in sequence:
            try:
                self.control_queue.put(cmd, timeout=0.1)
            except queue.Full:
                logger.warning("控制队列已满，丢弃指令")

    def get_next_control_cmd(self):
        try:
            return self.control_queue.get_nowait()
        except queue.Empty:
            return None

    # ---- 控制状态 ----
    def update_control_state(self, data):
        with self.control_lock:
            self.control_state.update(data)

    def get_control_state(self):
        with self.control_lock:
            return self.control_state.copy()

    # ---- 状态数据 ----
    def update_state_data(self, data):
        with self.state_lock:
            self.state_data.update(data)

    def get_state_data(self):
        with self.state_lock:
            return self.state_data.copy()

    # ---- 停止线程 ----
    def stop(self):
        self.running = False

# ---------------- 控制发送线程 ----------------
class ControlSenderThread(threading.Thread):
    """独立控制发送线程"""
    def __init__(self, shared_data: SharedData):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.bind(f"tcp://0.0.0.0:{ZMQ_CONTROL_PORT}")
        self.pre_control = np.zeros(16)
        self.pre_control[3] = self.pre_control[11] = 1.0  # 单位四元数

        # 初始化延迟
        time.sleep(0.5)
        try:
            # 开始标识
            self.sock.send_multipart([b"control", json.dumps({"command": "start"}).encode("utf-8")])
            self.sock.send_multipart([b"control", json.dumps({"command": "back_zero"}).encode("utf-8")])
            time.sleep(1)
        except:
            pass

    def run(self):
        logger.info("控制发送线程已启动")
        while self.shared_data.running:
            control_cmd = self.shared_data.get_next_control_cmd()
            if control_cmd is not None:
                try:
                    # 支持字典形式
                    message = {
                        'command': 'pose',
                        'pose_xyz': list(control_cmd['pose_xyz']),
                        'pose_quat': list(control_cmd['pose_quat']),
                        'gripper': float(control_cmd['gripper']),
                        'grab': 1,
                        'timestamp': time.time(),
                    }
                    self.sock.send_multipart([b"control", json.dumps(message).encode("utf-8")])

                    # 更新控制状态
                    current_control = np.zeros(16)
                    current_control[0:3] = control_cmd['pose_xyz']
                    current_control[3:7] = control_cmd['pose_quat']
                    current_control[7] = control_cmd['gripper']

                    self.shared_data.update_control_state({
                        "pre_control": self.pre_control,
                        "current_control": current_control,
                        "current_action": np.zeros(16)
                    })

                    self.pre_control = current_control.copy()
                except Exception as e:
                    logger.error(f"发送控制指令失败: {e}")

            time.sleep(1/CONTROL_FREQUENCY)

    def stop(self):
        self.sock.close()
        self.ctx.term()

# ---------------- 状态接收线程 ----------------
class StateReceiverThread(threading.Thread):
    """状态接收线程"""
    def __init__(self, shared_data: SharedData, kinematics: MinkIKKinematics):
        super().__init__(daemon=True)
        self.shared_data = shared_data
        self.kinematics = kinematics
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.connect(f"tcp://{ZMQ_STATE_IP}:{ZMQ_STATE_PORT}")
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.setsockopt(zmq.CONFLATE, 1)
        self.sock.setsockopt(zmq.RCVTIMEO, ZMQ_TIMEOUT)

    def run(self):
        logger.info("状态接收线程已启动")
        while self.shared_data.running:
            try:
                msg = self.sock.recv(zmq.NOBLOCK)
                state_msg = json.loads(msg.decode("utf-8"))

                latest_positions = np.array(state_msg.get("positions", np.zeros(6)))
                arm_state = np.zeros(16)
                arm_state[3] = arm_state[11] = 1.0

                # 正运动学计算
                arm_matrix = self.kinematics.forward_kinematics(latest_positions[:6])
                pos = arm_matrix[:3, 3]
                quat = R.from_matrix(arm_matrix[:3, :3]).as_quat()
                arm_state[0:3] = pos
                arm_state[3:7] = [quat[3], quat[0], quat[1], quat[2]]  # lib format
                arm_state[7] = latest_positions[6]

                self.shared_data.update_state_data({
                    "arm_state": arm_state,
                    "latest_positions": latest_positions,
                    "timestamp": time.time()
                })

            except zmq.Again:
                time.sleep(0.001)
            except Exception as e:
                logger.error(f"状态线程异常: {e}")
                time.sleep(0.01)

    def stop(self):
        self.sock.close()
        self.ctx.term()

# ---------------- 主函数 ----------------
if __name__ == "__main__":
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

    shared_data = SharedData()
    state_receiver = StateReceiverThread(shared_data, kinematics)
    control_sender = ControlSenderThread(shared_data)

    # 启动线程
    state_receiver.start()
    control_sender.start()
    
    states = []
    frames = []
    time.sleep(1)

    # ---------------- 单侧轨迹发送示例 ----------------
    try:
        TARGET_CONTROL_CURRENT = np.array([
            -1e-6, -0.38138, 0.45667, 0.7071, 0.7071, 0, 0,
            -0.5, 0, 0, 0, 1, 0, 0, 0, 0
        ])
        frame = TARGET_CONTROL_CURRENT
        for i in range(300):
            if i < 100:
                frame[0] += 0.001
            elif i < 200:
                frame[0] -= 0.001  # x方向递增示例

            # 构造字典
            frame_dict = {
                "pose_xyz": frame[:3].copy(),
                "pose_quat": frame[3:7],
                "gripper": frame[7]
            }

            # 添加到控制队列
            shared_data.add_control_sequence([frame_dict])
            frames.append(frame_dict.copy())
            # 获取当前状态
            state = shared_data.get_state_data()
            states.append(state)
            logger.info(f"当前target机械臂位置: {frame_dict['pose_xyz'][:3]}")
            logger.info(f"当前机械臂位置: {state['arm_state'][:3]}")
            time.sleep(0.03)
            
        # 将 frames 和 states 转成 numpy 数组
        control_xyz = np.array([f["pose_xyz"] for f in frames])
        state_xyz = np.array([s["arm_state"][:3] for s in states])

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 控制目标轨迹：红色虚线
        if len(control_xyz) > 0:
            ax.plot(control_xyz[:,0], control_xyz[:,1], control_xyz[:,2],
                    color='red', linestyle='--', linewidth=20, label='control target')

        # 机械臂状态轨迹：绿色实线
        if len(state_xyz) > 0:
            ax.plot(state_xyz[:,0], state_xyz[:,1], state_xyz[:,2],
                    color='green', linewidth=20, label='arm state')

        # 起点和终点标记
        if len(control_xyz) > 0:
            ax.scatter(*control_xyz[0], color='orange', s=600, label='start target')
            ax.scatter(*control_xyz[-1], color='red', s=600, label='end target')
        if len(state_xyz) > 0:
            ax.scatter(*state_xyz[0], color='cyan', s=600, label='start state')
            ax.scatter(*state_xyz[-1], color='green', s=600, label='end state')

        # 坐标轴和标题
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("3D Trajectory Visualization")
        ax.set_box_aspect([1,1,1])
        ax.legend()
        plt.show()

    except KeyboardInterrupt:
        logger.info("收到中断，停止所有线程")
        shared_data.stop()
        state_receiver.stop()
        control_sender.stop()
        state_receiver.join()
        control_sender.join()
        logger.info("程序退出")
