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
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import *
from utils.xr_rel import *
from utils.data_saver import *
# from utils.realsense import *
# from utils.orbbec import *
# from test_orbbec2 import *
# from test_realsense2 import *
from realsense_multi import *
from utils.action_delta import compute_arm_action
from datetime import datetime
import queue
import threading

class StateReceiver:
    def __init__(self, addr):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.connect(addr)
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.setsockopt(zmq.CONFLATE, 1)   # ⭐ 只保留最新
        self.running = True

        self._lock = threading.Lock()
        self._latest = None

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                msg = self.sock.recv()
                data = json.loads(msg.decode("utf-8"))
                with self._lock:
                    self._latest = data
            except Exception as e:
                time.sleep(0.001)

    def get_latest(self):
        with self._lock:
            return self._latest

    def stop(self):
        self.running = False
        self.thread.join()
        self.sock.close()
        self.ctx.term()

class TeleopControlThread(threading.Thread):
    def __init__(self, stop_event):
        super().__init__(daemon=True)
        self.stop_event = stop_event
        self.start_time = None

    def run(self):
        print("[Teleop] control thread started")

        right_grip_flag = False
        right_state_pos = SAFE_POS
        right_state_rot = SAFE_ROT
        context = zmq.Context()
        control_socket = context.socket(zmq.PUB)
        control_socket.bind("tcp://0.0.0.0:8848")
        state_rx_t = StateReceiver("tcp://192.168.200.20:5555")

        kinematics_t = MinkIKKinematics(
            urdf_path=urdf_path,
            xml_path=xml_path,
            base_link="base_link",
            ee_link="link6",
            ee_site="attachment_site",
            position_cost = 0.5,
            orientation_cost = 0.1,
            lm_damping = 0.5,
        )
        time.sleep(3)
        try:
            # 发送开始标识
            start_message = {"command": "start"}
            # control_socket.send(json.dumps(start_message).encode('utf-8'))
            control_socket.send_multipart([
                    b"control",
                    json.dumps(start_message).encode('utf-8')
                ], flags=zmq.NOBLOCK)
        except Exception as e:
            logger.error(f"发送开始命令失败: {e}")
        print("start pub")
        while not self.stop_event.is_set():
            while (not xrt.get_A_button()):
                right_trigger = xrt.get_right_trigger()
                left_trigger  = xrt.get_left_trigger()

                right_grip = xrt.get_right_grip()
                left_grip  = xrt.get_left_grip()

                if right_trigger < 0.2:
                    right_trigger = -0.5 + 2.5 * right_trigger
                else:
                    right_trigger = 0.625 * right_trigger - 0.125
                right_arm_state = kinematics_t.forward_kinematics(np.zeros(6))
                right_arm_state_pos = right_arm_state[:3, 3]
                right_arm_state_rot = right_arm_state[:3, :3]
                right_arm_state_quat = R.from_matrix(right_arm_state_rot).as_quat()
                target_quat_wxyz = np.array([
                    right_arm_state_quat[3],
                    right_arm_state_quat[0],
                    right_arm_state_quat[1],
                    right_arm_state_quat[2]
                ])

                message = {
                    'command': 'pose',
                    'pose_xyz': right_arm_state_pos.tolist(),
                    'pose_quat': target_quat_wxyz.tolist(),
                    'gripper': right_trigger,
                    'grab': right_grip,
                    'timestamp': time.time(),
                }       
                right_state_pos = right_arm_state_pos
                right_state_rot = right_arm_state_rot
                if xrt.get_B_button():
                    start = time.time()
                    control_socket.send_multipart([
                            b"control",
                            json.dumps(message).encode()
                        ], flags=zmq.NOBLOCK)
                time.sleep(0.001)
            while True:
                if xrt.get_Y_button():
                    break
                loop_start = time.time()

                poses = xrt.get_body_joints_pose()

                right_hand = np.array(poses[23])
                left_hand  = np.array(poses[22])

                right_grip = xrt.get_right_grip()
                left_grip  = xrt.get_left_grip()

                right_trigger = xrt.get_right_trigger()
                left_trigger  = xrt.get_left_trigger()

                if right_trigger < 0.2:
                    right_trigger = -0.5 + 2.5 * right_trigger
                else:
                    right_trigger = 0.625 * right_trigger - 0.125

                right_rel = right_tracker.update(right_hand, right_grip)
                left_rel  = left_tracker.update(left_hand, left_grip)

                # ---- 抓取状态逻辑 ----
                if right_grip >= 1:
                    right_grip_flag = True
                if right_grip < 1 and right_grip_flag:
                    right_grip_flag = False

                    right_state_pos = new_pos
                    right_state_rot = new_rot

                # ---- 相对位姿 ----
                pos_rel  = np.array(right_rel[0:3])
                quat_rel = np.array(right_rel[3:7])

                R_change = np.array([[0,0,1],[1,0,0],[0,1,0]])
                R_change2 = np.array([[0,1,0],[1,0,0],[0,0,1]])

                pos_rel = R_change @ pos_rel

                rot_rel_src = R.from_quat(quat_rel).as_matrix()
                rot_rel_tgt = R_change @ rot_rel_src @ R_change.T
                rot_rel_tgt = R_change2 @ rot_rel_tgt @ R_change2.T

                new_rot = right_state_rot @ rot_rel_tgt
                new_pos = right_state_pos + pos_rel

                target_quat_xyzw = R.from_matrix(new_rot).as_quat()
                target_quat_wxyz = np.array([
                    target_quat_xyzw[3],
                    target_quat_xyzw[0],
                    target_quat_xyzw[1],
                    target_quat_xyzw[2]
                ])

                right_arm_state_all = state_rx_t.get_latest()['positions']

                right_arm_state = kinematics_t.forward_kinematics(right_arm_state_all[:6])
                right_arm_state_pos = right_arm_state[:3, 3]
                right_arm_state_rot = right_arm_state[:3, :3]
                right_arm_state_quat = R.from_matrix(right_arm_state_rot).as_quat()

                message = {
                    'command': 'pose',
                    'pose_xyz': new_pos.tolist(),
                    'pose_quat': target_quat_wxyz.tolist(),
                    'gripper': right_trigger,
                    'grab': right_grip,
                    'timestamp': time.time(),
                }       

                start = time.time()
                control_socket.send_multipart([
                        b"control",
                        json.dumps(message).encode()
                    ], flags=zmq.NOBLOCK)
                end = time.time()
                # print("ddddd",end - start)
                # print("send message")
                # action_socket.send(json.dumps(message).encode('utf-8'))
                # reply = json.loads(action_socket.recv().decode('utf-8'))

                # ================= 控制频率（20Hz） =================
                elapsed = time.time() - loop_start
                if elapsed < 0.02:
                    time.sleep(0.02 - elapsed)
                else:
                    print("control freqeuncy invalid")
                # else:
                #     print("[Teleop] loop overrun:", elapsed)

        print("[Teleop] control thread stopped")

context = zmq.Context()
action_socket = context.socket(zmq.REQ)

# 绑定本机端口（所有局域网设备都能连）
# action_socket.connect("tcp://127.0.0.1:5558")
action_socket.connect("tcp://192.168.200.20:5558")
action_socket.setsockopt(zmq.RCVTIMEO, 5000)  # 1秒超时

ctx = zmq.Context()
state_socket = ctx.socket(zmq.SUB)
state_socket.connect("tcp://192.168.200.20:5555")
state_socket.setsockopt_string(zmq.SUBSCRIBE, "")
state_socket.setsockopt(zmq.RCVTIMEO, 5000)  # 1秒超时
state_socket.setsockopt(zmq.CONFLATE, 1)  # 1秒超时

state_rx = StateReceiver("tcp://192.168.200.20:5555")

try:
    # 发送开始标识
    start_message = {"command": "start"}
    action_socket.send(json.dumps(start_message).encode('utf-8'))
    try:
        response = action_socket.recv()
        result = json.loads(response.decode('utf-8'))
        if result.get('status') == 'ok':
            logger.info("✓ 服务端已确认开始，开始发送遥操作点位...")
        else:
            logger.warning(f"开始命令确认失败: {result.get('message', 'unknown error')}")
    except zmq.Again:
        logger.error(f"接收开始响应超时")
    except json.JSONDecodeError as e:
        logger.error(f"开始响应解析错误: {e}")
except Exception as e:
    logger.error(f"发送开始命令失败: {e}")

xml_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/nscene.xml"  # 替换为实际路径
urdf_path = "/home/nvidia/Documents/ZED/sim/assets/arm_mink/arm.urdf"  # 替换为实际路径
kinematics = MinkIKKinematics(
    urdf_path=urdf_path,
    xml_path=xml_path,
    base_link="base_link",
    ee_link="link6",
    ee_site="attachment_site",
    position_cost = 0.5,
    orientation_cost = 0.1,
    lm_damping = 0.5,
)
test_joints = np.zeros(6)
fk_matrix = kinematics.forward_kinematics(test_joints)
SAFE_POS = fk_matrix[:3, 3]
SAFE_ROT = fk_matrix[:3, :3]
right_state_pos = SAFE_POS
right_state_rot = SAFE_ROT
safe_point = fk_matrix
start_time = None

right_tracker = GripRelativeTracker(alpha=1)
left_tracker  = GripRelativeTracker(alpha=1)

# init cam server
# start_realsense_image_service()
# realsense_sub = RealsenseImagePairSubscriber()

# start_orbbec_image_service()
# orbbec_sub = OrbbecImagePairSubscriber()
# orbbec_stream_process = start_orbbec_service()
# orbbec_sub = OrbbecSubscriber()

# realsense_stream_process = threading.Thread(target=realsense_send_loop, daemon=True)
# realsense_stream_process.start()
# realsense_sub = RealsenseSubscriber()

# camera_monitor = CameraMonitor()
# camera_monitor.start()

# 1. 列出所有可用的RealSense相机
camera_serials = list_realsense_devices()
if not camera_serials:
    print("未检测到RealSense相机！")
    exit(1)

# 2. 为每个相机分配独立端口并创建映射关系
serial_port_map = {}
for idx, serial in enumerate(camera_serials):
    port = BASE_ZMQ_PORT + idx  # 基础端口递增：4081, 4082, 4083...
    serial_port_map[serial] = port

# 3. 为每个相机启动独立的发送线程（绑定对应端口）
threads = []
for serial, port in serial_port_map.items():
    t = threading.Thread(
        target=realsense_send_loop,
        args=(serial, port, SEND_FPS),
        daemon=True
    )
    t.start()
    threads.append(t)

# 等待所有发送线程启动完成
time.sleep(1)

sub = MultiRealsenseSubscriber(serial_port_map)
window_names = {}  # 缓存窗口名，避免重复创建

ROOT_DATA_DIR = "./real_data"  # 数据根目录（相对路径），也可设为绝对路径如 "/home/user/data"

# 2. 自动创建根目录（避免路径不存在报错）
os.makedirs(ROOT_DATA_DIR, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 年-月-日_时-分-秒
dataset_save_path = os.path.join(
    ROOT_DATA_DIR, 
    f"data_{timestamp}"  # 拼接时间戳，避免文件覆盖
)
data_saver = DataSaver(dataset_path=dataset_save_path, features=ARM_FEATURES)
frames = []

model = mujoco.MjModel.from_xml_path(
    "/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.xml"
)
data = mujoco.MjData(model)

action = np.zeros(6)
# action[4] = -1.05
data.qpos[0:6] = action
data.qvel[0:6] = np.zeros(6)
mujoco.mj_step(model, data)

xrt.init()

stop_event = threading.Event()

teleop_thread = TeleopControlThread(stop_event)
teleop_thread.start()

with mujoco.viewer.launch_passive(model, data) as viewer:
    while True:
        right_grip_flag = False
        left_grip_flag = False
        pre_control = None
        print("🛑 准备开始遥操作采集,按A开始，按X退出")
        while (not xrt.get_A_button()):
            # print(xrt.get_A_button())
            if xrt.get_X_button():
                print("🛑 退出遥操作采集")
                data_saver.finalize()
                
        while True:
            # xunhuan gripper 0.0 -> 1.0 -> 0.0
            start_c = time.time()
            if xrt.get_Y_button():
                print("🛑 停止遥操作采集,save episode")
                break
            
            # 获取所有相机的最新帧
            start = time.time()
            all_frames = sub.get_latest()
            end = time.time()
            # print(end -start)

            for serial, (color, depth) in all_frames.items():
                port = serial_port_map[serial]
                if port == 4081:
                    orbbec_color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                    orbbec_depth = depth
                elif port == 4082:
                    realsense_color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                    realsense_depth = depth
            #     if color is not None:
            #         color_win = f"Color - {serial} (Port:{port})"
            #         window_names[color_win] = True
            #         cv2.imshow(color_win, color)
                
            #     if depth is not None:
            #         depth_win = f"Depth - {serial} (Port:{port})"
            #         window_names[depth_win] = True
            #         cv2.imshow(depth_win, depth)
            # cv2.waitKey(1)
            end = time.time()
            # print(f"💡 接收图像耗时: {(end - start)*1000}")
            
            poses = xrt.get_body_joints_pose()

            right_hand = np.array(poses[23])  # (7,)
            left_hand  = np.array(poses[22])  # (7,)

            right_grip = xrt.get_right_grip()
            left_grip  = xrt.get_left_grip()

            right_trigger = xrt.get_right_trigger()
            left_trigger = xrt.get_left_trigger()

            if right_trigger < 0.2:
                right_trigger = -0.5 + 2.5 * right_trigger  # 放大抓取张开幅度
            else:
                right_trigger = 0.625 * right_trigger - 0.125  # 放大抓取闭合幅度

            right_rel = right_tracker.update(right_hand, right_grip)
            left_rel  = left_tracker.update(left_hand, left_grip)
            
            # sim
            if right_grip >= 1:
                right_grip_flag = True
            if right_grip < 1 and right_grip_flag:
                right_grip_flag = False
                right_state_matrix = kinematics.forward_kinematics(data.qpos[0:6])
                data.qvel = np.zeros(6)

                right_state_pos = right_arm_state_pos
                right_state_rot = right_arm_state_rot

                # print(right_state_pos)

            # 提取相对平移和旋转
            pos_rel = np.array(right_rel[0:3])  # 假设是 [x, y, z]
            quat_rel = np.array(right_rel[3:7])  # 假设是 [x, y, z, w]

            # 坐标系旋转矩阵
            R_change = np.array([
                [0, 0, 1],
                [1, 0, 0],
                [0, 1, 0]
            ])

            R_change2 = np.array([
                [0, 1, 0],
                [1, 0, 0],
                [0, 0, 1]
            ])

            # 转换平移
            pos_rel = R_change @ pos_rel

            # 转换旋转
            rot_rel_src = R.from_quat([quat_rel[0], quat_rel[1], quat_rel[2], quat_rel[3]]).as_matrix()
            rot_rel_tgt = R_change @ rot_rel_src @ R_change.T  # 坐标系变换
            rot_rel_tgt = R_change2 @ rot_rel_tgt @ R_change2.T
            quat_rel = R.from_matrix(rot_rel_tgt).as_quat()  # 返回 [x,y,z,w]

            # 旋转矩阵
            from scipy.spatial.transform import Rotation as R
            rot_rel = R.from_quat([quat_rel[0], quat_rel[1], quat_rel[2], quat_rel[3]]).as_matrix()  # 转 [x,y,z,w] -> rot

            # 累加旋转和平移
            new_rot = right_state_rot @ rot_rel_tgt
            new_pos = right_state_pos + pos_rel

            # 构造新的末端位姿 4x4
            T_target = np.eye(4)
            T_target[:3, :3] = new_rot
            T_target[:3, 3] = new_pos
            target_quat = R.from_matrix(new_rot).as_quat()  # [x,y,z,w]
            target_quat = np.array([target_quat[3], target_quat[0], target_quat[1], target_quat[2]])  # 转为 [w,x,y,z]
            first_iks = kinematics.inverse_kinematics_from_xyz_wxyz(
                new_pos,
                target_quat,
                filter_limits=False,
                filter_ls=False,
                debug=False,
                init_joints=np.zeros(6),  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
                dt=0.02,
            )

            # data.qpos = np.array(first_iks[0])
            # data.qvel = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            # mujoco.mj_step(model, data)
            # viewer.sync()

            if start_time is not None:
                end = time.time()
                if end - start_time <0.03333:
                    time.sleep(0.03333 - (end - start_time))
                else:
                    print('nononono')
            start_time = time.time()
            print(new_pos)
            message = {
                    'command': 'pose',
                    'pose_xyz': new_pos.tolist() if isinstance(new_pos, np.ndarray) else list(new_pos),
                    'pose_quat': target_quat.tolist() if isinstance(target_quat, np.ndarray) else list(target_quat),
                    'gripper': right_trigger,
                    "grab": right_grip,
                    'timestamp': time.time(),
                }
            end = time.time()

            arm_state = np.zeros(16)
            control = np.zeros(16)

            control[3] = control[11] = 1.0  # 初始化四元数为单位四元数
            arm_state[3] = arm_state[11] = 1.0

            # right_arm_state_msg = state_socket.recv()
            right_arm_state_all = state_rx.get_latest()['positions']

            right_arm_state = kinematics.forward_kinematics(right_arm_state_all[:6])
            right_arm_state_pos = right_arm_state[:3, 3]
            right_arm_state_rot = right_arm_state[:3, :3]
            right_arm_state_quat = R.from_matrix(right_arm_state_rot).as_quat()

            arm_state[0:3] = right_arm_state_pos
            arm_state[3:7] = np.array([right_arm_state_quat[3], right_arm_state_quat[0], right_arm_state_quat[1], right_arm_state_quat[2]])
            arm_state[7] = right_arm_state_all[6]
            gripper_state = 0
            # print("Gripper state:", right_arm_state_all)
            # gripper_state = (gripper_state - 0.12) / 0.8  # 归一化
            # # 0~1
            # arm_state[7] = gripper_state

            if pre_control is None:
                pre_control = control.copy()
            
            control[0:3] = new_pos
            control[3:7] = target_quat
            control[7] = right_trigger
            action = compute_arm_action(control, pre_control)
            pre_control = control.copy()
            frames.append({
                "observation.images.image_color": orbbec_color,  # eye_cam2
                "observation.images.image_depth": orbbec_depth,   # eye_cam1
                "observation.images.wrist_image_color": realsense_color,   # eye_cam1
                "observation.images.wrist_image_depth": realsense_depth,    # l_cam
                "observation.state": arm_state,  # placeholder
                "action": action,
                "control": control,
                "task": f"task_grab"
            })
            end_c = time.time()
            # print(end_c - start_c)
        for frame in tqdm(frames, desc="Processing Frames"):
            data_saver.add_frame(frame)
        frames = []
        data_saver.save_episode()