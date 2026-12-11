import time
import os 
import pickle
import sys
import uuid
import numpy as np
from pathlib import Path

# 自定义模块路径配置
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# print(ROOT_DIR)
sys.path.append(str(ROOT_DIR.parent))

from model.model_cli import ModelMonitor
from model.model_cli_v2 import ModelMonitor as ModelMonitorV2

from config.constants import (
    ROBOT_ADDR,
    ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
    ROBOT_CONTROL_SERVER_ADDR,
    ROBOT_STATE_TRANSPORT,
    ROBOT_TYPE,
    MODEL_IP,
    MODEL_OBS_PORT,
    MODEL_ACTION_PORT,
)


def test_model_infer():
    # model_monitor = ModelMonitor(MODEL_IP, MODEL_OBS_PORT, MODEL_ACTION_PORT)
    model_monitor = ModelMonitorV2()
    model_monitor.start()

    frame = {
        "observation.images.head_right": np.random.rand(1, 3, 256, 256).astype(np.float32),
        "observation.images.head_left": np.random.rand(1, 3, 256, 256).astype(np.float32),
        "observation.images.hand_right": np.random.rand(1, 3, 256, 256).astype(np.float32),
        "observation.images.hand_left": np.random.rand(1, 3, 256, 256).astype(np.float32),
        "observation.images.orbbec": np.random.rand(1, 3, 256, 256).astype(np.float32),
        "observation.state": np.random.rand(1, 28).astype(np.float32),
        "idx": 1,
        "task": "task_grab",
    }

    # 将 frame 序列化到文件，方便后续复现
    frame_dump_path = os.path.join(os.path.dirname(__file__), "test_frame.pkl")
    with open(frame_dump_path, "wb") as f:
        pickle.dump(frame, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Frame dumped to {frame_dump_path}")

    model_monitor.send_observation(frame)
    time.sleep(5)
    latest_action = model_monitor.get_latest_action()
    print(latest_action)

    # 将 action 结果序列化到文件，方便后续复现
    action_dump_path = os.path.join(os.path.dirname(__file__), f"test_action_{uuid.uuid4().hex[:8]}.pkl")
    with open(action_dump_path, "wb") as f:
        pickle.dump(latest_action, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Action dumped to {action_dump_path}")


def test_model_infer_from_pkl():
    """从 test_frame.pkl 加载数据，两次推理并比较 action 是否一致"""
    model_monitor = ModelMonitor(MODEL_IP, MODEL_OBS_PORT, MODEL_ACTION_PORT)
    model_monitor.start()
    
    model_monitor_v2 = ModelMonitorV2()
    model_monitor_v2.start()

    # 从 test_frame.pkl 加载数据
    frame_path = os.path.join(os.path.dirname(__file__), "test_frame.pkl")
    with open(frame_path, "rb") as f:
        frame = pickle.load(f)
    print(f"Frame loaded from {frame_path}")

    # 第一次推理
    model_monitor.send_observation(frame)
    time.sleep(5)
    action_1 = model_monitor.get_latest_action()
    print("Action 1:", action_1)

    # 第二次推理（相同输入）
    model_monitor_v2.send_observation(frame)
    time.sleep(5)
    action_2 = model_monitor_v2.get_latest_action()['action']
    print("Action 2:", action_2)

    # 判断两次 action 是否一致
    if action_1 is not None and action_2 is not None:
        arr_1 = np.asarray(action_1)
        arr_2 = np.asarray(action_2)
        is_equal = np.array_equal(arr_1, arr_2)
        print(f"\nTwo actions are {'EQUAL' if is_equal else 'NOT EQUAL'}")
        if not is_equal:
            diff = np.abs(arr_1 - arr_2)
            print(f"Max diff: {diff.max()}, Mean diff: {diff.mean()}")
    else:
        print(f"\nCannot compare: action_1 is {action_1}, action_2 is {action_2}")

    # 将两次 action 结果序列化到文件
    for i, action in enumerate([action_1, action_2], 1):
        action_dump_path = os.path.join(os.path.dirname(__file__), f"test_action_{uuid.uuid4().hex[:8]}.pkl")
        with open(action_dump_path, "wb") as f:
            pickle.dump(action, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Action {i} dumped to {action_dump_path}")


if __name__ == "__main__":
    test_model_infer()          # 随机数据推理
    # test_model_infer_from_pkl()   # 从 pkl 加载数据，校验 action 一致性
