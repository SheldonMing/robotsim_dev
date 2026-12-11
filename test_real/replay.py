"""
机器人 replay 程序（支持回放同时保存数据）。
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Sequence
import zmq
import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

# 自定义模块路径配置
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.action_delta import compute_action_6d, origin2rot6d, rot6d2origin
from teleop.ros_camera_manager import RosCameraManager, RosCameraManagerConfig
from utils.recording_utils import (
    build_frame_data_from_ros_images,
    init_data_saver as init_common_data_saver,
    save_episode_frames,
)
from utils.teleop_utils import sleep_to_period
from robot.robot import Robot, RobotType
from config.constants import *


# 控制参数（与 teleop 脚本保持一致）
CONTROL_FREQ = 10  # 控制频率(Hz)
CONTROL_INTERVAL = 1.0 / CONTROL_FREQ  # 控制周期(s)


# 机械臂模型路径（与 teleop 脚本保持一致）
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"

IS_JOINT = False
ROOT_DATA_DIR = "./real_robot_data"


def init_kinematics() -> MinkIKKinematics:
    """初始化运动学求解器。"""
    return MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        position_cost=0.5,
        orientation_cost=0.1,
        lm_damping=0.5,
        base_link="base_link",
        ee_link="link6",
        ee_site="attachment_site",
    )


def load_controls_from_dataset(
    dataset_root: str,
    episodes: Sequence[int] | None = None,
) -> List[np.ndarray]:
    """
    从 LeRobot 数据集加载控制序列。

    使用 dataset['control']（rot6d），再经 rot6d2origin 转为下发格式。
    """
    if episodes is None:
        episodes = [0]

    root_path = Path(dataset_root)
    repo_id = root_path.name
    meta = LeRobotDatasetMetadata(repo_id=repo_id, root=root_path)
    te = meta.total_episodes
    ep_list = list(episodes)
    invalid = [e for e in ep_list if e < 0 or e >= te]
    if invalid:
        valid_range = f"0..{te - 1}" if te > 0 else "(dataset empty)"
        raise ValueError(
            f"Episode index(es) {invalid} out of range: dataset {repo_id!r} has "
            f"total_episodes={te} (valid indices: {valid_range})."
        )

    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_root,
        video_backend="torchcodec",
        episodes=ep_list,
        vcodec="h264",
    )

    controls: List[np.ndarray] = []
    for i in tqdm(range(len(dataset)), desc="Loading controls"):
        state_6d = np.array(dataset[i]["control"], dtype=np.float64)
        # state_6d[:2] = -state_6d[:2]
        # state_6d[6] = state_6d[7] = 0.0
        control = rot6d2origin(state_6d)
        # control[0:4] = 0
        # control[4] = 0.54
        controls.append(control)

    return controls


def main(
    dataset_root: str,
    episodes: Sequence[int] | None = None,
    save_data: bool = False,
    loop: bool = False,
) -> None:
    """主程序入口：按 teleop 风格循环 replay 控制序列。"""
    # 初始化运动学（目前仅用于保持接口一致，如需可在 get_state 中使用）
    kinematics = init_kinematics()

    # 初始化机器人封装（状态订阅 + 控制下发）
    robot = Robot(
        kinematics=kinematics,
        robot_type=RobotType(ROBOT_TYPE),
        is_joint=IS_JOINT,
        control_endpoint=ROBOT_CONTROL_SERVER_ADDR,
        secondary_control_endpoint=ROBOT_CONTROL_SECONDARY_SERVER_ADDR,
        state_transport=ROBOT_STATE_TRANSPORT,
        robot_ip=ROBOT_ADDR,
        control_mode=zmq.DEALER,
    )
    cam_cfg = RosCameraManagerConfig(
        head_color_topic="/phi/camera/head/color/image_raw/compressed",
        head_depth_topic="/phi/camera/head/depth/image_raw/compressedDepth",
        right_arm_color_topic="/phi/camera/right_arm/color/image_raw/compressed",
        right_arm_depth_topic="/phi/camera/right_arm/depth/image_rect_raw/compressedDepth",
        left_arm_color_topic="/phi/camera/left_arm/color/image_raw/compressed",
        left_arm_depth_topic="/phi/camera/left_arm/depth/image_rect_raw/compressedDepth",
    )
    ros_cam_mgr = RosCameraManager(cam_cfg)
    ros_cam_mgr.connect()
    data_saver = init_common_data_saver(
        root_data_dir=ROOT_DATA_DIR,
        dataset_prefix="replay_data",
    ) if save_data else None
    task_id = 0
    frames: list[dict] = []
    if data_saver is not None:
        print(f"init data saver path {data_saver.dataset_path}")

    try:
        # 加载控制序列
        controls = load_controls_from_dataset(dataset_root, episodes)
        if not controls:
            print("No controls loaded from dataset, exit.")
            return

        print(f"Loaded {len(controls)} control steps from dataset.")

        # 发送开始与回零命令（与 teleop 保持一致）
        robot.send_start()
        robot.send_back_zero()
        time.sleep(2.0)

        print("Start replay loop. Press Ctrl+C to stop.")
        while True:
            for idx, control in enumerate(controls):
                start = time.perf_counter()
                print(f'send robot control {control.tolist()}')
                robot.send_body_control(control)

                if save_data and data_saver is not None:
                    state = robot.get_state()
                    state_6d = origin2rot6d(state)
                    control_6d = origin2rot6d(control)
                    action_6d = compute_action_6d(control_6d, state_6d)
                    ros_images = ros_cam_mgr.get_images()
                    frame = build_frame_data_from_ros_images(
                        ros_images,
                        state_6d,
                        action_6d,
                        control_6d,
                        control_6d,
                        task_id,
                        is_teleop=False,
                        task_prefix="replay_task",
                    )
                    if idx == len(controls) - 1:
                        frame["is_success"] = np.array([1], dtype=np.float64)
                    frames.append(frame)

                if time.perf_counter() - start < CONTROL_INTERVAL:
                    sleep_to_period(CONTROL_INTERVAL, start)
                else:
                    print(f"[Warning] Replay loop over time: {time.perf_counter() - start:.4f}s")

            if save_data and data_saver is not None and frames:
                save_episode_frames(data_saver, frames, mark_last_success=False)
                print(f"Saved replay episode with {len(frames)} frames.")
                frames = []
                task_id += 1

            if not loop:
                break

    except KeyboardInterrupt:
        print("Replay interrupted by user.")
    finally:
        ros_cam_mgr.disconnect()
        robot.close()
        if data_saver is not None:
            data_saver.finalize()


if __name__ == "__main__":
    # 简单 CLI：从环境变量或命令行读取数据集路径
    import argparse

    parser = argparse.ArgumentParser(description="Replay robot controls from dataset.")
    parser.add_argument(
        "--root",
        type=str,
        required=False,
        # default="/opt/project/robosim/real_robot_data/data_20260404_113734",
        default = "/opt/project/robosim/real_robot_data/merged_0404_0407_317_noops",
        help="Path to LeRobot dataset root (e.g. real_robot_data/data_xxx)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=[0],
        help="Episode indices to load (must be < dataset total_episodes; default: 0)",
    )
    parser.add_argument("--save-data", action="store_true", help="Enable replay data saving")
    parser.add_argument("--loop", action="store_true", help="Loop replay continuously")
    args = parser.parse_args()

    main(dataset_root=args.root, episodes=args.episodes, save_data=True, loop=args.loop)

