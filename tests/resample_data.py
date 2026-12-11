import os
import sys
import numpy as np
from tqdm import tqdm
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset


ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))
from utils.data_saver import DataSaver, LIBERO_ROBOT_FEATURES
from utils.action_delta import compute_arm_action, compute_action

# ================= 配置 =================
DATASET_PATHS = [
    "/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260203_173857_25",
    "/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260203_181200_15",
    "/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260203_190204_20",
]

OUT_DATASET_PATH = (
    "/home/nvidia/Documents/ZED/sim/real_robot_data/merged"
)

NUM_SPLITS = 1
# =======================================


def process_one_dataset(dataset_path: str, saver: DataSaver):
    data = LeRobotDataset(
        repo_id="replay",
        root=dataset_path,
        video_backend="pyav",
    )

    current_episode = None
    episode_frames = []

    def flush_episode(frames):
        if not frames:
            return

        # 一个 episode → NUM_SPLITS 个新 episode
        for k in range(NUM_SPLITS):
            pre_state = None
            part = frames[k::NUM_SPLITS]
            if not part:
                continue

            for frame in part:
                state = np.asarray(
                        frame["observation.state"], dtype=np.float64
                    )
                if pre_state is None:
                    action = compute_action(state, state)
                else:
                    action = compute_action(state, pre_state)
                pre_state = state.copy()
                saver.add_frame({
                    "observation.images.head_right": np.asarray(
                        frame["observation.images.head_right"]
                    ).transpose(1, 2, 0),
                    "observation.images.head_left": np.asarray(
                        frame["observation.images.head_left"]
                    ).transpose(1, 2, 0),
                    "observation.images.head_depth": np.asarray(
                        frame["observation.images.head_depth"]
                    ).transpose(1, 2, 0),
                    "observation.images.hand_right": np.asarray(
                        frame["observation.images.hand_right"]
                    ).transpose(1, 2, 0),
                    "observation.images.hand_right_depth": np.asarray(
                        frame["observation.images.hand_right_depth"]
                    ).transpose(1, 2, 0),
                    "observation.images.hand_left": np.asarray(
                        frame["observation.images.hand_left"]
                    ).transpose(1, 2, 0),
                    "observation.images.hand_left_depth": np.asarray(
                        frame["observation.images.hand_left_depth"]
                    ).transpose(1, 2, 0),
                    "observation.state": np.asarray(
                        frame["observation.state"], dtype=np.float64
                    ),
                    "action": action,
                    "control": np.asarray(
                        frame["control"], dtype=np.float64
                    ),
                    "task": frame["task"],
                })

            saver.save_episode()

    for i in tqdm(
        range(len(data)),
        desc=f"Resampling {Path(dataset_path).name}",
        unit="frame",
    ):
        frame = data[i]
        ep_idx = frame["episode_index"]

        if current_episode is None:
            current_episode = ep_idx

        if ep_idx != current_episode:
            flush_episode(episode_frames)
            episode_frames = []
            current_episode = ep_idx

        episode_frames.append(frame)

    # 最后一个 episode
    flush_episode(episode_frames)


# ================= 主入口 =================
if __name__ == "__main__":
    saver = DataSaver(
        dataset_path=OUT_DATASET_PATH,
        features=LIBERO_ROBOT_FEATURES,
    )

    for dataset_path in DATASET_PATHS:
        print(f"\n▶ Processing dataset: {dataset_path}")
        process_one_dataset(dataset_path, saver)

    saver.finalize()