import os
import sys
import numpy as np
from tqdm import tqdm
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time

ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))
from utils.data_saver import DataSaver, LIBERO_ROBOT_FEATURES, LIBERO_FEATURES_6D
from utils.action_delta import compute_arm_action, compute_action

# ================= 配置 =================
DATASET_PATHS = [
    "/opt/project/robosim/real_robot_data/data_20260320_191420_30"
]

OUT_DATASET_PATH = (
    "/opt/project/robosim/real_robot_data/pick_up_cup_30"
)

NUM_SPLITS = 1
# =======================================


def process_one_dataset(dataset_path: str, saver: DataSaver):
    data = LeRobotDataset(
        repo_id="replay",
        root=dataset_path,
        video_backend="torchcodec",
        vcodec="h264",
        # video_backend = "pyav",
        streaming_encoding=True,
        encoder_threads=2,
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
            

            for frame in tqdm(part, desc="Processing frames"):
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
                    "action": np.zeros((28,), dtype=np.float64),
                    "control": np.asarray(
                        frame["control"], dtype=np.float64
                    ),
                    "control_origin": np.asarray(
                        frame["control_origin"], dtype=np.float64
                    ),
                    "task": frame["task"],
                    "is_success": np.array([0], dtype=np.float64),
                    "is_teleop": np.array([1], dtype=np.float64),
                })

            saver.save_episode()

    for i in tqdm(
        range(len(data)),
        desc=f"Resampling {Path(dataset_path).name}",
        unit="frame",
    ):
        try:
            frame = data[i]
        except Exception as e:
            print(f"Error occurred while processing frame {i}: {e}")
            continue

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
    start = time.time()
    saver = DataSaver(
        dataset_path=OUT_DATASET_PATH,
        features=LIBERO_FEATURES_6D,
    )

    for dataset_path in DATASET_PATHS:
        print(f"\n[表情] Processing dataset: {dataset_path}")
        process_one_dataset(dataset_path, saver)

    saver.finalize()
    end = time.time()
    print(f"[表情] Done in {end - start} seconds")
