import os
import sys
import time
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))
from utils.data_saver import DataSaver, LIBERO_FEATURES_6D



def parse_indices(indices_str: str) -> list[int]:
    """
    解析索引字符串，支持以下格式：
    - 单个索引: "3"
    - 逗号分隔: "1,3,5"
    - 范围: "2-5" (表示 2,3,4,5)
    - 混合: "1,3-5,7"
    """
    indices = []
    for part in indices_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            indices.extend(range(int(start), int(end) + 1))
        else:
            indices.append(int(part))
    return sorted(set(indices))


def flush_episode(frames, saver: DataSaver):
    """将一个 episode 的帧写入 saver，逻辑与 merge.py 一致"""
    if not frames:
        return

    for frame in tqdm(frames, desc="Processing frames"):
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
            "action": np.asarray(
                frame["action"], dtype=np.float64
            ),
            "control": np.asarray(
                frame["control"], dtype=np.float64
            ),
            "control_origin": np.asarray(
                frame["control_origin"], dtype=np.float64
            ),
            "task": frame["task"],
            "is_success": np.array([frame["is_success"].item()], dtype=np.float64),
            "is_teleop": np.array([frame["is_teleop"].item()], dtype=np.float64),
        })

    saver.save_episode()


def main():
    parser = argparse.ArgumentParser(description="从 LeRobot 数据集中删除指定的 episode（逐帧重写）")
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0406_125",
        help="数据集路径",
    )
    parser.add_argument(
        "--episodes", "-e",
        type=str,
        default="69,78,81",
        help="要删除的 episode 索引，支持格式: '1,3,5' 或 '2-5' 或 '1,3-5,7'",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0406_125_2",
        help="输出数据集路径（默认在原路径后加 _trimmed）",
    )
    args = parser.parse_args()

    dataset_path = args.dataset
    episode_indices_to_delete = set(parse_indices(args.episodes))
    output_path = args.output or (dataset_path.rstrip("/") + "_trimmed")

    start = time.time()

    # 1. 加载源数据集
    print(f"Loading dataset: {dataset_path}")
    data = LeRobotDataset(
        repo_id=Path(dataset_path).name,
        root=dataset_path,
        video_backend="torchcodec",
        vcodec="h264",
        streaming_encoding=True,
        encoder_threads=2,
    )
    total_episodes = data.meta.total_episodes
    total_frames = data.meta.total_frames
    print(f"  Total episodes: {total_episodes}")
    print(f"  Total frames:   {total_frames}")

    # 2. 校验索引
    print(f"\nEpisodes to delete: {sorted(episode_indices_to_delete)}")
    remaining = total_episodes - len(episode_indices_to_delete)
    print(f"  Episodes remaining after deletion: {remaining}")

    # 3. 创建输出 DataSaver
    print(f"\nWriting to: {output_path}")
    saver = DataSaver(
        dataset_path=output_path,
        features=LIBERO_FEATURES_6D,
    )

    # 4. 逐帧遍历，跳过要删除的 episode，保留的 episode 逐帧写入
    current_episode = None
    episode_frames = []

    for i in tqdm(range(len(data)), desc="Reading frames", unit="frame"):
        try:
            frame = data[i]
        except Exception as e:
            print(f"Error occurred while processing frame {i}: {e}")
            continue

        ep_idx = frame["episode_index"]

        if current_episode is None:
            current_episode = ep_idx

        if ep_idx != current_episode:
            # 上一个 episode 结束，判断是否需要保留
            if int(current_episode) not in episode_indices_to_delete:
                flush_episode(episode_frames, saver)
            else:
                print(f"  Skipping episode {int(current_episode)}")
            episode_frames = []
            current_episode = ep_idx

        episode_frames.append(frame)

    # 处理最后一个 episode
    if int(current_episode) not in episode_indices_to_delete:
        flush_episode(episode_frames, saver)
    else:
        print(f"  Skipping episode {int(current_episode)}")

    # 5. 完成
    saver.finalize()
    print(f"\nNew dataset info:")
    print(f"  Total episodes: {saver.dataset.meta.total_episodes}")
    print(f"  Total frames:   {saver.dataset.meta.total_frames}")
    print(f"Done in {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
