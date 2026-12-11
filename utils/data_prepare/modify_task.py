import time
import argparse
import logging
from pathlib import Path

import av

# 抑制 libav H.264 解码的非致命警告（missing picture in access unit）
logging.getLogger("libav").setLevel(logging.CRITICAL)
logging.basicConfig(level=logging.INFO)

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import modify_tasks


def main():
    parser = argparse.ArgumentParser(description="修改 LeRobot 数据集中所有 episode 的 task 名称")
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0409_473",
        help="数据集路径",
    )
    parser.add_argument(
        "--task", "-t",
        type=str,
        default="grasp foam cotton",
        help="新的 task 名称，将应用到所有 episode",
    )
    args = parser.parse_args()

    dataset_path = args.dataset
    new_task = args.task

    start = time.time()

    print(f"Loading dataset: {dataset_path}")
    ds = LeRobotDataset(
        repo_id=Path(dataset_path).name,
        root=dataset_path,
        vcodec="h264",
    )
    print(f"  Total episodes: {ds.meta.total_episodes}")
    print(f"  Total frames:   {ds.meta.total_frames}")
    print(f"  Current tasks:  {list(ds.meta.tasks.index) if ds.meta.tasks is not None else 'None'}")

    print(f"\nModifying all episodes task to: '{new_task}'")
    ds = modify_tasks(ds, new_task=new_task)

    print(f"\nDone. Updated tasks: {list(ds.meta.tasks.index)}")
    print(f"Finished in {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
