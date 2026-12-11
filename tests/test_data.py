import os
import shutil
from tqdm import tqdm
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

LIBERO_FEATURES = {
    "observation.images.image": {
        "dtype": "video",
        "shape": (256, 256, 3),
        "names": ["height", "width", "rgb"],
        "fps": 30,
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False
        }
    },

    # "task": {         # <-- 添加这个
    #     "dtype": "string",
    #     "shape": (),
    # },
}

new_ds_path = 'assets/test_data'

if os.path.exists(new_ds_path):
    shutil.rmtree(new_ds_path)

new_dataset = LeRobotDataset.create(
    repo_id="test_dataset",
    root=new_ds_path,
    fps=30,
    # robot_type="franka",
    features=LIBERO_FEATURES,
)

num_videos = 5
video_length = 3

for i in tqdm(range(num_videos), desc="Creating test videos"):
    for j in range(video_length):

        new_dataset.add_frame({
            "observation.images.image": np.ones((256, 256, 3), dtype=np.uint8) * (i * video_length * 20),
            "task": f"task_{i}",    # <-- 这里必须变化 or 放到 features
        })

    new_dataset.save_episode()
new_dataset.finalize()
