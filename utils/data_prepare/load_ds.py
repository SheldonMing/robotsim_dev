import json
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset_root = "/opt/project/robosim/real_robot_paomo_data/merged_paomo_49_2_2"
dataset_root = '/opt/project/robosim/real_robot_paomo_data/data_20260406_110930'
dataset_root = "/opt/project/robosim/real_robot_paomo_data/merged_paomo_49_2_4"
dataset_root = "/opt/project/robosim/real_robot_data/data_20260404_113734"

# 1. 打印 meta 信息
info_path = Path(dataset_root) / "meta" / "info.json"
with open(info_path, "r", encoding="utf-8") as f:
    info = json.load(f)

print("=" * 60)
print("数据集 Meta 信息")
print("=" * 60)
for k, v in info.items():
    if k != "features":
        print(f"  {k}: {v}")

print("\n【特征定义】")
for feat_name, feat_info in info.get("features", {}).items():
    dtype = feat_info.get("dtype", "N/A")
    shape = feat_info.get("shape", "N/A")
    print(f"  - {feat_name}: dtype={dtype}, shape={shape}")

# 2. 打印每条轨迹的长度
total_episodes = info.get("total_episodes", 0)
print("\n" + "=" * 60)
print(f"轨迹信息 (共 {total_episodes} 条)")
print("=" * 60)

for ep_idx in range(total_episodes):
    dataset = LeRobotDataset(
        repo_id="replay",
        root=dataset_root,
        video_backend="torchcodec",
        episodes=[ep_idx],
        vcodec="h264",
    )
    ep_len = len(dataset)
    fps = info.get("fps", 30)
    duration = ep_len / fps if fps else 0
    print(f"  Episode {ep_idx}: {ep_len} 帧 ({duration:.2f} 秒)")

# 3. 打印第一条轨迹的前三帧数据
print("\n" + "=" * 60)
print("第一条轨迹前 3 帧数据")
print("=" * 60)

dataset = LeRobotDataset(
    repo_id="replay",
    root=dataset_root,
    video_backend="torchcodec",
    episodes=[0],
    vcodec="h264",
)

for i in range(min(3, len(dataset))):
    frame = dataset[i]
    print(f"\n--- Frame {i} ---")
    for key, value in frame.items():
        if hasattr(value, "shape"):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"  {key}: {value}")

print("\nDone.")
