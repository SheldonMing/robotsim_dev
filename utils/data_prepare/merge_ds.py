import time
import shutil
import logging
import tempfile
from pathlib import Path

import av

# 抑制 libav H.264 解码的非致命警告（missing picture in access unit）
logging.getLogger("libav").setLevel(logging.CRITICAL)

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets, remove_feature, delete_episodes


# ---- monkey-patch: 修复 concatenate_video_files 拼接时 DTS 不单调递增的问题 ----
def _patched_concatenate_video_files(
    input_video_paths, output_video_path, overwrite=True
):
    output_video_path = Path(output_video_path)
    if output_video_path.exists() and not overwrite:
        logging.warning(f"Video file already exists: {output_video_path}. Skipping concatenation.")
        return
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    if len(input_video_paths) == 0:
        raise FileNotFoundError("No input video paths provided.")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ffconcat", delete=False) as tmp_concatenate_file:
        tmp_concatenate_file.write("ffconcat version 1.0\n")
        for input_path in input_video_paths:
            tmp_concatenate_file.write(f"file '{str(Path(input_path).resolve())}'\n")
        tmp_concatenate_file.flush()
        tmp_concatenate_path = tmp_concatenate_file.name

    input_container = av.open(
        tmp_concatenate_path, mode="r", format="concat", options={"safe": "0"}
    )

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_named_file:
        tmp_output_video_path = tmp_named_file.name

    output_container = av.open(
        tmp_output_video_path, mode="w", options={"movflags": "faststart"}
    )

    stream_map = {}
    for input_stream in input_container.streams:
        if input_stream.type in ("video", "audio", "subtitle"):
            stream_map[input_stream.index] = output_container.add_stream_from_template(
                template=input_stream, opaque=True
            )
            stream_map[input_stream.index].time_base = input_stream.time_base

    # 关键修复：跟踪每个流的 last_dts，确保单调递增
    last_dts: dict[int, int] = {}
    for packet in input_container.demux():
        if packet.stream.index not in stream_map:
            continue
        if packet.dts is None:
            continue

        idx = packet.stream.index
        if idx in last_dts and packet.dts <= last_dts[idx]:
            offset = last_dts[idx] - packet.dts + 1
            packet.dts += offset
            if packet.pts is not None:
                packet.pts += offset
        last_dts[idx] = packet.dts

        output_stream = stream_map[idx]
        packet.stream = output_stream
        output_container.mux(packet)

    input_container.close()
    output_container.close()
    shutil.move(tmp_output_video_path, output_video_path)
    Path(tmp_concatenate_path).unlink()


# delete ep使用的时候才需要打开
# import lerobot.datasets.video_utils as _video_utils
# import lerobot.datasets.aggregate as _aggregate
# import lerobot.datasets.lerobot_dataset as _lerobot_dataset
# _video_utils.concatenate_video_files = _patched_concatenate_video_files
# _aggregate.concatenate_video_files = _patched_concatenate_video_files
# _lerobot_dataset.concatenate_video_files = _patched_concatenate_video_files
# ---- end monkey-patch ----

# # ================= 配置 =================
# DATASET_PATHS = [
#     "/home/nvidia/Documents/ZED/sim/real_robot_data/split_sofa_right_33",
#     "/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260323_202732_25"
# ]

# OUT_DATASET_PATH = (
#     "/home/nvidia/Documents/ZED/sim/real_robot_data/mixed_sofa_right_58_v2"
# )
# # =======================================

# ================= 配置 =================
# DATASET_PATHS = [
#     "/opt/project/robosim/real_robot_paomo_data/data_20260404_140820",
#     "/opt/project/robosim/real_robot_paomo_data/data_20260404_142030_20_2",
#     "/opt/project/robosim/real_robot_paomo_data/data_20260404_160639_2"
#     # "/opt/project/robosim/real_robot_paomo_data/data_20260404_142030_del",
#     # "/opt/project/robosim/real_robot_paomo_data/data_20260404_160639_del"
# ]

# DATASET_PATHS = [
#     "/opt/project/robosim/real_robot_paomo_data/data_20260406_114542_14",
#     "/opt/project/robosim/real_robot_paomo_data/data_20260406_135548_11_del",
#     "/opt/project/robosim/real_robot_paomo_data/data_20260406_143057"
# ]

# OUT_DATASET_PATH = (
#     "/opt/project/robosim/real_robot_paomo_data/merged/data_20260406_11_14_38"
#     # "/opt/project/robosim/real_robot_paomo_data/merged_paomo_79_0404"
# )

# DATASET_PATHS = [
#     "/opt/project/robosim/real_robot_paomo_data/merged/data_20260406_11_14_38",
#     "/opt/project/robosim/real_robot_paomo_data/data_20260404_113734_2",
#     "/opt/project/robosim/real_robot_paomo_data/merged_paomo_49_2_4",
#     "/opt/project/robosim/real_robot_paomo_data/data_20260406_150552_10",
# ]

# OUT_DATASET_PATH = (
#     "/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0406_125"
# )
# 

DATASET_PATHS = [
    "/opt/project/robosim/real_robot_paomo_data/data_20260409_171813_merged",
    "/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0408_432"
]

OUT_DATASET_PATH = (
    "/opt/project/robosim/real_robot_paomo_data/merged/merged_0404_0409_473"
)

def get_common_features(datasets: list[LeRobotDataset]) -> set[str]:
    """获取所有数据集的共有 features"""
    if not datasets:
        return set()
    common = set(datasets[0].meta.features.keys())
    for ds in datasets[1:]:
        common &= set(ds.meta.features.keys())
    return common


def align_features(datasets: list[LeRobotDataset]) -> list[LeRobotDataset]:
    """
    对齐所有数据集的 features，移除不共有的字段。
    返回对齐后的数据集列表（可能包含临时数据集）。
    """
    common_features = get_common_features(datasets)
    aligned = []

    for ds in datasets:
        extra_features = set(ds.meta.features.keys()) - common_features
        if extra_features:
            print(f"  Dataset {ds.repo_id} has extra features: {extra_features}")
            print(f"    Removing extra features...")
            # remove_feature 会创建新的数据集
            temp_dir = Path(str(ds.root) + "_aligned_temp")
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            ds = remove_feature(
                ds,
                feature_names=list(extra_features),
                output_dir=temp_dir,
                repo_id=ds.repo_id + "_aligned",
            )
        aligned.append(ds)

    return aligned


if __name__ == "__main__":
    start = time.time()

    # 1. 加载所有源数据集
    print(f"Loading {len(DATASET_PATHS)} datasets...")
    datasets = []
    for path in DATASET_PATHS:
        print(f"  Loading: {path}")
        ds = LeRobotDataset(
            repo_id=Path(path).name,
            root=path,
            video_backend="torchcodec",
            vcodec="h264",
        )
        datasets.append(ds)

    # 2. 对齐 features（移除不共有的字段）
    print(f"\nAligning features across datasets...")
    common_features = get_common_features(datasets)
    print(f"  Common features: {len(common_features)}")
    datasets = align_features(datasets)

    # 3. 合并数据集
    print(f"\nMerging to: {OUT_DATASET_PATH}")
    merged = merge_datasets(
        datasets=datasets,
        output_repo_id=Path(OUT_DATASET_PATH).name,
        output_dir=OUT_DATASET_PATH,
    )

    # 4. 清理临时文件
    for path in DATASET_PATHS:
        temp_dir = Path(path + "_aligned_temp")
        if temp_dir.exists():
            print(f"  Cleaning up: {temp_dir}")
            shutil.rmtree(temp_dir)

    print(f"\nMerged dataset info:")
    print(f"  Total episodes: {merged.meta.total_episodes}")
    print(f"  Total frames: {merged.meta.total_frames}")
    print(f"Done in {time.time() - start:.2f} seconds")
