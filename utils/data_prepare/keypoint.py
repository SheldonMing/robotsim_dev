import os
import sys
import json
import copy
import numpy as np
from tqdm import tqdm
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from utils.data_saver import DataSaver, LIBERO_FEATURES_6D

# ================= 配置（直接改这里） =================
# 输入 lerobot 数据集目录
IN_DATASET = "/home/nvidia/Documents/ZED/sim/real_robot_data/pick_sofa_32"
# 输出（带 bbox 的新数据集目录）
OUT_DATASET = "/home/nvidia/Documents/ZED/sim/real_robot_data/pick_sofa_32_with_keypoint_z"
# VOC/labelImg xml 输出目录
XML_DIR = str(ROOT_DIR / "xml_output")
# 新增字段名（keypoint：bbox 中心点 (cx, cy)）
BBOX_KEY = "keypoint"
# xml 文件名前缀：例如 left (46).xml
XML_PREFIX = "left"
# xml 索引偏移：如果 xml 从 1 开始则设为 1；从 0 开始则 0；可为负
XML_INDEX_OFFSET = 1
# keypoint 是否带 z：为 True 时从 observation.images.head_depth 在 (cx, cy) 位置采样深度值作为 z
KEYPOINT_WITH_Z = True
# ===================================================


def _parse_voc_bbox(xml_path: str) -> np.ndarray:
    """
    解析 VOC/labelImg 格式 xml，返回 bbox 中心点 keypoint: [cx, cy]，float64。
    若不存在或解析失败，返回全 0。
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        # 取第一个 object 的 bndbox
        obj = root.find("object")
        if obj is None:
            return np.zeros((2,), dtype=np.float64)
        bnd = obj.find("bndbox")
        if bnd is None:
            return np.zeros((2,), dtype=np.float64)

        def get_int(tag: str) -> int:
            t = bnd.find(tag)
            if t is None or t.text is None:
                return 0.0
            return float(t.text)

        xmin = get_int("xmin")
        ymin = get_int("ymin")
        xmax = get_int("xmax")
        ymax = get_int("ymax")
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        return np.asarray([cx, cy], dtype=np.float64)
    except Exception:
        return np.zeros((2,), dtype=np.float64)


def _to_hwc_if_needed(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        # CHW -> HWC
        return arr.transpose(1, 2, 0)
    return arr


def load_features_with_bbox(
    dataset_root: str,
    bbox_key: str = "bbox",
    keypoint_with_z: bool = False,
) -> dict:
    # 直接使用 DataSaver 里定义的特征模板（与训练/回放一致）
    # 注意：不能用 json roundtrip 深拷贝，否则 tuple shape 会变成 list，导致 validate_frame 形状校验失败
    features = copy.deepcopy(LIBERO_FEATURES_6D)
    if keypoint_with_z:
        features[bbox_key] = {
            "dtype": "float64",
            "shape": (3,),
            "names": ["cx", "cy", "z"],
        }
    else:
        features[bbox_key] = {
            "dtype": "float64",
            "shape": (2,),
            "names": ["cx", "cy"],
        }
    return features


def _spec_shape(spec: dict):
    shape = spec.get("shape", None)
    if shape is None:
        return None
    if isinstance(shape, (list, tuple)):
        return tuple(shape)
    return tuple(shape)


def _cast_numeric_to_spec(arr: np.ndarray, spec: dict) -> np.ndarray:
    """把数值特征按 spec 统一 dtype/shape，避免 validate_frame 报错。"""
    dtype_str = spec.get("dtype", "float64")
    if dtype_str == "float64":
        dtype = np.float64
    elif dtype_str == "float32":
        dtype = np.float32
    elif dtype_str == "int64":
        dtype = np.int64
    elif dtype_str == "int32":
        dtype = np.int32
    else:
        # fallback
        dtype = np.float64

    arr = np.asarray(arr, dtype=dtype)
    expected = _spec_shape(spec)
    if expected is None:
        return arr

    # 期望 shape=(1,) 时，允许标量输入并包装
    if expected == (1,):
        if arr.shape == ():
            return np.asarray([arr.item()], dtype=dtype)
        if arr.shape == (1,):
            return arr
        # 其它情况强制 reshape
        return arr.reshape((1,))

    # 期望 1D 向量 (D,)
    if len(expected) == 1:
        D = expected[0]
        arr = arr.reshape((-1,))
        if arr.shape[0] != D:
            # 长度不对则截断/补零（保证脚本可跑）
            out = np.zeros((D,), dtype=dtype)
            n = min(D, arr.shape[0])
            out[:n] = arr[:n]
            return out
        return arr

    # 其它维度：尽量 reshape 成 expected
    try:
        return arr.reshape(expected)
    except Exception:
        out = np.zeros(expected, dtype=dtype)
        flat = arr.reshape((-1,))
        out_flat = out.reshape((-1,))
        n = min(out_flat.shape[0], flat.shape[0])
        out_flat[:n] = flat[:n]
        return out


def _sample_depth_at_xy(
    depth_img: np.ndarray,
    cx: float,
    cy: float,
    window_size: int = 3,
) -> float:
    """
    在深度图 depth_img 上以 (cx, cy) 为中心取窗口内深度的均值作为 z（窗口平滑）。
    depth_img 可能是 (C,H,W) 或 (H,W) 或 (H,W,C)，取单通道或首通道。
    window_size: 奇数，如 3 表示 3x3 窗口。
    """
    depth_img = np.asarray(depth_img)
    if depth_img.ndim == 3:
        if depth_img.shape[0] in (1, 3, 4) and depth_img.shape[2] not in (1, 3, 4):
            depth_2d = depth_img[0]
        else:
            depth_2d = depth_img[:, :, 0]
    else:
        depth_2d = depth_img
    h, w = depth_2d.shape[:2]
    half = window_size // 2
    ix = int(round(cx))
    iy = int(round(cy))
    y0 = max(0, iy - half)
    y1 = min(h, iy + half + 1)
    x0 = max(0, ix - half)
    x1 = min(w, ix + half + 1)
    patch = depth_2d[y0:y1, x0:x1]
    return float(np.nanmean(patch)) if patch.size > 0 else 0.0


def add_bbox_field(
    in_dataset: str,
    out_dataset: str,
    xml_dir: str,
    bbox_key: str = "bbox",
    xml_prefix: str = "left",
    xml_index_offset: int = 0,
    keypoint_with_z: bool = False,
):
    data = LeRobotDataset(
        repo_id="replay",
        root=in_dataset,
        video_backend="pyav",
        vcodec="h264",
    )

    features = load_features_with_bbox(
        in_dataset, bbox_key=bbox_key, keypoint_with_z=keypoint_with_z
    )
    saver = DataSaver(dataset_path=out_dataset, features=features)

    current_episode = None
    episode_frames = []

    def flush_episode(frames):
        if not frames:
            return
        for frame_data in tqdm(frames, desc="Add frame", unit="frame"):
            saver.add_frame(frame_data)
        saver.save_episode()

    global_i = 0
    for i in tqdm(range(len(data)), desc="Add bbox", unit="frame"):
        frame = data[i]
        ep_idx = frame.get("episode_index", 0)

        if current_episode is None:
            current_episode = ep_idx
        if ep_idx != current_episode:
            flush_episode(episode_frames)
            episode_frames = []
            current_episode = ep_idx

        xml_idx = global_i + xml_index_offset
        xml_path = os.path.join(xml_dir, f"{xml_prefix} ({xml_idx}).xml")
        kp = _parse_voc_bbox(xml_path) if os.path.exists(xml_path) else np.zeros((2,), dtype=np.float64)
        if keypoint_with_z:
            head_depth = frame.get("observation.images.head_depth")
            if head_depth is not None:
                head_depth = _to_hwc_if_needed(np.asarray(head_depth))
                z = _sample_depth_at_xy(head_depth, kp[0], kp[1])
                kp = np.array([kp[0], kp[1], z], dtype=np.float64)
            else:
                kp = np.array([kp[0], kp[1], 0.0], dtype=np.float64)
        # 强制对齐 keypoint 的 dtype/shape
        bbox = _cast_numeric_to_spec(kp, features[bbox_key])

        out_frame = {}
        # 把原有所有 feature 都拷贝过去（并做必要的图像维度转换 + dtype/shape 对齐）
        for k, spec in features.items():
            if k == bbox_key:
                continue
            if k not in frame:
                # 有些数据集缺字段时，填 0（保持脚本可跑）
                if spec.get("dtype") == "video":
                    shape = tuple(spec.get("shape", (256, 256, 3)))
                    out_frame[k] = np.zeros(shape, dtype=np.uint8)
                else:
                    expected = _spec_shape(spec) or (1,)
                    dtype = np.float64 if spec.get("dtype") == "float64" else (
                        np.float32 if spec.get("dtype") == "float32" else (
                            np.int64 if spec.get("dtype") == "int64" else np.int32
                        )
                    )
                    out_frame[k] = np.zeros(expected, dtype=dtype)
                continue

            v = frame[k]
            if isinstance(v, np.ndarray):
                arr = v
            else:
                arr = np.asarray(v)
            if spec.get("dtype") == "video":
                out_frame[k] = _to_hwc_if_needed(arr)
            else:
                out_frame[k] = _cast_numeric_to_spec(arr, spec)

        # LeRobotDataset 的 episode/task 字段有时不会出现在 frame 字典里（但 features 里要求存在）
        # 这里显式补齐，避免 validate_frame 报 Missing features: {'task'}
        if "task" not in out_frame:
            task_val = frame.get("task", 0)

            # 兼容 task 为字符串的情况：例如 "task_0" -> 0
            if isinstance(task_val, str):
                if task_val.startswith("task_"):
                    try:
                        task_val = int(task_val.split("_", 1)[1])
                    except Exception:
                        task_val = 0
                else:
                    try:
                        task_val = int(task_val)
                    except Exception:
                        task_val = 0
            elif isinstance(task_val, np.ndarray):
                task_val = task_val.item() if task_val.size == 1 else 0

            out_frame["task"] = int(task_val)

        # 兜底：确保关键字段符合 6D 特征定义（很多数据集读出来是 float32 或标量）
        if "is_success" in out_frame:
            out_frame["is_success"] = _cast_numeric_to_spec(out_frame["is_success"], features["is_success"])
        if "is_teleop" in out_frame:
            out_frame["is_teleop"] = _cast_numeric_to_spec(out_frame["is_teleop"], features["is_teleop"])

        out_frame[bbox_key] = bbox
        episode_frames.append(out_frame)

        global_i += 1

    flush_episode(episode_frames)
    saver.finalize()


if __name__ == "__main__":
    add_bbox_field(
        in_dataset=IN_DATASET,
        out_dataset=OUT_DATASET,
        xml_dir=XML_DIR,
        bbox_key=BBOX_KEY,
        xml_prefix=XML_PREFIX,
        xml_index_offset=XML_INDEX_OFFSET,
        keypoint_with_z=KEYPOINT_WITH_Z,
    )
