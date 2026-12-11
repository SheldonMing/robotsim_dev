import os
import csv
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import sys
from pathlib import Path
from tqdm import tqdm
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))

from IK.mink_IK import MinkIKKinematics
from utils.xr_rel import GripRelativeTracker
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES_6D  # 6d(28D rot6d)
from utils.action_delta import (
    compute_arm_action,
    compute_action,
    compute_action_6d,
    apply_action_to_state,
    apply_action_to_state_6d,
    origin2rot6d,
)
from utils.action_delta import find_binary_change_indices

HAND_THRESHOLD = 0.02
QUAT_THRESHOLD = 3
PROTECT_N = 0   # 开关变化前后保护帧数，可改
LEFT_HAND_POS = (27,)   # 左手开关在 observation.state 里的位置 (28D rot6d)
RIGHT_HAND_POS = (17,)  # 右手开关位置 (28D rot6d)
# 24D LIBERO layout：见 utils/data_saver.py LIBERO_FEATURES observation.state names
GRIP_RIGHT_IDX_24 = 15  # r_finger
GRIP_LEFT_IDX_24 = 23   # l_finger
GRIP_SWITCH_THRESHOLD = 0.02  # 相邻帧夹爪通道变化超过此值则保留（含 PROTECT_N 邻域）

def quat_dot_to_angle_deg(dot):
    # 数值稳定
    dot = np.clip(np.abs(dot), -1.0, 1.0)

    angle_rad = 2 * np.arccos(dot)
    angle_deg = np.degrees(angle_rad)

    return angle_deg


def _chw_to_hwc_f64(img_chw) -> np.ndarray:
    """LeRobot tensors: avoid np.array(..., dtype=) on __array__ (NumPy 2.x deprecation)."""
    arr = np.asarray(img_chw)
    out = arr.transpose(1, 2, 0)
    if out.dtype != np.float64:
        out = out.astype(np.float64, copy=False)
    return out


def _as_f64(x) -> np.ndarray:
    a = np.asarray(x)
    return a.astype(np.float64, copy=False) if a.dtype != np.float64 else a


def _grip_finger_indices(state_dim: int) -> tuple[int, int]:
    """返回 (右手食指通道, 左手食指通道) 在 observation.state 中的下标。"""
    if state_dim == 28:
        return RIGHT_HAND_POS[0], LEFT_HAND_POS[0]
    if state_dim == 24:
        return GRIP_RIGHT_IDX_24, GRIP_LEFT_IDX_24
    raise ValueError(f"unsupported observation.state dim {state_dim}, expected 24 or 28")


def compute_grip_keep_mask(dataset, state_dim: int) -> np.ndarray:
    """
    相邻帧在 **observation.state** 与 **control** 的左右夹爪通道上分别算差分；
    任一侧、任一序列上变化超过 GRIP_SWITCH_THRESHOLD 则该帧显著；
    再在时间轴上向前后各扩展 PROTECT_N 帧（不跨 episode）。
    """
    n = len(dataset)
    idx_r, idx_l = _grip_finger_indices(state_dim)
    significant = np.zeros(n, dtype=bool)
    episode_ids = np.empty(n, dtype=np.int64)

    prev_ep: int | None = None
    prev_gl = prev_gr = 0.0
    prev_cgl = prev_cgr = 0.0
    prev_ctl_valid = False

    for i in range(n):
        row = dataset[i]
        ep = int(row["episode_index"])
        episode_ids[i] = ep
        st = _as_f64(row["observation.state"]).ravel()
        if st.size <= max(idx_r, idx_l):
            continue
        gl = float(st[idx_l])
        gr = float(st[idx_r])

        ctl = None
        if "control" in row:
            ctl = _as_f64(row["control"]).ravel()
            if ctl.size <= max(idx_r, idx_l):
                ctl = None
        cgl = float(ctl[idx_l]) if ctl is not None else None
        cgr = float(ctl[idx_r]) if ctl is not None else None

        if prev_ep is None or ep != prev_ep:
            prev_ep = ep
            prev_gl, prev_gr = gl, gr
            prev_ctl_valid = cgl is not None
            if prev_ctl_valid:
                prev_cgl, prev_cgr = cgl, cgr
            continue

        state_sig = (
            abs(gl - prev_gl) > GRIP_SWITCH_THRESHOLD
            or abs(gr - prev_gr) > GRIP_SWITCH_THRESHOLD
        )
        ctl_sig = False
        if cgl is not None and prev_ctl_valid:
            ctl_sig = (
                abs(cgl - prev_cgl) > GRIP_SWITCH_THRESHOLD
                or abs(cgr - prev_cgr) > GRIP_SWITCH_THRESHOLD
            )
        if state_sig or ctl_sig:
            significant[i] = True

        prev_gl, prev_gr = gl, gr
        if cgl is not None:
            prev_cgl, prev_cgr = cgl, cgr
            prev_ctl_valid = True
        else:
            prev_ctl_valid = False

    keep = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(significant):
        ep = int(episode_ids[i])
        lo = max(0, i - PROTECT_N)
        hi = min(n, i + PROTECT_N + 1)
        for j in range(lo, hi):
            if int(episode_ids[j]) == ep:
                keep[j] = True
    return keep


# ----------------- 1. 加载 dataset -----------------
dataset_path = '/opt/project/robosim/real_robot_data/merged_0404_0407_317'
new_dataset_path = dataset_path + '_noops'
print("Loading dataset from:", dataset_path)
import time
# dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav', episodes=[0])

start_time = time.time()
dataset = LeRobotDataset(
            repo_id=Path(dataset_path).name,
            root=dataset_path,
            video_backend="torchcodec",
            vcodec="h264",
            # episodes=[0],
        )
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
_state0 = np.asarray(dataset[0]["observation.state"]).ravel()
# grip_keep_mask = compute_grip_keep_mask(dataset, _state0.shape[0])

data_saver = DataSaver(dataset_path=new_dataset_path, features=LIBERO_FEATURES_6D, video_backend="torchcodec", streaming_encoding=True, encoder_threads=2)
frames = []
pre_state = None
episode_index = 0
control = dataset[0]["control"]


def flush_episode():
    """Add pending frames and save episode; skip if nothing to write (avoids empty add_episode)."""
    if not frames:
        return
    for frame in frames:
        data_saver.add_frame(frame)
    frames.clear()
    data_saver.save_episode(parallel_encoding=False)

def _to_6d(x: np.ndarray) -> np.ndarray:
    """
    将 24D origin 表示转换为 6D(28D rot6d) 表示。
    如果已经是 28D，则直接返回。
    """
    x = np.asarray(x)
    if x.shape[-1] == 28:
        return x.astype(np.float64, copy=False)
    if x.shape[-1] == 24:
        return origin2rot6d(x.astype(np.float64, copy=False))
    raise ValueError(f"expected last dim 24 or 28, got {x.shape[-1]}")

for i in tqdm(range(len(dataset))):
    current = dataset[i]
    if episode_index != current["episode_index"]:
        pre_state = None
        flush_episode()
        episode_index = current["episode_index"]

    if pre_state is None:
        pre_state = current["observation.state"]
        state_dim = np.asarray(pre_state).shape[-1]
        if state_dim == 28:
            action = compute_action_6d(current["observation.state"], pre_state)
        else:
            action = compute_action(current["observation.state"], pre_state)
    else:
        state_dim = np.asarray(pre_state).shape[-1]
        if state_dim == 28:
            action = compute_action_6d(current["observation.state"], pre_state)
        else:
            action = compute_action(current["observation.state"], pre_state)

    # 计算action是否超过阈值
    # 计算xyz，quat是否超过阈值
    # 24D: action 里 right quat 在 [11:15]，left quat 在 [19:23]
    # 6D: action 里 right rot6d_delta 在 [11:17]，left rot6d_delta 在 [21:27]
    if action.shape[-1] == 28:
        noop = (
            np.sum(np.abs(action[8:11])) < HAND_THRESHOLD
            and np.sum(np.abs(action[18:21])) < HAND_THRESHOLD
            and np.linalg.norm(action[11:17]) < QUAT_THRESHOLD
            and np.linalg.norm(action[21:27]) < QUAT_THRESHOLD
        )
    else:
        noop = (
            np.sum(np.abs(action[8:11])) < HAND_THRESHOLD
            and np.sum(np.abs(action[16:19])) < HAND_THRESHOLD
            and quat_dot_to_angle_deg(np.array(action[11:15]))[0] < QUAT_THRESHOLD
            and quat_dot_to_angle_deg(np.array(action[19:23]))[0] < QUAT_THRESHOLD
        )

    # 仅当整体为 noop 且本帧不在夹爪开关变化（含保护窗）内时才丢帧
    # if noop and not grip_keep_mask[i]:
    #     continue

    pre_state = current["observation.state"]
    control = current["control"]
    # control = apply_action_to_state(control, action)
    state_24 = _as_f64(current["observation.state"])
    action_24 = _as_f64(action)
    control_24 = _as_f64(control)

    # RGB image layout in the source dataset is typically (C, H, W); convert to (H, W, C)
    head_right_img = _chw_to_hwc_f64(current["observation.images.head_right"])
    head_left_img = _chw_to_hwc_f64(current["observation.images.head_left"])
    hand_right_img = _chw_to_hwc_f64(current["observation.images.hand_right"])
    hand_left_img = _chw_to_hwc_f64(current["observation.images.hand_left"])

    def _img_with_fallback(key: str, fallback: np.ndarray) -> np.ndarray:
        if key not in current:
            return np.zeros_like(fallback)
        arr = _as_f64(current[key])
        # (C,H,W) -> (H,W,C)
        if arr.ndim == 3 and arr.shape[0] == 3:
            return arr.transpose(1, 2, 0)
        # already (H,W,C)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            return arr
        # (H,W) or (1,H,W) depth-like
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[0] == 1:
            return np.repeat(arr.transpose(1, 2, 0), 3, axis=2)
        return np.zeros_like(fallback)

    head_depth_img = _img_with_fallback("observation.images.head_depth", head_right_img)
    hand_right_depth_img = _img_with_fallback("observation.images.hand_right_depth", hand_right_img)
    hand_left_depth_img = _img_with_fallback("observation.images.hand_left_depth", hand_left_img)

    frames.append({
        "observation.images.head_right": head_right_img,  # (H,W,C)
        "observation.images.head_left": head_left_img,
        "observation.images.head_depth": head_depth_img,
        "observation.images.hand_right": hand_right_img,
        "observation.images.hand_left": hand_left_img,
        "observation.images.hand_right_depth": hand_right_depth_img,
        "observation.images.hand_left_depth": hand_left_depth_img,
        "observation.state": _to_6d(state_24),
        "action": _to_6d(action_24),
        "control": _to_6d(control_24),
        "control_origin": _to_6d(control_24),
        "is_success": np.array([0], dtype=np.float64),
        "is_teleop": np.array([0], dtype=np.float64),
        "task": f"task_{i}"
    })
flush_episode()
data_saver.finalize()
