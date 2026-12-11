import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import os
import sys
from pathlib import Path
from typing import Any
import json
import shutil
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(str(ROOT_DIR))
from utils.data_saver import DataSaver, ARM_FEATURES, LIBERO_FEATURES_6D
from tqdm import tqdm
from utils.action_delta import rot6d_to_matrix, matrix_to_rot6d
import pyarrow.parquet as pq
import pyarrow as pa

# dataset_path = r'C:\Users\26551\Desktop\cs\work\show\merged_resampled_dataset_control-state'
# dataset = LeRobotDataset(
#     repo_id='replay',
#     root=dataset_path,
#     video_backend='pyav'
# )

# ============================================================
# Quaternion utils
# ============================================================

def quat_normalize(q):
    return q / np.linalg.norm(q)


def quat_slerp(q0, q1, t):
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)

    dot = np.dot(q0, q1)
    if dot < 0:
        q1 = -q1
        dot = -dot

    if dot > 0.9995:
        return quat_normalize(q0 + t * (q1 - q0))

    theta_0 = np.arccos(dot)
    theta = theta_0 * t

    s0 = np.sin(theta_0 - theta) / np.sin(theta_0)
    s1 = np.sin(theta) / np.sin(theta_0)

    return s0 * q0 + s1 * q1


def quat_distance(q1, q2):
    dot = np.clip(np.abs(np.dot(q1, q2)), -1.0, 1.0)
    return 2 * np.arccos(dot)


# ============================================================
# Trajectory reconstruction
# ============================================================

def reconstruct_traj(actions, waypoints):
    T = len(actions)
    if T == 1:
        return actions.copy()
    pred = np.zeros_like(actions)

    wp = [0] + waypoints
    wp = sorted(set(wp))

    for i in range(len(wp) - 1):
        s, e = wp[i], wp[i + 1]
        for t in range(s, e + 1):
            r = (t - s) / max(e - s, 1)
            pred[t, :3] = (1 - r) * actions[s, :3] + r * actions[e, :3]
            pred[t, 3:7] = quat_slerp(actions[s, 3:7], actions[e, 3:7], r)

    return pred


def trajectory_error(actions, pred):
    pos_err = np.linalg.norm(actions[:, :3] - pred[:, :3], axis=1)
    rot_err = np.array(
        [quat_distance(actions[i, 3:7], pred[i, 3:7]) for i in range(len(actions))]
    )
    return np.mean(pos_err + rot_err), pos_err + rot_err


# ============================================================
# Waypoint algorithms
# ============================================================

def greedy_waypoint_selection(actions, err_threshold):
    waypoints = [len(actions) - 1]
    while True:
        pred = reconstruct_traj(actions, waypoints)
        total_err, err_list = trajectory_error(actions, pred)
        if total_err < err_threshold:
            break
        idx = np.argmax(err_list)
        if idx not in waypoints:
            waypoints.append(idx)
            waypoints.sort()
        else:
            break
    return waypoints


def heuristic_waypoint_selection(actions, vel_threshold=0.01):
    waypoints = [len(actions) - 1]
    vel = np.diff(actions[:, :3], axis=0)
    vel_norm = np.linalg.norm(vel, axis=1)
    for i in range(len(vel_norm)):
        if vel_norm[i] < vel_threshold:
            waypoints.append(i)
    return sorted(set(waypoints))


def backtrack_waypoint_selection(actions, err_threshold):
    N = len(actions)
    waypoints = [N - 1]
    start = 0
    while start < N - 1:
        for end in range(N - 1, start, -1):
            rel_wp = [w - start for w in waypoints if start <= w < end] + [end - start]
            seg = actions[start : end + 1]
            pred = reconstruct_traj(seg, rel_wp)
            total_err, _ = trajectory_error(seg, pred)
            if total_err < err_threshold:
                waypoints.append(end)
                waypoints = sorted(set(waypoints))
                start = end
                break
    return waypoints


def dp_waypoint_selection(actions, err_threshold):
    N = len(actions)
    dp = [1e9] * N
    prev = [-1] * N
    dp[0] = 0

    for i in range(1, N):
        for k in range(i):
            seg = actions[k : i + 1]
            pred = reconstruct_traj(seg, [i - k])
            total_err, _ = trajectory_error(seg, pred)
            if total_err < err_threshold and dp[k] + 1 < dp[i]:
                dp[i] = dp[k] + 1
                prev[i] = k

    waypoints = []
    i = N - 1
    while i > 0:
        waypoints.append(i)
        i = prev[i]

    return sorted(set(waypoints))


# ============================================================
# Visualization
# ============================================================

def visualize(actions, waypoints, title):

    pred = reconstruct_traj(actions, waypoints)
    total_err, err_list = trajectory_error(actions, pred)

    fig = plt.figure(figsize=(14, 5))

    # ---------- 3D trajectory ----------
    ax = fig.add_subplot(131, projection="3d")

    # GT: 线 + 点
    ax.plot(actions[:, 0], actions[:, 1], actions[:, 2], linewidth=1, alpha=0.6)
    ax.scatter(actions[:, 0], actions[:, 1], actions[:, 2], s=8, alpha=0.6, label="GT")

    # Reconstructed
    ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], "--", linewidth=2, label="Reconstruct")

    # Waypoints
    wp = np.array(waypoints)
    ax.scatter(actions[wp, 0], actions[wp, 1], actions[wp, 2], c="r", s=60, label="Waypoints")

    ax.set_title(f"{title}\nWaypoints={len(waypoints)}")
    ax.legend()

    # ---------- error curve ----------
    ax2 = fig.add_subplot(132)
    ax2.plot(err_list)
    ax2.set_title("Reconstruction Error")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Error")

    # ---------- XY projection ----------
    ax3 = fig.add_subplot(133)

    # GT: 线 + 点
    ax3.plot(actions[:, 0], actions[:, 1], linewidth=1, alpha=0.6)
    ax3.scatter(actions[:, 0], actions[:, 1], s=8, alpha=0.6, label="GT")

    # Reconstructed
    ax3.plot(pred[:, 0], pred[:, 1], "--", linewidth=2, label="Reconstruct")

    # Waypoints
    ax3.scatter(actions[wp, 0], actions[wp, 1], c="r", s=60, label="Waypoints")

    ax3.set_title("XY projection")
    ax3.legend()

    plt.tight_layout()
    plt.show()


# ============================================================
# Mock data
# ============================================================

def generate_mock_actions(T=80):
    actions = np.zeros((T, 7))
    t = np.linspace(0, 1, T)

    actions[:, 0] = np.sin(2 * np.pi * t) * 0.2
    actions[:, 1] = np.cos(2 * np.pi * t) * 0.2
    actions[:, 2] = t * 0.3

    for i in range(T):
        angle = t[i] * np.pi
        actions[i, 3:7] = quat_normalize(
            np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        )
    return actions

def visualize_hands(actions, recon, right_wp, left_wp):

    fig = plt.figure(figsize=(10,5))

    # ================= Right hand =================
    ax = fig.add_subplot(121, projection="3d")

    # GT 轨迹（线）
    ax.plot(actions[:,8], actions[:,9], actions[:,10], alpha=0.4)

    # GT 散点（蓝色）
    ax.scatter(actions[:,8], actions[:,9], actions[:,10],
               s=6, c="b", alpha=0.6, label="GT")

    # 重建轨迹
    ax.plot(recon[:,8], recon[:,9], recon[:,10], "--", label="Recon")

    # Waypoints
    ax.scatter(actions[right_wp,8], actions[right_wp,9], actions[right_wp,10],
               c="r", s=60, label="Waypoints")

    ax.set_title("Right Hand")
    ax.legend()


    # ================= Left hand =================
    ax2 = fig.add_subplot(122, projection="3d")

    # GT 轨迹（线）
    ax2.plot(actions[:,16], actions[:,17], actions[:,18], alpha=0.4)

    # GT 散点（蓝色）
    ax2.scatter(actions[:,16], actions[:,17], actions[:,18],
                s=6, c="b", alpha=0.6, label="GT")

    # 重建轨迹
    ax2.plot(recon[:,16], recon[:,17], recon[:,18], "--", label="Recon")

    # Waypoints
    ax2.scatter(actions[left_wp,16], actions[left_wp,17], actions[left_wp,18],
                c="r", s=60, label="Waypoints")

    ax2.set_title("Left Hand")
    ax2.legend()

    plt.tight_layout()
    plt.show()


# ============================================================
# Split + Independent DP reconstruction
# ============================================================

def reconstruct_scalar_traj(actions, waypoints):
    """线性插值（非四元数）"""
    T, D = actions.shape
    if T == 1:
        return actions.copy()
    pred = np.zeros_like(actions)

    wp = [0] + waypoints
    wp = sorted(set(wp))

    for i in range(len(wp) - 1):
        s, e = wp[i], wp[i + 1]
        for t in range(s, e + 1):
            r = (t - s) / max(e - s, 1)
            pred[t] = (1 - r) * actions[s] + r * actions[e]

    return pred


def trajectory_error_scalar(gt, pred):
    err = np.linalg.norm(gt - pred, axis=1)
    return np.mean(err), err


def dp_scalar_waypoint_selection(actions, err_threshold, show_progress: bool = False, desc: str = "dp_scalar"):
    """DP for non-quaternion dims"""
    N = len(actions)
    dp = [1e9] * N
    prev = [-1] * N
    dp[0] = 0

    i_iter = range(1, N)
    if show_progress and N > 2:
        i_iter = tqdm(i_iter, desc=desc, leave=False)

    for i in i_iter:
        for k in range(i):
            seg = actions[k : i + 1]
            pred = reconstruct_scalar_traj(seg, [i - k])
            total_err, _ = trajectory_error_scalar(seg, pred)

            if total_err < err_threshold and dp[k] + 1 < dp[i]:
                dp[i] = dp[k] + 1
                prev[i] = k

    waypoints = []
    i = N - 1
    while i > 0:
        waypoints.append(i)
        i = prev[i]

    return sorted(set(waypoints))


# ============================================================
# MAIN: full 24-dim split reconstruction
# ============================================================

def split_dp_reconstruct(actions, err_pos=0.002, err_angle=0.01):

    # ---------------- Split ----------------
    base = actions[:, 0:4]
    waist = actions[:, 4:6]
    head = actions[:, 6:8]

    right = actions[:, 8:15]   # x y z qw qx qy qz
    left  = actions[:, 16:23]

    # ---------------- DP waypoint selection ----------------
    base_wp  = dp_scalar_waypoint_selection(base, err_pos)
    waist_wp = dp_scalar_waypoint_selection(waist, err_pos)
    head_wp  = dp_scalar_waypoint_selection(head, err_angle)

    right_wp = dp_waypoint_selection(right, err_pos)
    left_wp  = dp_waypoint_selection(left, err_pos)

    # ---------------- Reconstruction ----------------
    base_rec  = reconstruct_scalar_traj(base, base_wp)
    waist_rec = reconstruct_scalar_traj(waist, waist_wp)
    head_rec  = reconstruct_scalar_traj(head, head_wp)

    right_rec = reconstruct_traj(right, right_wp)
    left_rec  = reconstruct_traj(left, left_wp)

    # ---------------- Error ----------------
    base_err, _  = trajectory_error_scalar(base, base_rec)
    waist_err, _ = trajectory_error_scalar(waist, waist_rec)
    head_err, _  = trajectory_error_scalar(head, head_rec)

    right_err, _ = trajectory_error(right, right_rec)
    left_err, _  = trajectory_error(left, left_rec)

    # ---------------- Merge ----------------
    recon = np.zeros_like(actions)
    recon[:, 0:4] = base_rec
    recon[:, 4:6] = waist_rec
    recon[:, 6:8] = head_rec
    recon[:, 8:15] = right_rec
    recon[:, 16:23] = left_rec

    result = {
        "reconstruction": recon,
        "waypoints": {
            "base": base_wp,
            "waist": waist_wp,
            "head": head_wp,
            "right": right_wp,
            "left": left_wp,
        },
        "error": {
            "base": base_err,
            "waist": waist_err,
            "head": head_err,
            "right": right_err,
            "left": left_err,
        }
    }

    return result


def reconstruct_rot6d_traj(
    rot6d_actions: np.ndarray,
    waypoints: list[int],
    rot_interp: str = "svd",
) -> np.ndarray:
    """
    rot6d_actions: (T, 6)
    waypoints: indices within [0, T-1]
    使用矩阵线性混合 + SVD 正交化做插值，再转回 rot6d。
    """
    T = rot6d_actions.shape[0]
    pred = np.zeros_like(rot6d_actions)
    wp = [0] + list(waypoints)
    wp = sorted(set(wp))
    if T == 0:
        return pred
    if T == 1:
        return rot6d_actions.copy()

    for i in range(len(wp) - 1):
        s, e = wp[i], wp[i + 1]
        if rot_interp == "fast":
            # 快速方式：在 rot6d 向量上线性插值 + Gram-Schmidt 正交化
            rot_a = rot6d_actions[s]
            rot_b = rot6d_actions[e]
            for t in range(s, e + 1):
                r = (t - s) / max(e - s, 1)
                rot_lerp = (1.0 - r) * rot_a + r * rot_b
                Rm = rot6d_to_matrix(rot_lerp)
                pred[t] = matrix_to_rot6d(Rm)
        else:
            # 精确方式：线性混合矩阵空间 + 每帧 SVD 正交化
            Rs = rot6d_to_matrix(rot6d_actions[s])  # (3,3)
            Re = rot6d_to_matrix(rot6d_actions[e])  # (3,3)
            for t in range(s, e + 1):
                r = (t - s) / max(e - s, 1)
                # 线性混合到矩阵空间，再做正交化，避免漂移
                Rm = (1.0 - r) * Rs + r * Re
                U, _, Vt = np.linalg.svd(Rm)
                R_target = U @ Vt
                # 保证右手系(det=+1)
                if np.linalg.det(R_target) < 0:
                    U[:, -1] *= -1
                    R_target = U @ Vt
                pred[t] = matrix_to_rot6d(R_target)
    return pred


def rot6d_geodesic_angle(a_6d: np.ndarray, b_6d: np.ndarray) -> np.ndarray:
    """
    a_6d, b_6d: (T, 6)
    return: (T,) geodesic angle in radians
    """
    Ra = rot6d_to_matrix(a_6d)  # (T,3,3)
    Rb = rot6d_to_matrix(b_6d)  # (T,3,3)
    # trace(Ra^T Rb)
    RtRb = np.matmul(np.transpose(Ra, (0, 2, 1)), Rb)  # (T,3,3)
    tr = RtRb[:, 0, 0] + RtRb[:, 1, 1] + RtRb[:, 2, 2]
    cos_theta = (tr - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.arccos(cos_theta)


def reconstruct_right_traj_6d(
    right_xyz_rot: np.ndarray,
    waypoints: list[int],
    rot_interp: str = "svd",
) -> np.ndarray:
    """
    right_xyz_rot: (T, 9) = [x,y,z, rot6d(6)]
    """
    T = right_xyz_rot.shape[0]
    pred = np.zeros_like(right_xyz_rot)
    wp = [0] + list(waypoints)
    wp = sorted(set(wp))
    if T == 1:
        return right_xyz_rot.copy()
    if T == 0:
        return pred

    # xyz 用线性插值
    xyz = right_xyz_rot[:, :3]
    pred_xyz = np.zeros_like(xyz)
    for i in range(len(wp) - 1):
        s, e = wp[i], wp[i + 1]
        for t in range(s, e + 1):
            r = (t - s) / max(e - s, 1)
            pred_xyz[t] = (1 - r) * xyz[s] + r * xyz[e]

    # rot6d 用插值
    rot6d = right_xyz_rot[:, 3:9]
    pred_rot = reconstruct_rot6d_traj(rot6d, waypoints=waypoints, rot_interp=rot_interp)

    pred[:, :3] = pred_xyz
    pred[:, 3:9] = pred_rot
    return pred


def trajectory_error_right_6d(right_xyz_rot: np.ndarray, pred: np.ndarray) -> tuple[float, np.ndarray]:
    pos_err = np.linalg.norm(right_xyz_rot[:, :3] - pred[:, :3], axis=1)
    rot_err = rot6d_geodesic_angle(right_xyz_rot[:, 3:9], pred[:, 3:9])
    err_list = pos_err + rot_err
    return float(np.mean(err_list)), err_list


def dp_waypoint_selection_right_6d(
    actions: np.ndarray,
    err_pos: float,
    err_angle: float,
    show_progress: bool = False,
    desc: str = "dp_rot6d",
    rot_interp_for_dp: str = "fast",
) -> list[int]:
    """
    actions: (T, 9) = [x,y,z, rot6d(6)]
    目标：找到最少 waypoints，使重建平均 position/rotation 误差均小于阈值。
    """
    N = len(actions)
    dp = [1e9] * N
    prev = [-1] * N
    dp[0] = 0

    i_iter = range(1, N)
    if show_progress and N > 2:
        i_iter = tqdm(i_iter, desc=desc, leave=False)

    for i in i_iter:
        for k in range(i):
            seg = actions[k : i + 1]
            # reconstruct 在 segment 内用相对 waypoints：仅用 segment 末端
            pred = reconstruct_right_traj_6d(seg, waypoints=[i - k], rot_interp=rot_interp_for_dp)
            pos_err = np.linalg.norm(seg[:, :3] - pred[:, :3], axis=1).mean()
            rot_err = rot6d_geodesic_angle(seg[:, 3:9], pred[:, 3:9]).mean()
            if pos_err <= err_pos and rot_err <= err_angle and dp[k] + 1 < dp[i]:
                dp[i] = dp[k] + 1
                prev[i] = k

    # 回溯得到 waypoints（只包含末端链路）
    waypoints = []
    i = N - 1
    while i > 0 and prev[i] != -1:
        waypoints.append(i)
        i = prev[i]
    if N - 1 not in waypoints:
        waypoints.append(N - 1)
    return sorted(set(waypoints))


def split_dp_reconstruct_6d(
    actions: np.ndarray,
    err_pos: float = 0.002,
    err_angle: float = 0.01,
    show_dp_progress: bool = False,
):
    """
    actions: (T, 28) 6d(28D rot6d)
    返回结构与 split_dp_reconstruct 一致。
    """
    # ---------------- Split ----------------
    base = actions[:, 0:4]
    waist = actions[:, 4:6]
    head = actions[:, 6:8]

    # right/left：xyz + rot6d(6)，共 9 维
    right_xyz_rot = actions[:, 8:17]
    left_xyz_rot = actions[:, 18:27]

    right_finger = actions[:, 17:18]
    left_finger = actions[:, 27:28]

    # ---------------- DP waypoint selection ----------------
    base_wp = dp_scalar_waypoint_selection(base, err_pos, show_progress=show_dp_progress, desc="dp base/pos")
    waist_wp = dp_scalar_waypoint_selection(waist, err_pos, show_progress=show_dp_progress, desc="dp waist/pos")
    head_wp = dp_scalar_waypoint_selection(head, err_angle, show_progress=show_dp_progress, desc="dp head/pos")

    # 若 base/waist/head 中任一分量认为某帧为关键点，则三者都使用该帧
    # 作为统一 waypoint（取并集）。
    front_wp = sorted(set(base_wp).union(set(waist_wp)).union(set(head_wp)))

    right_wp = dp_waypoint_selection_right_6d(
        right_xyz_rot,
        err_pos=err_pos,
        err_angle=err_angle,
        show_progress=show_dp_progress,
        desc="dp right/rot6d",
    )
    left_wp = dp_waypoint_selection_right_6d(
        left_xyz_rot,
        err_pos=err_pos,
        err_angle=err_angle,
        show_progress=show_dp_progress,
        desc="dp left/rot6d",
    )

    # ---------------- Reconstruction ----------------
    base_rec = reconstruct_scalar_traj(base, front_wp)
    waist_rec = reconstruct_scalar_traj(waist, front_wp)
    head_rec = reconstruct_scalar_traj(head, front_wp)

    right_rec = reconstruct_right_traj_6d(right_xyz_rot, right_wp)
    left_rec = reconstruct_right_traj_6d(left_xyz_rot, left_wp)

    # finger 只做线性插值，并复用对应手的 waypoints
    right_finger_rec = reconstruct_scalar_traj(right_finger, right_wp)
    left_finger_rec = reconstruct_scalar_traj(left_finger, left_wp)

    # ---------------- Merge ----------------
    recon = np.zeros_like(actions)
    recon[:, 0:4] = base_rec
    recon[:, 4:6] = waist_rec
    recon[:, 6:8] = head_rec

    recon[:, 8:17] = right_rec
    recon[:, 17:18] = right_finger_rec

    recon[:, 18:27] = left_rec
    recon[:, 27:28] = left_finger_rec

    # ---------------- Error (用于调试/可视化) ----------------
    base_err, _ = trajectory_error_scalar(base, base_rec)
    waist_err, _ = trajectory_error_scalar(waist, waist_rec)
    head_err, _ = trajectory_error_scalar(head, head_rec)

    right_err, _ = trajectory_error_right_6d(right_xyz_rot, right_rec)
    left_err, _ = trajectory_error_right_6d(left_xyz_rot, left_rec)

    return {
        "reconstruction": recon,
        "waypoints": {
            "base": base_wp,
            "waist": waist_wp,
            "head": head_wp,
            "right": right_wp,
            "left": left_wp,
        },
        "error": {
            "base": base_err,
            "waist": waist_err,
            "head": head_err,
            "right": right_err,
            "left": left_err,
        },
    }

def convert_dataset_to_waypoint(src_path: str = None, dst_path: str = None):
    """
    基于 6d(28D rot6d) 的 waypoint DP 重建。
    加速策略：复制原数据目录，然后用 pyarrow 直接更新 parquet 里的 `control_origin` 列。
    """
    def load_episodes_info(meta_path: Path) -> list[dict[str, int]]:
        """
        兼容 LeRobot 2.x / 3.x episode 信息：
        - 2.x: meta/episodes.jsonl
        - 3.x: meta/episodes/chunk-xxx/file-xxx.parquet
        """
        jsonl_path = meta_path / "episodes.jsonl"
        if jsonl_path.exists():
            with open(jsonl_path, "r", encoding="utf-8") as f:
                return [json.loads(line) for line in f]

        episodes_dir = meta_path / "episodes"
        if episodes_dir.exists():
            parquet_files = sorted(glob.glob(str(episodes_dir / "**/*.parquet"), recursive=True))
            if not parquet_files:
                raise FileNotFoundError(f"未找到 episode parquet: {episodes_dir}")
            all_tables = []
            for pq_file in tqdm(parquet_files, desc="读取 episode parquet"):
                all_tables.append(pq.read_table(pq_file))
            combined = pa.concat_tables(all_tables)
            df_episodes = combined.to_pandas()
            episodes = []
            for _, row in df_episodes.iterrows():
                episodes.append(
                    {
                        "episode_index": int(row["episode_index"]),
                        "dataset_from_index": int(row["dataset_from_index"]),
                        "dataset_to_index": int(row["dataset_to_index"]),
                    }
                )
            return episodes

        raise FileNotFoundError(f"未找到 episode 信息文件: {meta_path}")

    dataset_path = Path("/home/nvidia/Documents/ZED/sim/real_robot_data/mixed_sofa_all_66_delta_action")
    src_path = Path(src_path or dataset_path)
    dst_path = Path(dst_path or (str(src_path) + "_waypoint"))
    print("Loading dataset from:", src_path)

    if dst_path.exists():
        shutil.rmtree(dst_path, ignore_errors=True)
    dst_path.mkdir(parents=True, exist_ok=True)

    # 1) copy videos + meta（避免 DataSaver 重新编码视频/生成 meta）
    videos_src = src_path / "videos"
    meta_src = src_path / "meta"
    videos_dst = dst_path / "videos"
    meta_dst = dst_path / "meta"
    if videos_src.exists():
        shutil.copytree(videos_src, videos_dst)
    if meta_src.exists():
        shutil.copytree(meta_src, meta_dst)

    # 2) read parquet numeric table（只改一列：control_origin）
    data_dir = src_path / "data"
    parquet_files = sorted(glob.glob(str(data_dir / "**/*.parquet"), recursive=True))
    if not parquet_files:
        raise FileNotFoundError(f"未找到 parquet: {data_dir}")

    all_tables: list[pa.Table] = []
    for pq_file in tqdm(parquet_files, desc="读取 parquet 表"):
        all_tables.append(pq.read_table(pq_file))
    combined_table = pa.concat_tables(all_tables)
    df = combined_table.to_pandas()

    if "control" not in df or "control_origin" not in df:
        raise KeyError("parquet 中缺少 control 或 control_origin 列")

    state_dim = len(np.array(df["control"].iloc[0], dtype=np.float64))
    N = len(df)
    control_origin_new = np.zeros((N, state_dim), dtype=np.float64)

    episodes = load_episodes_info(meta_src)
    # 预先把 control 转成 numpy，后续切片共享内存
    control_arr = np.stack(df["control"].to_list(), axis=0).astype(np.float64, copy=False)

    workers = int(os.environ.get("WAYPOINT_NUM_WORKERS", "1").strip() or "1")

    def _compute_episode(start_idx: int, end_idx: int) -> tuple[int, int, np.ndarray]:
        controls = control_arr[start_idx:end_idx]
        # 并行时避免多线程/多进度条刷屏
        result = split_dp_reconstruct_6d(
            controls,
            err_pos=0.05,
            err_angle=0.1,
            show_dp_progress=False,
        )
        wps = result.get("waypoints", {}) or {}
        base_wp = wps.get("base", [])
        waist_wp = wps.get("waist", [])
        head_wp = wps.get("head", [])
        right_wp = wps.get("right", [])
        left_wp = wps.get("left", [])
        front_wp = sorted(set(base_wp).union(set(waist_wp)).union(set(head_wp)))
        wp_counts = {
            "front": len(front_wp),
            "base": len(base_wp),
            "waist": len(waist_wp),
            "head": len(head_wp),
            "right": len(right_wp),
            "left": len(left_wp),
        }
        return start_idx, end_idx, result["reconstruction"], wp_counts

    if workers <= 1:
        wp_summaries: list[dict[str, Any]] = []
        for ep_idx, ep in enumerate(tqdm(episodes, desc="DP reconstruct per episode")):
            start_idx = ep["dataset_from_index"]
            end_idx = ep["dataset_to_index"]  # exclusive
            if end_idx <= start_idx:
                continue
            controls = control_arr[start_idx:end_idx]
            # 只对第一个 episode 开启 DP 内层进度条，避免刷屏太多
            result = split_dp_reconstruct_6d(
                controls,
                err_pos=0.2,
                err_angle=0.1,
                show_dp_progress=(ep_idx == 0),
            )
            recon = result["reconstruction"]
            control_origin_new[start_idx:end_idx, :] = recon
            wps = result.get("waypoints", {}) or {}
            base_wp = wps.get("base", [])
            waist_wp = wps.get("waist", [])
            head_wp = wps.get("head", [])
            right_wp = wps.get("right", [])
            left_wp = wps.get("left", [])
            front_wp = sorted(set(base_wp).union(set(waist_wp)).union(set(head_wp)))
            wp_counts = {
                "episode_idx": ep_idx,
                "front": len(front_wp),
                "base": len(base_wp),
                "waist": len(waist_wp),
                "head": len(head_wp),
                "right": len(right_wp),
                "left": len(left_wp),
                "len": end_idx - start_idx,
            }
            wp_summaries.append(wp_counts)
            print(
                f"[waypoints] ep#{ep_idx} T={end_idx - start_idx} "
                f"front={wp_counts['front']} (base={wp_counts['base']}, waist={wp_counts['waist']}, head={wp_counts['head']}) "
                f"right={wp_counts['right']} left={wp_counts['left']}"
            )
    else:
        valid_eps = [
            (ep["dataset_from_index"], ep["dataset_to_index"])
            for ep in episodes
            if ep["dataset_to_index"] > ep["dataset_from_index"]
        ]
        wp_summaries = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_compute_episode, s, e) for (s, e) in valid_eps]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"DP parallel ({workers} workers)"):
                s, e, recon, wp_counts = fut.result()
                control_origin_new[s:e, :] = recon
                wp_counts["len"] = e - s
                wp_summaries.append(wp_counts)

        if wp_summaries:
            front_counts = [x["front"] for x in wp_summaries]
            right_counts = [x["right"] for x in wp_summaries]
            left_counts = [x["left"] for x in wp_summaries]
            print(
                f"[waypoints] parallel summary: episodes={len(wp_summaries)} "
                f"front(mean={np.mean(front_counts):.1f}, max={np.max(front_counts)}) "
                f"right(mean={np.mean(right_counts):.1f}, max={np.max(right_counts)}) "
                f"left(mean={np.mean(left_counts):.1f}, max={np.max(left_counts)})"
            )

    # 串行模式也给个整体统计（并行模式已在上面打印）
    if workers <= 1 and wp_summaries:
        front_counts = [x["front"] for x in wp_summaries]
        right_counts = [x["right"] for x in wp_summaries]
        left_counts = [x["left"] for x in wp_summaries]
        print(
            f"[waypoints] serial summary: episodes={len(wp_summaries)} "
            f"front(mean={np.mean(front_counts):.1f}, max={np.max(front_counts)}) "
            f"right(mean={np.mean(right_counts):.1f}, max={np.max(right_counts)}) "
            f"left(mean={np.mean(left_counts):.1f}, max={np.max(left_counts)})"
        )

    # 3) 写回 parquet：只更新 control_origin 列
    df["control_origin"] = control_origin_new.tolist()

    orig_schema = all_tables[0].schema
    row_offset = 0
    out_data_dir = dst_path / "data"
    for i in tqdm(range(len(parquet_files)), desc="写回 parquet"):
        pq_file = parquet_files[i]
        t = all_tables[i]
        num_rows = t.num_rows
        rel_path = Path(pq_file).relative_to(data_dir)
        out_pq_path = out_data_dir / rel_path
        out_pq_path.parent.mkdir(parents=True, exist_ok=True)

        df_slice = df.iloc[row_offset : row_offset + num_rows].copy()
        new_table = pa.Table.from_pandas(df_slice, schema=orig_schema, preserve_index=False)
        pq.write_table(new_table, str(out_pq_path))
        row_offset += num_rows

    # 4) 更新 stats.json（仅 control_origin 的统计量）
    stats_path = meta_dst / "stats.json"
    if stats_path.exists():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
            ctrl_stats = stats.get("control_origin", None)
            if ctrl_stats is not None:
                ctrl_stats["count"] = [int(N)]
                ctrl_stats["min"] = control_origin_new.min(axis=0).astype(float).tolist()
                ctrl_stats["max"] = control_origin_new.max(axis=0).astype(float).tolist()
                ctrl_stats["mean"] = control_origin_new.mean(axis=0).astype(float).tolist()
                ctrl_stats["std"] = control_origin_new.std(axis=0).astype(float).tolist()

                def _q(q: float) -> list[float]:
                    return np.quantile(control_origin_new, q, axis=0).astype(float).tolist()

                # LeRobot 默认用这些分位点
                ctrl_stats["q01"] = _q(0.01)
                ctrl_stats["q10"] = _q(0.10)
                ctrl_stats["q50"] = _q(0.50)
                ctrl_stats["q90"] = _q(0.90)
                ctrl_stats["q99"] = _q(0.99)

                stats["control_origin"] = ctrl_stats
                with open(stats_path, "w", encoding="utf-8") as f:
                    json.dump(stats, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[WARN] 更新 control_origin stats.json 失败：{e}")

    print("Saved waypoint dataset to:", dst_path)
# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    convert_dataset_to_waypoint()

    # T = 120
    # actions = []
    # for i in tqdm(range(min(len(dataset), T))):
    #     frame = dataset[i]
    #     state = frame['observation.state']
    #     control = frame['control']
    #     actions.append(state)
    # actions = np.array(actions)

    # result = split_dp_reconstruct(actions)

    # print("\nWaypoints:")
    # for k,v in result["waypoints"].items():
    #     print(k, len(v))

    # print("\nError:")
    # for k,v in result["error"].items():
    #     print(k, v)

    # visualize_hands(
    #     actions,
    #     result["reconstruction"],
    #     result["waypoints"]["right"],
    #     result["waypoints"]["left"],
    # )

