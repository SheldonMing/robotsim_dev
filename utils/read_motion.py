import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import scipy
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2

import numpy as np
from scipy.spatial.transform import Rotation as R

def angle_vs_xoz_with_offset(spine2, spine3, offset_rotation, degrees=True, signed=True):
    """
    返回:
      angle: vertical angle（相对于 XOZ，已加入 offset）
      direction: 'forward' / 'backward' / 'orthogonal'
      forwardness: 数值（>0 forward, <0 backward）
    """

    # ===== 1. 加载 offset rotation =====
    if isinstance(offset_rotation, R):
        R_offset = offset_rotation
    else:
        offset_rotation = np.asarray(offset_rotation, float)
        if offset_rotation.shape == (4,):      # 四元数
            R_offset = R.from_quat(offset_rotation)
        elif offset_rotation.shape == (3,):    # 欧拉角 xyz
            R_offset = R.from_euler("xyz", offset_rotation)
        else:
            raise ValueError("offset_rotation 必须是四元数(4) 或 欧拉角(3) 或 Rotation 对象")

    # ===== 2. 计算向量 =====
    v = np.asarray(spine3, dtype=float) - np.asarray(spine2, dtype=float)
    if np.allclose(v, 0):
        raise ValueError("spine2 == spine3，无法定义方向")

    # ===== 3. 转到 offset 坐标系 =====
    v2 = R_offset.inv().apply(v)   # offset 成为新的正向参考
    vx, vy, vz = v2

    # ===== 4. 计算 XOZ 垂直角度 =====
    horiz = np.hypot(vx, vz)
    angle_rad = np.arctan2(vy, horiz)

    if not signed:
        angle_rad = abs(angle_rad)

    # ===== 5. 判断前/后方向 =====
    # 在偏移后的坐标系中，“前方” 就是 +X
    forwardness = vx               # 核心：在 offset 坐标系前向就是 X 轴
    if forwardness > 1e-6:
        direction = "forward"
    elif forwardness < -1e-6:
        direction = "backward"
    else:
        direction = "orthogonal"   # 垂直（左右）

    # ===== 6. 返回 =====
    if degrees:
        angle = np.degrees(angle_rad)
    else:
        angle = angle_rad

    return angle, direction, forwardness

joint_names = [
    "Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee",
    "Spine2", "Left_Ankle", "Right_Ankle", "Spine3", "Left_Foot", "Right_Foot",
    "Neck", "Left_Collar", "Right_Collar", "Head", "Left_Shoulder", "Right_Shoulder",
    "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist", "Left_Hand", "Right_Hand"
]

def read_action_csv(csv_file, joint_names=joint_names):
    """
    读取每个关节：
    - 位置:   *_px, *_py, *_pz   → 3 维
    - 四元数: *_qx, *_qy, *_qz, *_qw → 转换为 Euler (xyz) → 3 维

    返回:
        numpy array, shape = (N, 24, 6)
        每个元素 = [x, y, z, roll, pitch, yaw]
    """

    rows = []

    with open(csv_file, newline='') as f:
        reader = csv.DictReader(f)

        for row in reader:
            frame_data = []

            for jname in joint_names:
                # -------- 位置 --------
                px = float(row[f"{jname}_px"])
                py = float(row[f"{jname}_py"])
                pz = float(row[f"{jname}_pz"])

                pos = np.array([px, py, pz], dtype=float)

                # -------- 四元数 → Euler --------
                qx = float(row[f"{jname}_qx"])
                qy = float(row[f"{jname}_qy"])
                qz = float(row[f"{jname}_qz"])
                qw = float(row[f"{jname}_qw"])

                quat = np.array([qx, qy, qz, qw], dtype=float)

                # 这里输出 (roll, pitch, yaw)，单位：弧度
                # rpy = R.from_quat(quat).as_euler("xyz", degrees=False)

                # 合并位置 + 欧拉角 = (6,)
                part = np.concatenate([pos, quat])

                frame_data.append(part)

            rows.append(frame_data)

    return np.asarray(rows)  # shape: (N, 24, 6)

def remove_duplicate_frames(arr, tol=1e-6):
    """
    arr: (N, 24, 6)
    tol: 浮点容差
    
    返回:
        unique_arr: 去重后的数组
        indices: 被保留的帧索引（可用于同步其他数据）
    """
    # 将每帧展平 → (N, 144)
    flat = arr.reshape(arr.shape[0], -1)

    # 四舍五入防止浮点误差
    flat_rounded = np.round(flat / tol).astype(np.int64)

    # 获取 unique
    _, indices = np.unique(flat_rounded, axis=0, return_index=True)

    indices = np.sort(indices)
    return arr[indices], indices

def save_action_csv(filename: str, arr: np.ndarray, joint_names):
    """
    保存 (M, 24, 7) 的数组为 CSV。
    每个关节顺序: px, py, pz, qx, qy, qz, qw
    """
    arr = np.asarray(arr)
    # 尝试 reshape 如果用户传入平展数据
    if arr.ndim == 2:
        # 可能是 (M, 24*7)
        M, K = arr.shape
        if K == len(joint_names) * 7:
            arr = arr.reshape(M, len(joint_names), 7)
        else:
            raise ValueError(f"2D array 列数 {K} 无法 reshape 为 (M, {len(joint_names)}, 7)")

    if arr.ndim != 3 or arr.shape[1] != len(joint_names) or arr.shape[2] != 7:
        raise ValueError("arr 必须具有形状 (M, 24, 7) 或 (M, 24*7)")

    header = []
    for j in joint_names:
        header += [
            f"{j}_px", f"{j}_py", f"{j}_pz",
            f"{j}_qx", f"{j}_qy", f"{j}_qz", f"{j}_qw"
        ]

    with open(filename, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for frame in arr:  # frame: (24,7)
            writer.writerow(frame.reshape(-1))

def load_action_csv(csv_file: str, n_joints: int = 24, feat_per_joint: int = 7, skip_header: bool = True) -> np.ndarray:
    """
    从 CSV 读取并返回 shape (N, n_joints, feat_per_joint) 的 numpy 数组。
    假设列顺序与 save_action_quat_csv 一致。
    """
    data = []
    with open(csv_file, newline='') as f:
        reader = csv.reader(f)
        if skip_header:
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError("CSV 文件为空")
        for row in reader:
            # 忽略空行
            if len(row) == 0 or all(c.strip() == "" for c in row):
                continue
            # 转成 float
            vals = []
            for c in row:
                s = c.strip()
                if s == "":
                    vals.append(np.nan)
                else:
                    try:
                        vals.append(float(s))
                    except:
                        # 非数字的用 NaN 填充
                        vals.append(np.nan)
            data.append(vals)

    if len(data) == 0:
        return np.zeros((0, n_joints, feat_per_joint))

    arr_flat = np.array(data, dtype=float)  # (N, K)
    N, K = arr_flat.shape
    expected = n_joints * feat_per_joint
    if K != expected:
        raise ValueError(f"CSV 列数 ({K}) 不等于 n_joints*feat_per_joint = {expected}. 请检查文件或调整参数.")

    return arr_flat.reshape(N, n_joints, feat_per_joint)
            
def visualize_frame_3d(frame, joint_names=None):
    """
    frame: shape = (24, 6)
    joint_names: 可选，长度 24 的字符串列表
    """

    pts = frame[:, :3]  # 取 px, py, pz
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")

    # 画点
    ax.scatter(x, y, z, s=60, c='red')

    # 连线（可选，可加可不加）
    # 根据人体拓扑结构画线段
    connections = [
        (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),  # 躯干到头部
        (6, 1), (1, 4), (4, 7), (7, 10),             # 左腿
        (6, 2), (2, 5), (5, 8), (8, 11),             # 右腿
        (9, 13), (13, 16), (16, 19), (19, 22),       # 左臂
        (9, 14), (14, 17), (17, 20), (20, 23)        # 右臂
    ]
    for c in connections:
        ax.plot([x[c[0]], x[c[1]]],
                [y[c[0]], y[c[1]]],
                [z[c[0]], z[c[1]]], c='blue')

    # 标名字（可选）
    if joint_names:
        for i, name in enumerate(joint_names):
            ax.text(x[i], y[i], z[i], name, fontsize=8)

    # 设置坐标轴比例一致（重要）
    max_range = np.ptp(pts, axis=0).max()
    mid = pts.mean(axis=0)
    ax.set_xlim(mid[0] - max_range/2, mid[0] + max_range/2)
    ax.set_ylim(mid[1] - max_range/2, mid[1] + max_range/2)
    ax.set_zlim(mid[2] - max_range/2, mid[2] + max_range/2)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    ax.set_title("3D Skeleton Visualization")

    plt.show()
    
def render_skeleton_frame(frame, joint_names=None, fig_size=(6, 6)):
    pts = frame[:, :3]   # pos only
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    fig = plt.figure(figsize=fig_size)
    ax = fig.add_subplot(111, projection="3d")

    # Scatter
    ax.scatter(x, y, z, s=40, c='red')

    # Body connections
    connections = [
        (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),  # body
        (6, 1), (1, 4), (4, 7), (7, 10),             # left leg
        (6, 2), (2, 5), (5, 8), (8, 11),             # right leg
        (9, 13), (13, 16), (16, 19), (19, 22),       # left arm
        (9, 14), (14, 17), (17, 20), (20, 23)        # right arm
    ]

    for c in connections:
        ax.plot([x[c[0]], x[c[1]]],
                [y[c[0]], y[c[1]]],
                [z[c[0]], z[c[1]]],
                c='blue')

    # Name labels
    if joint_names:
        for i, name in enumerate(joint_names):
            ax.text(x[i], y[i], z[i], name, fontsize=6)

    # Keep fixed axis scale
    max_range = np.ptp(pts, axis=0).max()
    mid = pts.mean(axis=0)
    ax.set_xlim(mid[0] - max_range/2, mid[0] + max_range/2)
    ax.set_ylim(mid[1] - max_range/2, mid[1] + max_range/2)
    ax.set_zlim(mid[2] - max_range/2, mid[2] + max_range/2)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    # 把 Matplotlib 图转成 numpy 图像
    fig.canvas.draw()
    canvas = fig.canvas
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())      # (H,W,4)
    img = rgba[:, :, :3].copy()                  # 取 RGB
    plt.close(fig)
    return img


# =====================================
# 把所有帧写成视频
# fps: 30 or 60 都可以
# =====================================
def save_action_video(frames, out_file="skeleton.mp4", fps=30, joint_names=None):
    # 先渲染第一帧来确定分辨率
    ax.view_init(elev=30, azim=45)

    img0 = render_skeleton_frame(frames[0], joint_names)
    height, width, _ = img0.shape

    # 视频编码器：mp4v 或 XVID
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_file, fourcc, fps, (width, height))

    # 写入第一帧
    writer.write(cv2.cvtColor(img0, cv2.COLOR_RGB2BGR))

    # 写剩余帧
    for i in range(1, len(frames)):
        img = render_skeleton_frame(frames[i], joint_names)
        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        if i % 50 == 0:
            print(f"[info] 写入第 {i}/{len(frames)} 帧")

    writer.release()
    print(f"[DONE] 视频已保存到：{out_file}")
    
def plot_distance_over_time(action, joint_a=22, joint_b=9):
    # 取出两点的坐标 (N, 3)
    p_a = action[:, joint_a, :3]
    p_b = action[:, joint_b, :3]
    
    # 欧氏距离 (N,)
    dist = np.linalg.norm(p_a - p_b, axis=1)
    
    # 时间轴
    t = np.arange(len(dist))

    # 绘图
    plt.figure(figsize=(10,4))
    plt.plot(t, dist)
    plt.title(f"Distance between joint {joint_a} and joint {b}")
    plt.xlabel("Frame")
    plt.ylabel("Distance")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ====================
# 使用你的 CSV 路径
# ====================
# if __name__ == "__main__":
#     csv_file = "assets/body_tracking_data.csv"
#     action = read_action_csv(csv_file)
#     action_less = remove_duplicate_frames(action)[0]
#     print(action.shape)  # (N, 24, 6)
#     print(action_less.shape)  # (M, 24, 6)
#     # 保存去重后的动作
#     save_action_csv("assets/body_tracking_data_dedup.csv", action_less, joint_names)


if __name__ == "__main__":
    csv_file = "assets/body_tracking_data_dedup.csv"
    action = load_action_csv(csv_file)
    print(action.shape)  # (M, 24, 7)
    # save_action_video(action, out_file="skeleton_video.mp4", fps=30, joint_names=joint_names)