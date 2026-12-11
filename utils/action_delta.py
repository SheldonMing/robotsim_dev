"""增量动作（delta action）核心数学库。

约定：线性量（位置/底盘/腰头）用相邻帧相减；旋转用相对旋转 R_delta = R_t·R_{t-1}⁻¹，
还原时左乘 R_target = R_delta·R_prev。四元数统一 wxyz，6D 旋转取旋转矩阵前两列。
24 维协议见 envs/env.py；28 维为其 6D 旋转变体（7 维位姿 → 9 维 xyz+rot6d）。
"""
from scipy.spatial.transform import Rotation as R
import numpy as np
import torch

# 28 维 6D 位姿中两个夹爪的维度索引（不参与最近点距离计算）
GRIPPER_DIMS_28 = (17, 27)

def quat_delta_log(q_t, q_t_1):
    """
    计算两个四元数的相对旋转，并返回四元数（四维数）
    Args:
        q_t: 当前时刻四元数 [qw, qx, qy, qz]
        q_t_1: 上一时刻四元数 [qw, qx, qy, qz]
    Returns:
        q_delta: 相对旋转四元数 [qw, qx, qy, qz]（四维数）
    """
    # 1. 转换输入格式：[qw, qx, qy, qz] → scipy要求的 [x, y, z, w]
    R_t = R.from_quat([q_t[1], q_t[2], q_t[3], q_t[0]])
    R_prev = R.from_quat([q_t_1[1], q_t_1[2], q_t_1[3], q_t_1[0]])
    
    # 2. 计算相对旋转：R_delta = R_t * R_prev⁻¹（从t-1到t的旋转）
    R_delta = R_t * R_prev.inv()
    
    # 3. 转换为scipy格式四元数 [x, y, z, w]
    q_delta_scipy = R_delta.as_quat()
    
    # 4. 转换为输入一致的格式 [qw, qx, qy, qz]（四维数）
    q_delta = [
        q_delta_scipy[3],  # qw
        q_delta_scipy[0],  # qx
        q_delta_scipy[1],  # qy
        q_delta_scipy[2]   # qz
    ]
    
    return np.array(q_delta)

def compute_action(state_t, state_t_1):
    """相邻帧状态 → 24 维增量动作：线性相减、四元数取相对旋转、扳机保留绝对值"""
    action = np.zeros(24)  # 统一为24维，与state维度一致

    # ---------- 1. 直接相减（线性增量） ----------
    # base + waist + head (8维)
    action[0:8] = state_t[0:8] - state_t_1[0:8]

    # right hand position (3维)
    action[8:11] = state_t[8:11] - state_t_1[8:11]

    # left hand position (3维) - 统一为16:19
    action[16:19] = state_t[16:19] - state_t_1[16:19]

    # ✅ 修正1：删除覆盖增量的代码（核心错误）
    action[15] = state_t[15]  
    action[23] = state_t[23]  # 预留维度赋值（无冲突）

    # ---------- 2. quaternion（SO(3) 相对旋转） ----------
    # right hand (4维)
    action[11:15] = quat_delta_log(
        state_t[11:15],
        state_t_1[11:15],
    )

    # left hand (4维) - 统一为19:23
    action[19:23] = quat_delta_log(
        state_t[19:23],
        state_t_1[19:23],
    )

    return action

def apply_action_to_state(state_prev, action):
    """
    根据 action 计算 target state:
      target = state_prev + action
    对 linear 部分直接相加，quaternion 部分用旋转组合
    
    state_prev: (24,) 当前帧状态
    action: (24,) Δstate (compute_action 输出)
    
    返回:
        target_state: (24,) 下一帧状态
    """
    target = np.zeros(24)  # 与输入维度一致
    # 全零动作视为"原地不动"：旋转增量补单位四元数，避免零范数
    if np.all(action == 0):
        action[11] = action[19] = 1

    # ---------- 1. 线性部分直接相加 ----------
    target[0:8]   = state_prev[0:8] + action[0:8]      # base + waist + head
    target[8:11]  = state_prev[8:11] + action[8:11]    # right hand pos
    target[16:19] = state_prev[16:19] + action[16:19]  # left hand pos（索引对齐）

    # ---------- 2. quaternion 部分（优化索引可读性） ----------
    # right hand quat
    q_prev_r = state_prev[11:15]  # [qw, qx, qy, qz]
    R_prev_r = R.from_quat([q_prev_r[1], q_prev_r[2], q_prev_r[3], q_prev_r[0]])
    
    q_delta_r = action[11:15]
    R_delta_r = R.from_quat([q_delta_r[1], q_delta_r[2], q_delta_r[3], q_delta_r[0]])
    
    # 旋转组合：增量左乘（世界系下的旋转增量）
    R_target_r = R_delta_r * R_prev_r
    q_target_r = R_target_r.as_quat()  # [x, y, z, w]
    target[11:15] = [q_target_r[3], q_target_r[0], q_target_r[1], q_target_r[2]]

    # left hand quat
    q_prev_l = state_prev[19:23]
    R_prev_l = R.from_quat([q_prev_l[1], q_prev_l[2], q_prev_l[3], q_prev_l[0]])
    
    q_delta_l = action[19:23]
    R_delta_l = R.from_quat([q_delta_l[1], q_delta_l[2], q_delta_l[3], q_delta_l[0]])
    
    R_target_l = R_delta_l * R_prev_l
    q_target_l = R_target_l.as_quat()
    target[19:23] = [q_target_l[3], q_target_l[0], q_target_l[1], q_target_l[2]]

    # ✅ 修正2：安全归一化（避免除零错误）
    def safe_normalize(quat):
        norm = np.linalg.norm(quat)
        return quat / norm if norm > 1e-8 else quat  # 极小值时直接返回原数
    
    target[11:15] = safe_normalize(target[11:15])
    target[19:23] = safe_normalize(target[19:23])
    # 扳机为绝对量，直接透传
    target[15] = action[15]
    target[23] = action[23]

    return target

def compute_arm_action(state_t, state_t_1):
    """16 维纯双臂版增量动作（右手 0:7，左手 8:15，扳机 7/15），逻辑同 compute_action"""
    action = np.zeros(16)  # 统一为16维，与state维度一致

    # ---------- 1. 直接相减（线性增量） ----------
    # right hand position (3维)
    action[0:3] = state_t[0:3] - state_t_1[0:3]

    # left hand position (3维) - 统一为16:19
    action[8:11] = state_t[8:11] - state_t_1[8:11]

    # ✅ 修正1：删除覆盖增量的代码（核心错误）
    action[7] = state_t[7]  
    action[15] = state_t[15]  # 预留维度赋值（无冲突）

    # ---------- 2. quaternion（SO(3) 相对旋转） ----------
    # right hand (4维)
    action[3:7] = quat_delta_log(
        state_t[3:7],
        state_t_1[3:7],
    )

    # left hand (4维) - 统一为19:23
    action[11:15] = quat_delta_log(
        state_t[11:15],
        state_t_1[11:15],
    )

    return action

def apply_arm_action_to_state(state_prev, action):
    """
    根据 action 更新 state，得到下一帧 state
    线性部分直接相加，四元数部分用旋转组合
    
    state_prev: (16,) 或 (24,) 当前帧状态
    action: (16,) 或 (24,) Δstate (compute_arm_action 输出)
    
    返回:
        target_state: 下一帧状态
    """
    target = state_prev.copy()
    
    # ---------- 1. 线性部分 ----------
    # 右手位置
    target[0:3] = state_prev[0:3] + action[0:3]
    # 左手位置
    target[8:11] = state_prev[8:11] + action[8:11]
    # 其他保留或直接赋值（如果有的话）
    target[7] = action[7]
    target[15] = action[15]

    # ---------- 2. 四元数部分 ----------
    # 右手 quat
    q_prev_r = state_prev[3:7]  # [w, x, y, z]
    q_delta_r = action[3:7]
    # 转 scipy 格式 [x, y, z, w]
    R_prev_r = R.from_quat([q_prev_r[1], q_prev_r[2], q_prev_r[3], q_prev_r[0]])
    R_delta_r = R.from_quat([q_delta_r[1], q_delta_r[2], q_delta_r[3], q_delta_r[0]])
    R_target_r = R_delta_r * R_prev_r
    q_target_r = R_target_r.as_quat()
    target[3:7] = [q_target_r[3], q_target_r[0], q_target_r[1], q_target_r[2]]

    # 左手 quat
    # q_prev_l = state_prev[11:15]
    # q_delta_l = action[11:15]
    # R_prev_l = R.from_quat([q_prev_l[1], q_prev_l[2], q_prev_l[3], q_prev_l[0]])
    # R_delta_l = R.from_quat([q_delta_l[1], q_delta_l[2], q_delta_l[3], q_delta_l[0]])
    # R_target_l = R_delta_l * R_prev_l
    # q_target_l = R_target_l.as_quat()
    # target[11:15] = [q_target_l[3], q_target_l[0], q_target_l[1], q_target_l[2]]

    # ---------- 3. 安全归一化 ----------
    def safe_normalize(quat):
        norm = np.linalg.norm(quat)
        return quat / norm if norm > 1e-8 else quat
    
    target[3:7] = safe_normalize(target[3:7])
    target[11:15] = safe_normalize(target[11:15])

    return target

def build_target_control_sequence(action_sequence, current_state):
    """
    根据起始状态 current_state 和 action_sequence 累加生成 state_sequence
    
    action_sequence: (T, 16) 或 (T,24) Δstate
    current_state: (16,) 或 (24,) 起始 state
    
    返回:
        state_sequence: (T, 16) 或 (T,24) 累加后的 state
    """
    T = action_sequence.shape[0]
    state_sequence = np.zeros((T, current_state.shape[0]), dtype=np.float32)
    
    prev_state = current_state.copy()
    for t in range(T):
        # 累加 action -> 下一帧 state
        next_state = apply_arm_action_to_state(prev_state, action_sequence[t])
        state_sequence[t] = next_state
        prev_state = next_state  # 更新上一帧
    
    return state_sequence


def merge_delta_action(delta_action, current_state):
    next_state = apply_action_to_state(current_state, delta_action)
    return next_state
    ...
def build_robot_target_control_sequence(action_sequence, current_state):
    """
    根据起始状态 current_state 和 action_sequence 累加生成 state_sequence
    
    action_sequence: (T, 16) 或 (T,24) Δstate
    current_state: (16,) 或 (24,) 起始 state
    
    返回:
        state_sequence: (T, 16) 或 (T,24) 累加后的 state
    """
    T = action_sequence.shape[0]
    state_sequence = np.zeros((T, current_state.shape[0]), dtype=np.float32)
    
    prev_state = current_state.copy()
    for t in range(T):
        # 累加 action -> 下一帧 state
        next_state = apply_action_to_state(prev_state, action_sequence[t])
        state_sequence[t] = next_state
        prev_state = next_state  # 更新上一帧
    
    return state_sequence

def build_robot_target_control_sequence_nosum(action_sequence, current_state):
    """
    根据起始状态 current_state 和 action_sequence 直接相加生成 state_sequence
    
    action_sequence: (T, 16) 或 (T,24) Δstate
    current_state: (16,) 或 (24,) 起始 state
    
    返回:
        state_sequence: (T, 16) 或 (T,24) 累加后的 state
    """
    T = action_sequence.shape[0]
    state_sequence = np.zeros((T, current_state.shape[0]), dtype=np.float32)
    
    for t in range(T):
        # 直接相加 action -> 下一帧 state
        state_sequence[t] = apply_action_to_state(current_state, action_sequence[t])
    
    return state_sequence

def origin2rot6d(origin_state):
    """24 维（四元数位姿）→ 28 维（6D 旋转位姿），供模型输入/输出表示转换"""
    control_6d = np.zeros(28)
    control_6d[:8] = origin_state[:8]
    control_6d[8:17] = xyz_wxyz_to_xyz_rot6d(origin_state[8:15])
    control_6d[17] = origin_state[15]
    control_6d[18:27] = xyz_wxyz_to_xyz_rot6d(origin_state[16:23])
    control_6d[27] = origin_state[23]
    return control_6d

def rot6d2origin(rot6d_state):
    """28 维（6D）→ 24 维（四元数），origin2rot6d 的逆变换"""
    origin_state = np.zeros(24)
    origin_state[:8] = rot6d_state[:8]
    origin_state[8:15] = xyz_rot6d_to_xyz_wxyz(rot6d_state[8:17])
    origin_state[15] = rot6d_state[17]
    origin_state[16:23] = xyz_rot6d_to_xyz_wxyz(rot6d_state[18:27])
    origin_state[23] = rot6d_state[27]
    return origin_state


def rot6d2origin_batch(rot6d_states: np.ndarray) -> np.ndarray:
    """
    将一批 28D rot6d 状态 (T, 28) 按 rot6d2origin 逻辑转换为 (T, 24)。
    典型用法：输入形状为 (32, 28)，输出为 (32, 24)。
    """
    rot6d_states = np.asarray(rot6d_states)
    assert rot6d_states.ndim == 2 and rot6d_states.shape[1] == 28, "rot6d_states 必须是形状 (T, 28)"

    T = rot6d_states.shape[0]
    origin_states = np.zeros((T, 24), dtype=rot6d_states.dtype)

    origin_states[:, :8] = rot6d_states[:, :8]
    origin_states[:, 8:15] = xyz_rot6d_to_xyz_wxyz(rot6d_states[:, 8:17])
    origin_states[:, 15] = rot6d_states[:, 17]
    origin_states[:, 16:23] = xyz_rot6d_to_xyz_wxyz(rot6d_states[:, 18:27])
    origin_states[:, 23] = rot6d_states[:, 27]

    return origin_states

def rot6d_to_matrix(rot6d):
    """6D → 旋转矩阵：Gram-Schmidt 正交化前两列，第三列叉积补全"""
    rot6d = np.asarray(rot6d)
    r1 = rot6d[..., 0:3]
    r2 = rot6d[..., 3:6]

    b1 = r1 / np.linalg.norm(r1, axis=-1, keepdims=True)

    # r2 减去在 b1 上的投影后归一化，保证正交
    proj = np.sum(b1 * r2, axis=-1, keepdims=True)
    b2 = r2 - proj * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)

    b3 = np.cross(b1, b2)

    return np.stack([b1, b2, b3], axis=-1)


def matrix_to_rot6d(R):
    """旋转矩阵 → 6D：直接取前两列（第三列可由叉积恢复，无需存储）"""
    return np.concatenate([R[:, 0], R[:, 1]], axis=-1)

def rot6d_delta(a_6d, b_6d):
    """
    计算 R_delta = R_a @ R_b^T
    """
    Ra = rot6d_to_matrix(a_6d)
    Rb = rot6d_to_matrix(b_6d)
    R_delta = Ra @ Rb.T
    return matrix_to_rot6d(R_delta)

def compute_action_6d(state_t, state_t_1):
    """28 维 6D 版增量动作，逻辑同 compute_action（旋转部分改用矩阵相对旋转）"""
    action = np.zeros(28)

    # ---------- 1. 线性增量 ----------
    action[0:8] = state_t[0:8] - state_t_1[0:8]

    # right xyz
    action[8:11] = state_t[8:11] - state_t_1[8:11]

    # left xyz
    action[18:21] = state_t[18:21] - state_t_1[18:21]

    # ---------- 2. 6D rotation delta ----------

    # right hand
    action[11:17] = rot6d_delta(
        state_t[11:17],
        state_t_1[11:17],
    )

    # left hand
    action[21:27] = rot6d_delta(
        state_t[21:27],
        state_t_1[21:27],
    )
    action[17] = state_t[17]
    action[27] = state_t[27]

    return action

def apply_action_to_state_6d(state_prev, action):
    """
    6D 版本：
    target = state_prev + action
    线性直接加
    旋转使用 SO(3) 组合
    """

    target = np.zeros(28)

    # ---------- 1. 线性部分 ----------
    target[0:8]   = state_prev[0:8] + action[0:8]
    target[8:11]  = state_prev[8:11] + action[8:11]
    target[18:21] = state_prev[18:21] + action[18:21]

    # ---------- 2. 6D rotation 部分 ----------

    def apply_rot6d(prev_6d, delta_6d):
        R_prev = rot6d_to_matrix(prev_6d)
        R_delta = rot6d_to_matrix(delta_6d)

        # ⚠ 关键：delta 左乘
        R_target = R_delta @ R_prev

        return matrix_to_rot6d(R_target)

    # right hand
    target[11:17] = apply_rot6d(
        state_prev[11:17],
        action[11:17]
    )

    # left hand
    target[21:27] = apply_rot6d(
        state_prev[21:27],
        action[21:27]
    )
    target[17] = action[17]
    target[27] = action[27]

    return target

def xyz_wxyz_to_xyz_rot6d(xyz_wxyz: np.ndarray) -> np.ndarray:
    """
    输入:
        xyz_wxyz: shape (..., 7)
                  [x, y, z, qw, qx, qy, qz]  (wxyz)

    输出:
        xyz_rot6d: shape (..., 9)
                   [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z]
    """

    xyz_wxyz = np.asarray(xyz_wxyz)
    assert xyz_wxyz.shape[-1] == 7, "Input must be [...,7] (xyz + wxyz)"

    xyz = xyz_wxyz[..., :3]
    qw, qx, qy, qz = np.moveaxis(xyz_wxyz[..., 3:], -1, 0)

    # ---------- 1. quat 归一化 ----------
    norm = np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz) + 1e-8
    qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm

    # ---------- 2. quat → rotation matrix ----------
    R00 = 1 - 2*(qy*qy + qz*qz)
    R01 = 2*(qx*qy - qz*qw)
    R02 = 2*(qx*qz + qy*qw)

    R10 = 2*(qx*qy + qz*qw)
    R11 = 1 - 2*(qx*qx + qz*qz)
    R12 = 2*(qy*qz - qx*qw)

    R20 = 2*(qx*qz - qy*qw)
    R21 = 2*(qy*qz + qx*qw)
    R22 = 1 - 2*(qx*qx + qy*qy)

    # ---------- 3. 取前两列 → rot6d ----------
    r1 = np.stack([R00, R10, R20], axis=-1)
    r2 = np.stack([R01, R11, R21], axis=-1)

    rot6d = np.concatenate([r1, r2], axis=-1)

    # ---------- 4. 拼回 xyz ----------
    xyz_rot6d = np.concatenate([xyz, rot6d], axis=-1)

    return xyz_rot6d


def xyz_rot6d_to_xyz_wxyz(xyz_rot6d: np.ndarray) -> np.ndarray:
    """
    反函数：xyz_rot6d → xyz_wxyz

    输入:
        xyz_rot6d: shape (..., 9)
                   [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z]
                   (r1/r2 为旋转矩阵前两列)

    输出:
        xyz_wxyz: shape (..., 7)
                  [x, y, z, qw, qx, qy, qz]  (wxyz)
    """
    xyz_rot6d = np.asarray(xyz_rot6d, dtype=np.float64)
    assert xyz_rot6d.shape[-1] == 9, "Input must be [...,9] (xyz + rot6d)"

    xyz = xyz_rot6d[..., :3]
    r1 = xyz_rot6d[..., 3:6]   # (..., 3)
    r2 = xyz_rot6d[..., 6:9]   # (..., 3)

    # ---------- 1. 用第三列 r3 = r1 × r2 恢复旋转矩阵 ----------
    r3 = np.cross(r1, r2, axis=-1)
    # 可选：对退化情况做归一化（前向里 r1,r2 已单位正交，这里一般无需）
    r1_norm = np.linalg.norm(r1, axis=-1, keepdims=True) + 1e-8
    r1 = r1 / r1_norm
    r2 = r2 - (np.sum(r2 * r1, axis=-1, keepdims=True) * r1)
    r2_norm = np.linalg.norm(r2, axis=-1, keepdims=True) + 1e-8
    r2 = r2 / r2_norm
    r3 = np.cross(r1, r2, axis=-1)

    # R: (..., 3, 3)，列分别为 r1, r2, r3
    R = np.stack([r1, r2, r3], axis=-1)

    # ---------- 2. 旋转矩阵 → 四元数 (w,x,y,z)，数值稳定分支 ----------
    R00, R01, R02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    R10, R11, R12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    R20, R21, R22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    trace = R00 + R11 + R22

    # 各分支的 s 与 qw,qx,qy,qz（避免除零用 1e-8）
    s0 = 0.5 / (np.sqrt(trace + 1.0) + 1e-8)
    w0 = 0.25 / (s0 + 1e-8)
    x0 = (R21 - R12) * s0
    y0 = (R02 - R20) * s0
    z0 = (R10 - R01) * s0

    s1 = 2.0 * np.sqrt(np.clip(1.0 + R00 - R11 - R22, 1e-8, None))
    w1 = (R21 - R12) / (s1 + 1e-8)
    x1 = 0.25 * s1
    y1 = (R01 + R10) / (s1 + 1e-8)
    z1 = (R02 + R20) / (s1 + 1e-8)

    s2 = 2.0 * np.sqrt(np.clip(1.0 + R11 - R00 - R22, 1e-8, None))
    w2 = (R02 - R20) / (s2 + 1e-8)
    x2 = (R01 + R10) / (s2 + 1e-8)
    y2 = 0.25 * s2
    z2 = (R12 + R21) / (s2 + 1e-8)

    s3 = 2.0 * np.sqrt(np.clip(1.0 + R22 - R00 - R11, 1e-8, None))
    w3 = (R10 - R01) / (s3 + 1e-8)
    x3 = (R02 + R20) / (s3 + 1e-8)
    y3 = (R12 + R21) / (s3 + 1e-8)
    z3 = 0.25 * s3

    mask0 = trace > 0
    mask1 = (~mask0) & (R00 > R11) & (R00 > R22)
    mask2 = (~mask0) & (~mask1) & (R11 > R22)
    mask3 = (~mask0) & (~mask1) & (~mask2)

    w = np.where(mask0, w0, np.where(mask1, w1, np.where(mask2, w2, w3)))
    x = np.where(mask0, x0, np.where(mask1, x1, np.where(mask2, x2, x3)))
    y = np.where(mask0, y0, np.where(mask1, y1, np.where(mask2, y2, y3)))
    z = np.where(mask0, z0, np.where(mask1, z1, np.where(mask2, z2, z3)))

    # 归一化
    qnorm = np.sqrt(w * w + x * x + y * y + z * z) + 1e-8
    qw, qx, qy, qz = w / qnorm, x / qnorm, y / qnorm, z / qnorm

    xyz_wxyz = np.concatenate([xyz, qw[..., np.newaxis], qx[..., np.newaxis], qy[..., np.newaxis], qz[..., np.newaxis]], axis=-1)
    return xyz_wxyz


import numpy as np

def find_binary_change_indices(arr, pos, return_type="both"):
    """
    找到 numpy 数组在指定位置上 0/1 变化的 index
    
    参数:
        arr : np.ndarray
            输入数组 (第0维通常是时间/序列)
        pos : tuple
            固定位置，例如:
                (5,)        -> arr[:, 5]
                (3, 2)      -> arr[:, 3, 2]
        return_type : str
            "both" : 返回所有变化
            "rise" : 只返回 0->1
            "fall" : 只返回 1->0

    返回:
        np.ndarray : 变化发生的 index
    """

    # 取出该位置随时间变化的序列
    seq = arr[(slice(None),) + tuple(pos)].astype(int)

    # 计算相邻差分
    diff = np.diff(seq)

    if return_type == "both":
        idx = np.where(diff != 0)[0] + 1
    elif return_type == "rise":
        idx = np.where(diff == 1)[0] + 1
    elif return_type == "fall":
        idx = np.where(diff == -1)[0] + 1
    else:
        raise ValueError("return_type must be 'both', 'rise', or 'fall'")

    return idx


def find_nearest_point_in_chunk(point: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """
    在 chunk 中找出离给定点位最近的那一行（点）。按 28 维 6D 位姿处理，距离计算时排除两个夹爪维度。

    Args:
        point: 参考点位，形状 (28,) 或 (D,)
        chunk: 轨迹片段，形状 (N, 28) 或 (N, D)，每行是一个状态/控制向量

    Returns:
        与 point 距离最小的那一行，形状 (D,)；若 chunk 为空则返回空数组。
    """
    point = np.asarray(point).ravel()
    chunk = np.asarray(chunk)
    if chunk.size == 0:
        return np.array([], dtype=point.dtype)
    if chunk.ndim == 1:
        return chunk.copy()
    D = point.shape[0]
    # 排除夹爪维度：28 维下为 17、27；其他维度时只排除在范围内的
    mask = np.ones(D, dtype=bool)
    for i in GRIPPER_DIMS_28:
        if i < D:
            mask[i] = False
    # (N,) 每行到 point 的 L2 距离（仅用非夹爪维度）
    diff = chunk[:, mask] - point[mask]
    dists = np.linalg.norm(diff, axis=1)
    idx = np.argmin(dists)
    return chunk[idx].copy(), idx


if __name__ == "__main__":
    # ----------------- 1. 构造 mock 状态（强化测试） -----------------
    state_prev = np.zeros(24)
    # right hand quat = identity
    state_prev[11:15] = np.array([1, 0, 0, 0])
    # left hand quat = identity
    state_prev[19:23] = np.array([1, 0, 0, 0])
    # 给左手位置初始值（测试增量覆盖问题）
    state_prev[16:19] = np.array([0.1, 0.2, 0.3])

    state_cur = state_prev.copy()
    # 模拟 base 平移
    state_cur[0:3] += np.array([0.1, -0.05, 0.0])
    # 模拟 right hand 平移
    state_cur[8:11] += np.array([0.0, 0.05, 0.0])
    # 模拟 left hand 平移（索引16:19）
    state_cur[16:19] += np.array([0.0, -0.02, 0.0])  # 最终值：[0.1, 0.18, 0.3]
    # right hand 旋转绕 z 轴 +10°
    rot = R.from_euler("z", 10, degrees=True)
    q = rot.as_quat()  # [x, y, z, w]
    state_cur[11:15] = [q[3], q[0], q[1], q[2]]
    # left hand 旋转绕 x 轴 +15°
    rot = R.from_euler("x", 15, degrees=True)
    q = rot.as_quat()
    state_cur[19:23] = [q[3], q[0], q[1], q[2]]
    
    print("=== 初始状态（关键维度）===")
    print(f"左手位置: {state_prev[16:19]}")
    print(f"右手四元数: {state_prev[11:15]}")
    print(f"左手四元数: {state_prev[19:23]}")
    
    print("\n=== 当前状态（关键维度）===")
    print(f"base平移: {state_cur[0:3]}")
    print(f"右手位置: {state_cur[8:11]}")
    print(f"左手位置: {state_cur[16:19]}")
    print(f"右手四元数: {state_cur[11:15]}")
    print(f"左手四元数: {state_cur[19:23]}")

    # ----------------- 2. 计算 action -----------------
    action = compute_action(state_cur, state_prev)
    print("\n=== 动作向量（关键维度）===")
    print(f"base增量: {action[0:3]}")
    print(f"右手位置增量: {action[8:11]}")
    print(f"左手位置增量: {action[16:19]}")  # 预期：[0.0, -0.02, 0.0]
    print(f"右手四元数增量: {action[11:15]}")
    print(f"左手四元数增量: {action[19:23]}")

    # ----------------- 3. 计算 target_state -----------------
    target_state = apply_action_to_state(state_prev, action)
    print("\n=== 重构目标状态（关键维度）===")
    print(f"base平移: {target_state[0:3]}")
    print(f"右手位置: {target_state[8:11]}")
    print(f"左手位置: {target_state[16:19]}")  # 预期：[0.1, 0.18, 0.3]
    print(f"右手四元数: {target_state[11:15]}")
    print(f"左手四元数: {target_state[19:23]}")

    # ----------------- 4. 全面验证（核心） -----------------
    print("\n=== 验证结果 ===")
    # 验证线性部分
    linear_match = (
        np.allclose(target_state[0:8], state_cur[0:8], atol=1e-6) and
        np.allclose(target_state[8:11], state_cur[8:11], atol=1e-6) and
        np.allclose(target_state[16:19], state_cur[16:19], atol=1e-6)
    )
    # 验证四元数（模长+旋转角度）
    R_r = R.from_quat([target_state[12], target_state[13], target_state[14], target_state[11]])
    R_l = R.from_quat([target_state[20], target_state[21], target_state[22], target_state[19]])
    r_angle = np.linalg.norm(R_r.as_rotvec()) * 180 / np.pi
    l_angle = np.linalg.norm(R_l.as_rotvec()) * 180 / np.pi
    # 验证整体一致性
    full_match = np.allclose(target_state, state_cur, atol=1e-6)

    print(f"线性部分计算正确: {linear_match}")
    print(f"右手旋转角度: {r_angle:.1f}° (预期10°)")
    print(f"左手旋转角度: {l_angle:.1f}° (预期15°)")
    print(f"目标状态与当前状态完全一致: {full_match}")  # 预期True
    print(state_prev[16:19])
    print(action[16:19])
    print(target_state[16:19])