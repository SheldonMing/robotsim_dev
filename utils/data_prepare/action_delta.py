from scipy.spatial.transform import Rotation as R
import numpy as np
import torch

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
    """
    支持批量输入：`state_t` 和 `state_t_1` 的最后一维必须为 24，
    可接受形状 `(..., 24)`，返回同样的前缀批次形状。

    单样本行为保持向后兼容（接受 (24,) 并返回 (24,)）。
    """
    st = np.asarray(state_t)
    prev = np.asarray(state_t_1)

    if st.shape[-1] != 24 or prev.shape[-1] != 24:
        raise ValueError("state_t and state_t_1 must have last-dimension == 24")

    leading_shape = st.shape[:-1]
    flat_st = st.reshape(-1, 24)
    flat_prev = prev.reshape(-1, 24)

    action_flat = np.zeros_like(flat_st)

    # ---------- 1. 直接相减（线性增量） ----------
    action_flat[:, 0:8] = flat_st[:, 0:8] - flat_prev[:, 0:8]
    action_flat[:, 8:11] = flat_st[:, 8:11] - flat_prev[:, 8:11]
    action_flat[:, 16:19] = flat_st[:, 16:19] - flat_prev[:, 16:19]

    # 保留/标量位
    action_flat[:, 15] = flat_st[:, 15]
    action_flat[:, 23] = flat_st[:, 23]

    # ---------- 2. quaternion（SO(3) 相对旋转, 向量化） ----------
    # right hand (indices 11:15 stored as [w,x,y,z])
    q_t_r = flat_st[:, 11:15]
    q_prev_r = flat_prev[:, 11:15]
    q_t_r_scipy = q_t_r[:, [1, 2, 3, 0]]
    q_prev_r_scipy = q_prev_r[:, [1, 2, 3, 0]]
    R_t_r = R.from_quat(q_t_r_scipy)
    R_prev_r = R.from_quat(q_prev_r_scipy)
    R_delta_r = R_t_r * R_prev_r.inv()
    q_delta_r_scipy = R_delta_r.as_quat()
    q_delta_r = q_delta_r_scipy[:, [3, 0, 1, 2]]
    action_flat[:, 11:15] = q_delta_r

    # left hand (indices 19:23)
    q_t_l = flat_st[:, 19:23]
    q_prev_l = flat_prev[:, 19:23]
    q_t_l_scipy = q_t_l[:, [1, 2, 3, 0]]
    q_prev_l_scipy = q_prev_l[:, [1, 2, 3, 0]]
    R_t_l = R.from_quat(q_t_l_scipy)
    R_prev_l = R.from_quat(q_prev_l_scipy)
    R_delta_l = R_t_l * R_prev_l.inv()
    q_delta_l_scipy = R_delta_l.as_quat()
    q_delta_l = q_delta_l_scipy[:, [3, 0, 1, 2]]
    action_flat[:, 19:23] = q_delta_l

    action = action_flat.reshape(*leading_shape, 24)
    if st.ndim == 1:
        return action.reshape(24,)
    return action

def apply_action_to_state(state_prev, action):
    """
    根据 action 计算 target state:
      target = state_prev + action
    对 linear 部分直接相加，quaternion 部分用旋转组合
    支持批量输入：`state_prev` 和 `action` 的最后一维必须为 24，
    可接受形状 `(..., 24)`，返回同样的前缀批次形状。

    state_prev: (..., 24) 当前帧状态
    action: (..., 24) Δstate (compute_action 输出)

    返回:
        target_state: (..., 24) 下一帧状态
    """
    sp = np.asarray(state_prev)
    ac = np.asarray(action)

    if sp.shape[-1] != 24 or ac.shape[-1] != 24:
        raise ValueError("state_prev and action must have last-dimension == 24")

    # 展平前缀维度以便批量处理
    leading_shape = sp.shape[:-1]
    flat_sp = sp.reshape(-1, 24)
    flat_ac = ac.reshape(-1, 24)

    # 不修改原始 action：拷贝一份处理空动作样本
    ac_copy = flat_ac.copy()
    zero_mask = np.all(ac_copy == 0, axis=1)
    if zero_mask.any():
        ac_copy[zero_mask, 11] = 1.0
        ac_copy[zero_mask, 19] = 1.0

    target_flat = np.zeros_like(flat_sp)

    # ---------- 1. 线性部分直接相加 ----------
    target_flat[:, 0:8] = flat_sp[:, 0:8] + ac_copy[:, 0:8]
    target_flat[:, 8:11] = flat_sp[:, 8:11] + ac_copy[:, 8:11]
    target_flat[:, 16:19] = flat_sp[:, 16:19] + ac_copy[:, 16:19]

    # ---------- 2. quaternion 部分（向量化） ----------
    # right hand quat: indices 11:15 (stored as [w,x,y,z])
    q_prev_r = flat_sp[:, 11:15]
    q_delta_r = ac_copy[:, 11:15]
    q_prev_r_scipy = q_prev_r[:, [1, 2, 3, 0]]
    q_delta_r_scipy = q_delta_r[:, [1, 2, 3, 0]]
    R_prev_r = R.from_quat(q_prev_r_scipy)
    R_delta_r = R.from_quat(q_delta_r_scipy)
    R_target_r = R_delta_r * R_prev_r
    q_target_r_scipy = R_target_r.as_quat()
    q_target_r = q_target_r_scipy[:, [3, 0, 1, 2]]
    target_flat[:, 11:15] = q_target_r

    # left hand quat: indices 19:23
    q_prev_l = flat_sp[:, 19:23]
    q_delta_l = ac_copy[:, 19:23]
    q_prev_l_scipy = q_prev_l[:, [1, 2, 3, 0]]
    q_delta_l_scipy = q_delta_l[:, [1, 2, 3, 0]]
    R_prev_l = R.from_quat(q_prev_l_scipy)
    R_delta_l = R.from_quat(q_delta_l_scipy)
    R_target_l = R_delta_l * R_prev_l
    q_target_l_scipy = R_target_l.as_quat()
    q_target_l = q_target_l_scipy[:, [3, 0, 1, 2]]
    target_flat[:, 19:23] = q_target_l

    # 安全归一化，避免数值误差
    def _safe_normalize_batch(qs):
        norms = np.linalg.norm(qs, axis=1, keepdims=True)
        mask = norms > 1e-8
        qs[mask[:, 0]] = qs[mask[:, 0]] / norms[mask[:, 0], :]
        return qs

    target_flat[:, 11:15] = _safe_normalize_batch(target_flat[:, 11:15])
    target_flat[:, 19:23] = _safe_normalize_batch(target_flat[:, 19:23])

    # 复制保留/标量位
    target_flat[:, 15] = ac_copy[:, 15]
    target_flat[:, 23] = ac_copy[:, 23]

    # 恢复原始前缀形状
    target = target_flat.reshape(*leading_shape, 24)
    # 如果输入是 1D (24,), 返回 1D
    if state_prev.ndim == 1:
        return target.reshape(24,)
    return target

def compute_arm_action(state_t, state_t_1):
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
    pass


def compute_action_6d(state_t, state_t_1):
    num = state_t.shape[0]
    action = np.zeros((num, 28))  # 统一为28维，与state维度一致

    # ---------- 1. 线性增量 ----------
    action[:, 0:8] = state_t[:, 0:8] - state_t_1[:, 0:8]

    # right xyz
    action[:, 8:11] = state_t[:, 8:11] - state_t_1[:, 8:11]

    # left xyz
    action[:, 18:21] = state_t[:, 18:21] - state_t_1[:, 18:21]

    # ---------- 2. 6D rotation delta ----------

    # right hand
    action[:, 11:17] = rot6d_delta(
        state_t[:, 11:17],
        state_t_1[:, 11:17],
    )

    # left hand
    action[:, 21:27] = rot6d_delta(
        state_t[:, 21:27],
        state_t_1[:, 21:27],
    )
    
    action[:, 17] = state_t[:, 17]
    action[:, 27] = state_t[:, 27]

    return action

def rot6d_delta(a_6d, b_6d):
    """
    计算 R_delta = R_a @ R_b^T
    """
    Ra = rot6d_to_matrix(a_6d)
    Rb = rot6d_to_matrix(b_6d)
    R_delta = Ra @ Rb.transpose(0, 2, 1)  # [..., 3, 3] @ [..., 3, 3]^T -> [..., 3, 3]
    return matrix_to_rot6d(R_delta)


def rot6d_to_matrix(rot6d):
    rot6d = np.asarray(rot6d)
    r1 = rot6d[..., 0:3]
    r2 = rot6d[..., 3:6]

    b1 = r1 / np.linalg.norm(r1, axis=-1, keepdims=True)

    proj = np.sum(b1 * r2, axis=-1, keepdims=True)
    b2 = r2 - proj * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)

    b3 = np.cross(b1, b2)

    result = np.stack([b1, b2, b3], axis=-1)
    # result: [..., 3, 3]
    return result


def matrix_to_rot6d(R):
    # R: [..., 3, 3]
    return np.concatenate([R[..., 0], R[..., 1]], axis=-1)