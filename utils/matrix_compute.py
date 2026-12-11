import numpy as np

def quat_conjugate(q):
    """四元数共轭，q=[w,x,y,z]"""
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_mul(q1, q2):
    """四元数相乘 q1 ⊗ q2"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def compute_relative_pose(spine_pos, spine_quat, hand_pos, hand_quat):
    """
    计算 Hand 相对于 Spine 的相对位置和相对旋转
    spine_pos, hand_pos: [3] numpy array
    spine_quat, hand_quat: [4] numpy array, 格式 [w,x,y,z]
    """
    # 相对位置
    rel_pos = hand_pos - spine_pos

    # 相对旋转 q_rel = q_spine^{-1} ⊗ q_hand
    # spine_inv = quat_conjugate(spine_quat)
    # rel_quat = quat_mul(spine_inv, hand_quat)]
    rel_quat = hand_quat.copy()

    return rel_pos, rel_quat