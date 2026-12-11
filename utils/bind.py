import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

def quat_mul(q1, q2):
    """q = q1 ⊗ q2"""
    return (R.from_quat(q1) * R.from_quat(q2)).as_quat()

def quat_inv(q):
    """q^{-1}"""
    return R.from_quat(q).inv().as_quat()

def compute_relative_bind_pose(pA, qA, pB, qB):
    """
    计算 A -> B 的相对位姿

    输入:
        pA, qA : A 的世界位置 + 四元数
        pB, qB : B 的世界位置 + 四元数

    返回:
        p_AB, q_AB : A 坐标系下 B 的相对位姿
    """
    q_AB = quat_mul(quat_inv(qA), qB)  # 相对旋转
    p_AB = R.from_quat(qA).inv().apply(pB - pA)  # 相对平移（转到 A 坐标系）
    
    return p_AB, q_AB

def apply_relative_bind_pose(pA, qA, p_AB, q_AB):
    """
    根据 A 的世界位姿 + 相对位姿，恢复 B 的世界位姿

    输入:
        pA, qA   : A 的世界位姿
        p_AB, q_AB : A->B 的固定相对位姿

    返回:
        pB, qB : B 的世界位姿
    """
    qB = quat_mul(qA, q_AB)
    pB = pA + R.from_quat(qA).apply(p_AB)
    
    return pB, qB

def plot_positions(positions, title="Object Positions"):
    """绘制多个物体的位置"""
    positions = np.array(positions)
    plt.scatter(positions[:, 0], positions[:, 1], label=title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.show()

def dance():
    # 假设有一个基准物体A和多个物体B
    pA = np.array([0, 0, 0])
    qA = np.array([0, 0, 0, 1])  # 四元数表示单位旋转（没有旋转）

    # 假设物体B初始位置和旋转
    pB = np.array([1, 0, 0])
    qB = np.array([0, 0, 0, 1])

    # 计算物体B相对物体A的位姿
    p_AB, q_AB = compute_relative_bind_pose(pA, qA, pB, qB)

    # 生成多个物体B的运动轨迹
    positions = [pB]
    for i in range(1, 50):  # 假设舞蹈动作持续50步
        pA = np.array([i * 0.1, i * 0.1, 0])  # 每一步物体A的位置变化
        pB, qB = apply_relative_bind_pose(pA, qA, p_AB, q_AB)
        positions.append(pB)

    plot_positions(positions)

# 执行舞蹈函数
# dance()
