from scipy.spatial.transform import Rotation as R
import numpy as np

def quat_slerp(q1, q2, t):
    """
    球面线性插值（SLERP）
    q1, q2: [x, y, z, w]
    t: 0~1
    """
    r1 = R.from_quat(q1)
    r2 = R.from_quat(q2)

    # 自动处理 q / -q 问题
    r_rel = r1.inv() * r2
    r_mid = r1 * R.from_rotvec(r_rel.as_rotvec() * t)

    return r_mid.as_quat()

if __name__ == "__main__":
    # 示例
    q1 = np.array([0, 0, 0, 1])  # 单位四元数
    q2 = np.array([0.707, 0, 0, 0.707])  # 绕X轴旋转90度

    q1 = np.array([0.707, 0, 0, 0.707])  # 单位四元数
    q2 = np.array([0.5, 0.5, -0.5, 0.5])  # 绕X轴旋转90度

    for t in np.linspace(0, 1, 5):
        q_interp = quat_slerp(q1, q2, t)
        print(f"t={t:.2f}: quat={q_interp}")