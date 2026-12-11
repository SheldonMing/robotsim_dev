import numpy as np

def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    四元数乘法：q1 × q2
    :param q1: 四元数1，格式 [w, x, y, z]
    :param q2: 四元数2，格式 [w, x, y, z]
    :return: 乘积四元数，格式 [w, x, y, z]
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    
    # 四元数乘法公式
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    return np.array([w, x, y, z], dtype=np.float32)

def quat_inverse(q: np.ndarray) -> np.ndarray:
    """
    计算四元数的逆
    :param q: 输入四元数，格式 [w, x, y, z]
    :return: 逆四元数
    """
    w, x, y, z = q
    norm_sq = w**2 + x**2 + y**2 + z**2  # 模长的平方
    
    # 单位四元数（模长≈1）直接返回共轭，避免除法误差
    if np.isclose(norm_sq, 1.0, atol=1e-6):
        return np.array([w, -x, -y, -z], dtype=np.float32)
    # 非单位四元数：逆 = 共轭 / 模长平方
    else:
        conj = np.array([w, -x, -y, -z], dtype=np.float32)
        return conj / norm_sq

def quat_difference(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    计算两个四元数的差值：q_diff = q1⁻¹ × q2（满足 q1 × q_diff = q2）
    :param q1: 原始四元数，格式 [w, x, y, z]
    :param q2: 目标四元数，格式 [w, x, y, z]
    :return: 差值四元数 q_diff
    """
    q1_inv = quat_inverse(q1)
    q_diff = quat_multiply(q1_inv, q2)
    return q_diff

# 测试示例
if __name__ == "__main__":
    # 示例1：单位四元数（旋转四元数）
    # q1：绕Z轴旋转90度，q2：绕Z轴旋转180度
    # q2 = np.array([0.5, 0.5, 0.5, -0.5])  # [√2/2, 0, 0, √2/2]
    # q1 = np.array([0.707, 0.707, 0, 0])  # [0, 0, 0, 1]
    # q1 = np.array([0.707, 0, 0, -0.707])  # [0, 0, 0, 1]
    # q1 = np.array([0.707, 0, 0, -0.707])  # [0, 0, 0, 1]
    # q1 = np.array([0, -0.707, -0.707, 0])  # [0, 0, 0, 1]
    # q2 = np.array([0, -1, 0, 0])  # [√2/2, 0, 0, √2/2] # right2

    # q1 = np.array([0.707, 0.707, 0, 0])  # [0, 0, 0, 1]
    # q2 = np.array([0.5, 0.5, 0.5, -0.5])  # [√2/2, 0, 0, √2/2] # right

    # q1 = np.array([0.707, 0, 0, -0.707])  # [0, 0, 0, 1]
    # q2 = np.array([0.5, 0.5, 0.5, -0.5])  # [√2/2, 0, 0, √2/2] # down

    # q1 = np.array([-0.707, 0, 0.707, 0])  # [0, 0, 0, 1]
    # q2 = np.array([0.5, 0.5, -0.5, -0.5])  # [√2/2, 0, 0, √2/2] # forward2

    q1 = np.array([-0.5, 0.5, -0.5, -0.5])  # [0, 0, 0, 1]
    q2 = np.array([0.707, 0.707, 0, 0])  # [√2/2, 0, 0, √2/2] # forward2

    q1 = np.array([0.707, 0, 0.707, 0])  # [0, 0, 0, 1]
    q2 = np.array([0.5, 0.5, 0.5, 0.5])  # [√2/2, 0, 0, √2/2] # forward2

    q_diff = quat_difference(q1, q2)
    print("单位四元数差值计算：")
    print(f"q1 = {q1.round(4)}")
    print(f"q2 = {q2.round(4)}")
    print(f"q_diff = q1⁻¹ × q2 = {q_diff.round(4)}")  # 应为绕Z轴旋转90度的四元数 [√2/2,0,0,√2/2]
    
    q = np.array([0.5, 0.5, 0.5, -0.5])
    p1 = np.array([-0.707, 0, 0.707, 0])
    p2 = np.array([0.707, 0.707, 0, 0])
    p2 = np.array([0.5, 0.5, -0.5, -0.5])
    result1 = quat_multiply(q, p1)
    result2 = quat_multiply(result1, p2)
    print(f"验证乘法结合律: q × p1 × p2 = {result2.round(4)}")