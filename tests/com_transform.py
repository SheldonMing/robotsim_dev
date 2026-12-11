import numpy as np
from scipy.spatial.transform import Rotation as R

def compute_transform_matrix(xr_points, virt_points):
    """
    计算从三个已知点的变换矩阵
    输入：
        xr_points: 3个已知的 XR 坐标点，形状为 (3, 3)，每个点是 [x, y, z]
        virt_points: 3个已知的虚拟环境坐标点，形状为 (3, 3)，每个点是 [x, y, z]

    返回：
        rotation_matrix: 从 XR 到虚拟环境的旋转矩阵 (3, 3)
        translation_vector: 从 XR 到虚拟环境的平移向量 (3,)
    """
    # 1. 计算平移向量
    p_xr_mean = np.mean(xr_points, axis=0)
    p_virt_mean = np.mean(virt_points, axis=0)
    
    # 平移向量（从 XR 到虚拟环境）
    translation_vector = p_virt_mean - p_xr_mean

    # 2. 去中心化
    xr_points_centered = xr_points - p_xr_mean
    virt_points_centered = virt_points - p_virt_mean

    # 3. 计算旋转矩阵（使用 Kabsch 算法）
    H = np.dot(xr_points_centered.T, virt_points_centered)  # (3, 3) 矩阵

    # 4. 计算奇异值分解
    U, S, Vt = np.linalg.svd(H)
    rotation_matrix = np.dot(Vt.T, U.T)

    # 5. 处理旋转矩阵的反转情况（确保旋转矩阵的行列式为 +1）
    if np.linalg.det(rotation_matrix) < 0:
        Vt[2, :] *= -1
        rotation_matrix = np.dot(Vt.T, U.T)

    return rotation_matrix, translation_vector


def transform_points(points, rotation_matrix, translation_vector):
    """
    将一组点从 XR 坐标系变换到虚拟环境坐标系
    输入：
        points: 待变换的点集，形状为 (N, 3)
        rotation_matrix: 旋转矩阵 (3, 3)
        translation_vector: 平移向量 (3,)

    返回：
        transformed_points: 变换后的点集 (N, 3)
    """
    transformed_points = np.dot(points, rotation_matrix.T) + translation_vector
    return transformed_points


# 示例
xr_points = np.array([
    [1, 0, 0],  # 点 1
    [0, 1, 0],  # 点 2
    [0, 0, 1]   # 点 3
])

virt_points = np.array([
    [0, 1, 0],  # 对应点 1
    [0, 0, 1],  # 对应点 2
    [1, 0, 0]   # 对应点 3
])

# 计算旋转矩阵和平移向量
rotation_matrix, translation_vector = compute_transform_matrix(xr_points, virt_points)

print("Rotation Matrix:")
print(rotation_matrix)

print("Translation Vector:")
print(translation_vector)

# 将新的 XR 点变换到虚拟环境
new_xr_points = np.array([
    [2, 3, 4],   # 新的 XR 点 1
    [5, 6, 7],   # 新的 XR 点 2
    [8, 9, 10]   # 新的 XR 点 3
])

transformed_points = transform_points(new_xr_points, rotation_matrix, translation_vector)
print("Transformed Points:")
print(transformed_points)
