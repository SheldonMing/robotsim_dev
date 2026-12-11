import numpy as np
from scipy.spatial.transform import Rotation as R

# ------------------- 单独判断位置是否接近 -------------------
def is_pos_close(
    obj_pos: np.ndarray,    # 物体当前位置 [x, y, z]
    target_pos: np.ndarray, # 目标位置 [x, y, z]
    pos_thresh: float = 0.05  # 位置距离阈值（米），默认5厘米
) -> tuple[bool, float]:
    """
    判断物体XYZ位置是否接近目标位置
    Args:
        obj_pos: 物体当前位置，3维数组 [x, y, z]
        target_pos: 目标位置，3维数组 [x, y, z]
        pos_thresh: 位置允许的最大欧氏距离（米）
    Returns:
        (bool, float): (是否接近, 实际位置距离)
    """
    # 输入校验
    if len(obj_pos) != 3 or len(target_pos) != 3:
        raise ValueError("位置数组必须为3维 [x,y,z]")
    if pos_thresh < 0:
        raise ValueError("位置阈值不能为负数")
    
    # 计算欧氏距离
    pos_dist = np.linalg.norm(obj_pos - target_pos)
    # 判断是否接近
    is_close = pos_dist <= pos_thresh
    
    return is_close, pos_dist

# ------------------- 单独判断姿态（四元数）是否接近 -------------------
def is_quat_close(
    obj_quat: np.ndarray,    # 物体当前姿态四元数 [qw, qx, qy, qz]
    target_quat: np.ndarray, # 目标姿态四元数 [qw, qx, qy, qz]
    rot_thresh: float = 5.0  # 姿态角度阈值（度），默认5度
) -> tuple[bool, float]:
    """
    判断物体四元数姿态是否接近目标姿态
    Args:
        obj_quat: 物体当前姿态，4维数组 [qw, qx, qy, qz]
        target_quat: 目标姿态，4维数组 [qw, qx, qy, qz]
        rot_thresh: 姿态允许的最大旋转角度（度）
    Returns:
        (bool, float): (是否接近, 实际姿态偏差角度)
    """
    # 输入校验
    if len(obj_quat) != 4 or len(target_quat) != 4:
        raise ValueError("四元数数组必须为4维 [qw,qx,qy,qz]")
    if rot_thresh < 0:
        raise ValueError("姿态阈值不能为负数")
    
    # 转换为scipy旋转对象（scipy要求格式 [x,y,z,w]）
    obj_rot = R.from_quat([obj_quat[1], obj_quat[2], obj_quat[3], obj_quat[0]])
    target_rot = R.from_quat([target_quat[1], target_quat[2], target_quat[3], target_quat[0]])
    
    # 计算相对旋转角度（轴角转换为度）
    rel_rot = target_rot.inv() * obj_rot  # 物体相对目标的旋转
    rot_vec = rel_rot.as_rotvec()         # 旋转向量（长度=弧度）
    rot_angle = np.linalg.norm(rot_vec) * 180 / np.pi  # 转角度
    
    # 判断是否接近
    is_close = rot_angle <= rot_thresh
    
    return is_close, rot_angle

# ------------------- 组合判断（位置+姿态）-------------------
def is_pose_close(
    obj_pose: np.ndarray,    # 物体当前位姿 [x,y,z,qw,qx,qy,qz]
    target_pose: np.ndarray, # 目标位姿 [x,y,z,qw,qx,qy,qz]
    pos_thresh: float = 0.05,
    rot_thresh: float = 5.0
) -> tuple[bool, float, float]:
    """
    组合判断位置+姿态是否接近，返回判断结果+位置距离+姿态偏差
    Returns:
        (bool, float, float): (是否接近, 位置距离, 姿态偏差角度)
    """
    # 拆分位置和四元数
    obj_pos = obj_pose[:3]
    target_pos = target_pose[:3]
    obj_quat = obj_pose[3:]
    target_quat = target_pose[3:]
    
    # 分别判断
    pos_close, pos_dist = is_pos_close(obj_pos, target_pos, pos_thresh)
    quat_close, rot_angle = is_quat_close(obj_quat, target_quat, rot_thresh)
    
    # 组合结果
    pose_close = pos_close and quat_close
    
    return pose_close, pos_dist, rot_angle

# ------------------- 使用示例 -------------------
if __name__ == "__main__":
    # 测试数据
    obj_pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])       # 当前位姿 [x,y,z,qw,qx,qy,qz]
    target_pose = np.array([0.12, 0.21, 0.3, 0.9962, 0.0872, 0.0, 0.0])  # 目标位姿
    
    # 1. 单独判断位置
    pos_close, pos_dist = is_pos_close(obj_pose[:3], target_pose[:3], pos_thresh=0.05)
    print(f"位置判断：{'接近' if pos_close else '未接近'}，距离：{pos_dist:.4f}m")
    
    # 2. 单独判断姿态
    quat_close, rot_angle = is_quat_close(obj_pose[3:], target_pose[3:], rot_thresh=5.0)
    print(f"姿态判断：{'接近' if quat_close else '未接近'}，偏差角度：{rot_angle:.2f}°")
    
    # 3. 组合判断
    pose_close, pos_dist, rot_angle = is_pose_close(obj_pose, target_pose)
    print(f"\n组合判断：{'位姿接近' if pose_close else '位姿未接近'}")
    print(f"位置距离：{pos_dist:.4f}m（阈值0.05m），姿态偏差：{rot_angle:.2f}°（阈值5°）")
