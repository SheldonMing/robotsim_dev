"""eaik 解析逆运动学封装。

eaik 为纯软件解析 IK 库（pip install eaik），按 URDF 一次性求出全部逆解（最多 8 组），
比数值迭代 IK 快且无初值依赖。is_LS=True 的解为最小二乘数值解（目标不可达时的近似），
通常应过滤。四元数对外统一 wxyz，内部转 scipy 的 xyzw。
"""
import os
from pathlib import Path
# 恢复 eaik 导入：eaik 为纯软件解析 IK 库（pip install eaik），无需硬件
from eaik.IK_URDF import UrdfRobot
from enum import Enum
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform  import Rotation as R 
from loguru import logger
import time
# from utils import supplement_joint_solutions

class Robot(Enum):     
    FANUC_LRMATE_200ID = ('fanuc', 'lrmate200id')
    FANUC_LRMATE_200ID7L = ('fanuc', 'lrmate200id7l')
    FANUC_M10ID12 = ('fanuc', 'm10id12')
    FANUC_M20IA35M = ('fanuc', 'm20ia35m')
    
    @property
    def type(self):
        return self.value[0]
    
    @property
    def version(self):
        return self.value[1]
    
    @classmethod
    def from_type_and_version(cls, type, version):
        for item in cls:
            if type == item.type and version == item.version:
                return item
        raise ValueError(f"不支持的机械臂类型和版本: {type}_{version}")

#resources dir
resources_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"../../../resources/")

#init robot container
 

def load_urdf(urdf_path):
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    limit_nodes = root.findall(".//limit")
    joint_limits = []
    for limit_node in limit_nodes:
        lower = float(limit_node.get("lower"))
        upper = float(limit_node.get("upper"))
        joint_limits.append([lower, upper])
    return UrdfRobot(urdf_path), joint_limits

#只支持机械臂解析解构型求IK
#当前RWPS中所有Fanuc机械臂都已支持，其他机械臂暂未支持，需要支持找@千元升级其他机械臂的解析解构型
def solve_iks(eaik_controller,joint_limits, flange_ee_matrix):
    
    analynatic_ik = []
    # 求IK
    ik_solution = eaik_controller.IK(flange_ee_matrix)
    joint_limit = np.array(joint_limits)
    print(f'joint_limit={joint_limit}')
    print(f'len(ik_solution.Q)={len(ik_solution.Q)}')
    # 过滤掉非解析解 且 过滤掉超限解
    for i in range(len(ik_solution.Q)):
        is_ls = ik_solution.is_LS[i]
        ik = ik_solution.Q[i]
        # print(f"idx={i},is_LS={is_ls},ik={ik[0]:.4f}, {ik[1]:.4f}, {ik[2]:.4f}, {ik[3]:.4f}, {ik[4]:.4f}, {ik[5]:.4f}")
        # if not is_ls and all(a < b for a,b in zip(ik,joint_limit[:,1])) and all( a > b for a,b in zip(ik,joint_limit[:,0])):
        analynatic_ik.append(ik)

 

    return analynatic_ik

def FK(eaik_controller,joints):
    fk_result = eaik_controller.fwdKin(joints)
    return fk_result

def quaternion_to_matrix(position,quaternion):
    matrix = np.eye(4)
    matrix[:3, 3] = position
    quat_scipy = [quaternion[1], quaternion[2],quaternion[3],quaternion[0]]
    rotation = R.from_quat(quat_scipy)
    matrix[:3, :3] = rotation.as_matrix()
    return matrix


class EAKinematics:
    """
    封装EA IK求解器的类，包含初始化和正逆解功能
    """
    
    def __init__(self, urdf_path):
        """
        初始化EA IK求解器
        
        Args:
            urdf_path: URDF文件路径
        """
        self.urdf_path = urdf_path
        self.eaik_controller, self.joint_limits = self._load_urdf(urdf_path)
    
    def _load_urdf(self, urdf_path):
        """
        加载URDF文件并解析关节限制
        
        Args:
            urdf_path: URDF文件路径
            
        Returns:
            tuple: (UrdfRobot对象, 关节限制列表)
        """
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        limit_nodes = root.findall(".//limit")
        joint_limits = []
        for limit_node in limit_nodes:
            lower = float(limit_node.get("lower"))
            upper = float(limit_node.get("upper"))
            joint_limits.append([lower, upper])
        return UrdfRobot(urdf_path), joint_limits
    
    def forward_kinematics(self, joints):
        """
        正运动学求解
        
        Args:
            joints: 关节角度列表，单位：弧度
            
        Returns:
            numpy.ndarray: 4x4齐次变换矩阵，表示末端执行器位姿
        """
        fk_result = self.eaik_controller.fwdKin(joints)
        return fk_result
    
    def inverse_kinematics(self, flange_ee_matrix, filter_limits=True, filter_ls=True):
        """
        逆运动学求解
        
        Args:
            flange_ee_matrix: 4x4齐次变换矩阵，表示目标末端执行器位姿
            filter_limits: 是否过滤超出关节限制的解，默认True
            filter_ls: 是否过滤非解析解（least squares解），默认True
            
        Returns:
            list: 所有满足条件的逆解列表，每个解是一个关节角度数组
        """
        # 求IK
        ik_solution = self.eaik_controller.IK(flange_ee_matrix)
        joint_limit = np.array(self.joint_limits)
        
        valid_ik = []
        # 过滤解
        for i in range(len(ik_solution.Q)):
            is_ls = ik_solution.is_LS[i]
            ik = ik_solution.Q[i]
            
            # 过滤非解析解
            if filter_ls and is_ls:
                continue
            
            # 过滤超限解
            if filter_limits:
                if not (all(ik[j] >= joint_limit[j, 0] and ik[j] <= joint_limit[j, 1] 
                           for j in range(len(ik)))):
                    continue
            
            valid_ik.append(ik)
        
        return valid_ik
    
    @staticmethod
    def quaternion_to_matrix(position, quaternion):
        """
        将位置和四元数转换为4x4齐次变换矩阵
        
        Args:
            position: 位置向量 [x, y, z]
            quaternion: 四元数 [w, x, y, z] 
            
        Returns:
            numpy.ndarray: 4x4齐次变换矩阵
        """
        matrix = np.eye(4)
        matrix[:3, 3] = position
        # 假设输入四元数格式为 [w, x, y, z]，转换为scipy格式 [x, y, z, w]
        quat_scipy = [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
        rotation = R.from_quat(quat_scipy)
        matrix[:3, :3] = rotation.as_matrix()
        return matrix
    
    @staticmethod
    def matrix_to_quaternion(matrix):
        """
        从4x4齐次变换矩阵中提取位置和四元数
        
        Args:
            matrix: 4x4齐次变换矩阵
            
        Returns:
            tuple: (position, quaternion)
            - position: 位置向量 [x, y, z]
            - quaternion: 四元数 [w, x, y, z]
        """
        # 提取位置
        position = matrix[:3, 3].copy()
        
        # 提取旋转矩阵
        rotation_matrix = matrix[:3, :3]
        
        # 从旋转矩阵转换为四元数（scipy格式：[x, y, z, w]）
        rotation = R.from_matrix(rotation_matrix)
        quat_scipy = rotation.as_quat()  # [x, y, z, w]
        
        # 转换为 [w, x, y, z] 格式
        quaternion = np.array([quat_scipy[3], quat_scipy[0], quat_scipy[1], quat_scipy[2]])
        
        return position, quaternion


# idx=0,is_LS=False,ik=-0.1453, -0.0000, 0.1774, 0.0000, -0.0321, -0.0000
# idx=1,is_LS=False,ik=-0.1453, -0.0000, 0.1774, -3.1416, 0.0321, 3.1416
# idx=2,is_LS=False,ik=-2.9642, -1.5020, 0.1774, -1.7577, -1.6062, 1.7576
# idx=3,is_LS=False,ik=-2.9642, -1.5020, 0.1774, 1.3839, 1.6062, -1.3839
# idx=4,is_LS=True,ik=-0.0000, 0.0000, 0.0000, 0.0000, -0.0000, 0.0000
# idx=5,is_LS=True,ik=-0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000
# idx=6,is_LS=False,ik=-3.1095, -1.5150, 0.0000, -1.6030, -1.6266, 1.5726
# idx=7,is_LS=False,ik=-3.1095, -1.5150, 0.0000, 1.5386, 1.6266, -1.5690


# idx=0,is_LS=True,ik=0.0000, 0.0000, -0.0000, 0.0000, 0.0000, 0.0000
# idx=1,is_LS=False,ik=0.0000, 1.1263, -2.4157, 3.1416, -1.2895, -3.1416
# idx=2,is_LS=False,ik=0.0000, 1.1263, -2.4157, -0.0000, 1.2895, -0.0000
# idx=3,is_LS=False,ik=-3.1095, -1.5150, -0.0000, -0.0322, -1.6266, -3.1398
# idx=4,is_LS=False,ik=-3.1095, -1.5150, -0.0000, 3.1094, 1.6266, 0.0018
# idx=5,is_LS=False,ik=-3.1095, -0.3887, -2.4157, -0.0969, -0.3386, 3.0502
# idx=6,is_LS=False,ik=-3.1095, -0.3887, -2.4157, 3.0447, 0.3386, -0.0914

def test_fk_ik(
    urdf_path,
    data_frequency=10,
    start_pose_xyz=np.array([0.38851482, 0.00495638, 0.45399243]),
    start_pose_quat=np.array([2.59734347e-06, 7.07105483e-01, -2.59735301e-06, 7.07108080e-01]),
    error_threshold=1e-6
):
    """
    测试正逆运动学求解（圆弧轨迹）
    遍历所有逆解，验证每个逆解的正解是否与原始目标一致
    
    Args:
        urdf_path: URDF文件路径
        data_frequency: 数据频率 (Hz)
        start_pose_xyz: 起始位置 [x, y, z]
        start_pose_quat: 起始四元数 [w, x, y, z]
        error_threshold: 误差阈值，超过此值认为不一致
    
    Returns:
        tuple: (all_joint_solutions, all_target_positions, all_fk_positions)
    """
    num_commands = 100
    radius = 0.1
    
    logger.info(f"=== FK/IK 圆弧轨迹测试（验证所有逆解）===")
    logger.info(f"起始位置: {start_pose_xyz}")
    logger.info(f"起始四元数: {start_pose_quat}")
    logger.info(f"圆弧半径: {radius}m, 轨迹点数: {num_commands}")
    logger.info(f"误差阈值: {error_threshold}m")
    
    # 初始化运动学求解器
    kinematics = EAKinematics(urdf_path)
    logger.info(f"关节限制: {kinematics.joint_limits}")
    
    # 存储结果
    all_joint_solutions = []  # 所有逆解结果（选用的第一个解）
    all_target_positions = []  # 目标位置
    all_fk_positions = []  # FK验证位置
    
    # 统计
    total_ik_solutions = 0
    total_valid_solutions = 0
    total_invalid_solutions = 0
    invalid_details = []  # 存储不一致的详细信息
    
    # 生成圆弧轨迹并测试 FK/IK
    for i in range(num_commands):
        # 圆弧运动: XZ 平面
        t = i / num_commands * 2 * np.pi
        
        target_xyz = start_pose_xyz.copy()
        target_xyz[0] += radius * np.sin(t)
        target_xyz[2] += radius * (1 - np.cos(t))
        
        all_target_positions.append(target_xyz.copy())
        
        # 1. 笛卡尔位姿 -> 齐次变换矩阵
        target_matrix = kinematics.quaternion_to_matrix(target_xyz, start_pose_quat)
        
        # 2. 逆运动学求解（获取所有解）
        ik_solutions = kinematics.inverse_kinematics(target_matrix, filter_limits=True, filter_ls=False)
        
        if len(ik_solutions) == 0:
            logger.warning(f"[点{i}] 无有效逆解! target_xyz={target_xyz}")
            all_joint_solutions.append(None)
            all_fk_positions.append(None)
            continue
        
        # 3. 遍历所有逆解，验证每个解的正解
        point_valid_count = 0
        point_invalid_count = 0
        best_solution = None
        best_error = float('inf')
        
        for sol_idx, joint_solution in enumerate(ik_solutions):
            total_ik_solutions += 1
            
            # 正运动学验证
            fk_matrix = kinematics.forward_kinematics(joint_solution)
            fk_position, fk_quaternion = kinematics.matrix_to_quaternion(fk_matrix)
            
            # 计算位置误差
            pos_error = np.linalg.norm(target_xyz - fk_position)
            
            # 计算姿态误差（四元数差异）
            quat_error = np.linalg.norm(start_pose_quat - fk_quaternion)
            
            # 计算各轴差值
            diff_xyz = fk_position - target_xyz
            
            # 判断是否一致
            if pos_error > error_threshold:
                point_invalid_count += 1
                total_invalid_solutions += 1
                
                # 记录不一致的详细信息
                joint_deg = np.array(joint_solution) * 180 / np.pi
                invalid_details.append({
                    'point_idx': i,
                    'sol_idx': sol_idx,
                    'target_xyz': target_xyz.copy(),
                    'fk_xyz': fk_position.copy(),
                    'diff_xyz': diff_xyz.copy(),
                    'pos_error': pos_error,
                    'quat_error': quat_error,
                    'joints_rad': joint_solution.copy(),
                    'joints_deg': joint_deg.copy()
                })
                
                # 打印不一致信息
                logger.warning(f"[点{i}][解{sol_idx}] FK/IK 不一致!")
                logger.warning(f"  原始目标点: x={target_xyz[0]:.8f}, y={target_xyz[1]:.8f}, z={target_xyz[2]:.8f}")
                logger.warning(f"  FK计算结果: x={fk_position[0]:.8f}, y={fk_position[1]:.8f}, z={fk_position[2]:.8f}")
                logger.warning(f"  差值(FK-目标): dx={diff_xyz[0]:.8f}, dy={diff_xyz[1]:.8f}, dz={diff_xyz[2]:.8f}")
                logger.warning(f"  位置误差: {pos_error:.8f}m, 姿态误差: {quat_error:.8f}")
                logger.warning(f"  关节角(deg): [{joint_deg[0]:.4f}, {joint_deg[1]:.4f}, {joint_deg[2]:.4f}, "
                              f"{joint_deg[3]:.4f}, {joint_deg[4]:.4f}, {joint_deg[5]:.4f}]")
            else:
                point_valid_count += 1
                total_valid_solutions += 1
            
            # 记录误差最小的解
            if pos_error < best_error:
                best_error = pos_error
                best_solution = joint_solution
        
        # 选择最优解存储
        all_joint_solutions.append(best_solution)
        if best_solution is not None:
            fk_matrix = kinematics.forward_kinematics(best_solution)
            fk_position, _ = kinematics.matrix_to_quaternion(fk_matrix)
            all_fk_positions.append(fk_position)
        else:
            all_fk_positions.append(None)
        
        # 每10个点打印摘要
        if i % 10 == 0:
            logger.info(f"[点{i:3d}] 逆解数={len(ik_solutions)}, 有效={point_valid_count}, "
                       f"无效={point_invalid_count}, 最小误差={best_error:.8f}m")
    
    # 统计结果
    logger.info(f"\n{'='*60}")
    logger.info(f"=== 测试结果统计 ===")
    logger.info(f"{'='*60}")
    logger.info(f"轨迹点数: {num_commands}")
    logger.info(f"总逆解数: {total_ik_solutions}")
    logger.info(f"有效解数: {total_valid_solutions} ({100*total_valid_solutions/max(1,total_ik_solutions):.2f}%)")
    logger.info(f"无效解数: {total_invalid_solutions} ({100*total_invalid_solutions/max(1,total_ik_solutions):.2f}%)")
    
    if total_invalid_solutions == 0:
        logger.info("✓ 所有逆解的正解验证通过！FK/IK 一致性良好！")
    else:
        logger.warning(f"✗ 发现 {total_invalid_solutions} 个不一致的解，请检查！")
        
        # 打印不一致解的统计
        if invalid_details:
            errors = [d['pos_error'] for d in invalid_details]
            logger.warning(f"不一致解误差统计: min={min(errors):.8f}m, max={max(errors):.8f}m, avg={np.mean(errors):.8f}m")
    
    return all_joint_solutions, all_target_positions, all_fk_positions, invalid_details
def single_test():
    # 示例用法：使用封装的类
    urdf_path = r"/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.urdf"
    # urdf_path = r"/home/dev/project/MBC/src/simulation/asset/lrmate200id.urdf"
    
    # 初始化EA IK求解器
    kinematics = EAKinematics(urdf_path)
    print(f'joint_limits={kinematics.joint_limits}')
    
    # 测试正运动学
    print("\n=== 测试正运动学 ===")
    joints = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    fk_result = kinematics.forward_kinematics(joints)
    print(f'fk_result={fk_result}')
    position, quaternion = kinematics.matrix_to_quaternion(fk_result)
    print(f'position={position}')
    print(f'quaternion={quaternion}')
    
    # 测试逆运动学
    print("\n=== 测试逆运动学 ===")
    position = np.array([-1.78810395e-06, -3.01440160e-01 , 5.36674065e-01])
    quat = np.array([9.99999920e-01 , 3.99999989e-04 ,-3.67174902e-06 , 3.67320481e-06])
    fk_result = kinematics.quaternion_to_matrix(position, quat)
    iks = kinematics.inverse_kinematics(fk_result, filter_limits=True, filter_ls=False)
    print(f'找到 {len(iks)} 个逆解:')
    for idx, ik in enumerate(iks):
        ik_deg = [ik[0]/np.pi*180, ik[1]/np.pi*180, ik[2]/np.pi*180, 
                  ik[3]/np.pi*180, ik[4]/np.pi*180, ik[5]/np.pi*180]
        print(f'解 {idx}: [{ik_deg[0]:.4f}, {ik_deg[1]:.4f}, {ik_deg[2]:.4f}, {ik_deg[3]:.4f}, {ik_deg[4]:.4f}, {ik_deg[5]:.4f}]')
    
    # 测试四元数和矩阵的相互转换
    print("\n=== 测试 quaternion_to_matrix 和 matrix_to_quaternion ===")
    test_position = np.array([0, -0.381, 0.45667])
    test_quaternion = np.array([2.59734347e-06, 7.07105483e-01, -2.59735301e-06, 7.07108080e-01])  # [w, x, y, z]
    
    # 四元数转矩阵
    matrix = EAKinematics.quaternion_to_matrix(test_position, test_quaternion)
    print(f"原始位置: {test_position}")
    print(f"原始四元数 [w, x, y, z]: {test_quaternion}")
    print(f"转换后的矩阵:\n{matrix}")
    
    # 矩阵转回四元数
    recovered_position, recovered_quaternion = EAKinematics.matrix_to_quaternion(matrix)
    print(f"\n恢复的位置: {recovered_position}")
    print(f"恢复的四元数 [w, x, y, z]: {recovered_quaternion}")
    
    # 验证互逆性
    pos_error = np.linalg.norm(test_position - recovered_position)
    quat_error = np.linalg.norm(test_quaternion - recovered_quaternion)
    print(f"\n位置误差: {pos_error:.10f}")
    print(f"四元数误差: {quat_error:.10f}")
    
    if pos_error < 1e-6 and quat_error < 1e-6:
        print("✓ 转换互逆性验证通过！")
    else:
        print("✗ 转换互逆性验证失败！")
    
    # 测试圆弧轨迹 FK/IK
    print("\n" + "="*60)
    print("=== 测试圆弧轨迹 FK/IK ===")
    print("="*60)

def test_forward_kinematics(urdf_path, joints=None):
    """
    测试正运动学（FK）
    
    Args:
        urdf_path: URDF文件路径
        joints: 关节角度列表，单位弧度，默认6关节全0
    """
    import numpy as np

    if joints is None:
        joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # 初始化运动学求解器
    kinematics = EAKinematics(urdf_path)
    print(f"关节限制: {kinematics.joint_limits}")

    # 计算正运动学
    fk_matrix = kinematics.forward_kinematics(joints)
    print("\n=== 正运动学结果 ===")
    print(f"输入关节角度 (rad): {joints}")
    print(f"FK 矩阵:\n{fk_matrix}")

    # 提取位置和四元数
    position, quaternion = kinematics.matrix_to_quaternion(fk_matrix)
    print(f"末端位置: {position}")
    print(f"末端四元数 [w, x, y, z]: {quaternion}")

    # 返回结果
    return fk_matrix, position, quaternion

if __name__ == "__main__":
    urdf_path = r"/home/nvidia/Documents/ZED/sim/assets/songling/piper_no_gripper_description_old.urdf"
    test_joints = [0, 0, 0, 0, 0, 0]  # 可修改为任意关节角
    fk_matrix, pos, quat = test_forward_kinematics(urdf_path, test_joints)
    kinematics = EAKinematics(urdf_path)
    # right_target_xyz = np.array([-9.46371583e-07, -3.41375906e-01, 3.87391911e-01])
    # right_target_quat = np.array([2.58817271e-01, 9.65926302e-01, 2.59735301e-06, 9.50701954e-07])
    # right_target_matrix = kinematics.quaternion_to_matrix(right_target_xyz, right_target_quat)
    # right_ik_solutions = kinematics.inverse_kinematics(right_target_matrix, filter_limits=True, filter_ls=True)
    # print(right_ik_solutions)

# if __name__ == "__main__":
#     urdf_path = r"/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.urdf"
#     all_joints, all_targets, all_fk_pos, invalid_details = test_fk_ik(urdf_path)
#     single_test()
#     exit()
#     # 如果有不一致的解，打印详细摘要
#     if invalid_details:
#         print(f"\n{'='*60}")
#         print(f"不一致解详细列表 (共 {len(invalid_details)} 个)")
#         print(f"{'='*60}")
#         for detail in invalid_details[:10]:  # 只打印前10个
#             print(f"点{detail['point_idx']}, 解{detail['sol_idx']}: 误差={detail['pos_error']:.8f}m")
#         if len(invalid_details) > 10:
#             print(f"... 还有 {len(invalid_details) - 10} 个未显示")