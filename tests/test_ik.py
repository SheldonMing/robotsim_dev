# run_ik_example.py
import sys
from pathlib import Path
import numpy as np

# 将模块路径加入 sys.path，根据你的目录调整
sys.path.append(str(Path(__file__).parent.parent))

from utils.eaik_sdk import EAKinematics  # 导入类

def main():
    urdf_path = r"/home/nvidia/Documents/ZED/sim/assets/arm_inverse_1211/arm.urdf"
    
    # 初始化运动学求解器
    kinematics = EAKinematics(urdf_path)
    
    # 示例笛卡尔位置和四元数
    target_xyz = np.array([0.38851482, 0.00495638, 0.45399243])
    start_pose_quat = np.array([2.59734347e-06, 0.707105483, -2.59735301e-06, 0.707108080])  # [w, x, y, z]
    
    # 1. 笛卡尔位姿 -> 齐次变换矩阵
    target_matrix = kinematics.quaternion_to_matrix(target_xyz, start_pose_quat)
    print("Target matrix:\n", target_matrix)
    
    # 2. 逆运动学求解（获取所有解）
    ik_solutions = kinematics.inverse_kinematics(target_matrix, filter_limits=False, filter_ls=False)
    print(f"找到 {len(ik_solutions)} 个逆解:")
    
    for idx, ik in enumerate(ik_solutions):
        ik_deg = [angle / np.pi * 180 for angle in ik]
        print(ik)
        # print(f"解 {idx}: {ik_deg}")

if __name__ == "__main__":
    main()
