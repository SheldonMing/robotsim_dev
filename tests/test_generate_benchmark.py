import sys
import os
import warnings
import glfw
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

# 过滤冗余警告
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io._video_deprecation_warning")
warnings.filterwarnings("ignore", category=DeprecationWarning, message="__array_wrap__ must accept context")

# 添加项目根路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset

def eval_random(seed, state, specified_dims, rand_range=(-0.1, 0.1)):
    """
    为手动指定的维度添加带正负号的随机数（兼容PyTorch张量和NumPy数组）
    :param seed: 随机种子（保证可复现）
    :param state: 输入的基础数组/张量（24维）
    :param specified_dims: 手动指定的维度索引列表/数组
    :param rand_range: 随机数的范围（包含正负），默认(-0.1, 0.1)
    :return: 处理后的数组/张量、为指定维度添加的随机数
    """
    # 输入校验（取消注释可启用）
    # if len(state) != 24:
    #     raise ValueError(f"输入数组必须为24维，当前为{len(state)}维")
    
    specified_dims = np.array(specified_dims)
    # if np.any((specified_dims < 0) | (specified_dims >= 24)):
    #     raise ValueError(f"维度索引必须在0-23之间，当前输入：{specified_dims}")
    
    # 设置随机种子
    np.random.seed(seed)
    
    # 生成随机数
    rand_vals = np.random.uniform(low=rand_range[0], high=rand_range[1], size=len(specified_dims))
    
    # 深拷贝避免修改原数据，同时保证类型匹配
    if torch.is_tensor(state):
        new_state = state.clone()
        # 转换随机数为匹配的张量类型和设备
        rand_vals = torch.from_numpy(rand_vals).to(dtype=state.dtype, device=state.device)
    else:
        new_state = state.copy()
        # 转换随机数为匹配的数组类型
        rand_vals = rand_vals.astype(state.dtype)
    
    # 为指定维度添加随机数
    new_state[specified_dims] += rand_vals
    
    return new_state, rand_vals

def add_random_perturb_to_quat(original_quat, seed, angle_range=(-5, 5)):
    """
    为四元数添加小幅度随机旋转扰动（保持单位模长，兼容张量和NumPy数组）
    :param original_quat: 原始四元数，格式为 [x, y, z, w]（scipy/ROS标准）
    :param seed: 随机种子，保证可复现
    :param angle_range: 随机旋转角度范围（度），默认±5度
    :return: 扰动后的单位四元数、随机旋转轴、随机旋转角度
    """
    np.random.seed(seed)
    
    # 生成随机旋转轴（单位向量）
    rand_axis = np.random.randn(3)
    rand_axis = rand_axis / np.linalg.norm(rand_axis)
    
    # 生成随机旋转角度
    rand_angle = np.random.uniform(angle_range[0], angle_range[1])
    
    # 生成扰动四元数
    perturb_rot = R.from_rotvec(np.radians(rand_angle) * rand_axis)
    perturb_quat = perturb_rot.as_quat()
    
    # 处理原四元数类型（张量转数组计算）
    if torch.is_tensor(original_quat):
        original_quat_np = original_quat.cpu().numpy()
        original_rot = R.from_quat(original_quat_np)
    else:
        original_rot = R.from_quat(original_quat)
    
    # 复合旋转
    new_rot = original_rot * perturb_rot
    new_quat = new_rot.as_quat()
    
    # 转回原类型（张量/数组）
    if torch.is_tensor(original_quat):
        new_quat = torch.from_numpy(new_quat).to(dtype=original_quat.dtype, device=original_quat.device)
        rand_axis = torch.from_numpy(rand_axis).to(dtype=original_quat.dtype, device=original_quat.device)
    
    return new_quat, rand_axis, rand_angle

def random_pos(seed, state):
    """
    生成随机位置（兼容PyTorch张量和NumPy数组）
    :param seed: 随机种子
    :param state: 基础状态/动作数组
    :return: 随机化后的状态
    """
    # 深拷贝避免修改原数据
    if torch.is_tensor(state):
        current_state = state.clone()
    else:
        current_state = state.copy()

    # 身体位置随机化
    body_dims = [0, 1, 3]
    current_state, _ = eval_random(seed, current_state, body_dims, rand_range=(-0.1, 0.1))

    # 腰和头位置随机化
    waist_dims = [4, 5, 6, 7]
    current_state, _ = eval_random(seed, current_state, waist_dims, rand_range=(-0.1, 0.1))

    # 手臂位置随机化
    arm_dims = [8, 9, 10, 16, 17, 18]
    current_state, _ = eval_random(seed, current_state, arm_dims, rand_range=(-0.1, 0.1))

    # 手臂四元数随机扰动
    right_arm_quat = current_state[11:15]
    left_arm_quat = current_state[19:23]
    
    right_arm_quat, _, _ = add_random_perturb_to_quat(
        original_quat=right_arm_quat,
        seed=seed,
        angle_range=(-10, 10)
    )
    left_arm_quat, _, _ = add_random_perturb_to_quat(
        original_quat=left_arm_quat,
        seed=seed,
        angle_range=(-10, 10)
    )
    
    current_state[11:15] = right_arm_quat
    current_state[19:23] = left_arm_quat

    return current_state

if __name__ == "__main__":
    # 初始化GLFW（解决图形库异常）
    if not glfw.init():
        raise RuntimeError("GLFW库初始化失败！")
    
    # 配置路径
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    DATASET_PATH = 'data18/data_20251218_215457'

    try:
        # 加载数据集
        dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
        print(f"数据集加载完成，共 {len(dataset)} 条数据")
        
        # 创建控制器实例
        controller = RobotController(XML_PATH, URDF_PATH, save_flag=True)
        print('start!')

        # 计时开始
        start = time.time()
        
        # 运行50次随机初始位置的step
        for i in range(50):
            # 获取基础控制量并生成随机位置
            base_control = dataset[0]['control']
            random_init_pos = random_pos(i, base_control)
            
            # 执行step
            obs, reward, done, success_flag = controller.step(random_init_pos, delta_flag=False)
            
            # 保存episode
            controller.save_episode()
            
            # 打印进度（可选）
            if (i + 1) % 10 == 0:
                print(f"已完成 {i+1}/50 步，当前奖励：{reward:.4f}")

        controller.finalize()
        
        # 计时结束并打印
        end = time.time()
        total_time = end - start
        print(f"\n总运行时间：{total_time:.2f} 秒")
        print(f"平均每步时间：{total_time / 50:.4f} 秒")

    except Exception as e:
        print(f"\n程序执行出错：{e}")
        raise
    finally:
        # 释放资源
        glfw.terminate()
        print("\n资源已释放，程序正常退出")
