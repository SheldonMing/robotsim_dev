import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from utils.network_utils import WebsocketClientPolicy

def eval_random(seed, state, specified_dims, rand_range=(-0.1, 0.1)):
    """
    为手动指定的维度添加带正负号的随机数
    :param seed: 随机种子（保证可复现）
    :param state: 输入的基础数组（26维，如动作/状态数组）
    :param specified_dims: 手动指定的维度索引列表/数组（如[0,3,5,10]）
    :param rand_range: 随机数的范围（包含正负），默认(-0.1, 0.1)
    :return: 处理后的数组、为指定维度添加的随机数
    """
    # 1. 输入校验
    if len(state) != 24:
        raise ValueError(f"输入数组必须为26维，当前为{len(state)}维")
    
    specified_dims = np.array(specified_dims)
    # 检查维度索引是否在0-25范围内（26维的索引是0~25）
    if np.any((specified_dims < 0) | (specified_dims >= 24)):
        raise ValueError(f"维度索引必须在0-25之间，当前输入：{specified_dims}")
    
    # 2. 设置随机种子，保证随机数可复现
    np.random.seed(seed)
    
    # 3. 为每个指定维度生成带正负号的随机数
    rand_vals = np.random.uniform(low=rand_range[0], high=rand_range[1], size=len(specified_dims))
    
    # 4. 复制原数组（避免修改原数据），为指定维度添加随机数
    new_state = state.copy()
    new_state[specified_dims] += rand_vals
    
    return new_state, rand_vals

def add_random_perturb_to_quat(original_quat, seed, angle_range=(-5, 5)):
    """
    为四元数添加小幅度随机旋转扰动（保持单位模长）
    :param original_quat: 原始四元数，格式为 [x, y, z, w]（scipy/ROS标准）
    :param seed: 随机种子，保证可复现
    :param angle_range: 随机旋转角度范围（度），默认±5度
    :return: 扰动后的单位四元数
    """
    # 1. 设置随机种子
    np.random.seed(seed)
    
    # 2. 随机生成旋转轴（单位向量）
    rand_axis = np.random.randn(3)  # 生成3维正态分布随机数
    rand_axis = rand_axis / np.linalg.norm(rand_axis)  # 归一化为单位向量
    
    # 3. 随机生成旋转角度（在指定范围内）
    rand_angle = np.random.uniform(angle_range[0], angle_range[1])  # 角度（度）
    
    # 4. 将随机轴+角度转为扰动四元数（单位四元数）
    perturb_rot = R.from_rotvec(np.radians(rand_angle) * rand_axis)
    perturb_quat = perturb_rot.as_quat()  # 格式 [x, y, z, w]
    
    # 5. 原四元数与扰动四元数相乘（复合旋转）
    original_rot = R.from_quat(original_quat)
    new_rot = original_rot * perturb_rot  # 四元数乘法（旋转复合）
    new_quat = new_rot.as_quat()  # 转回四元数
    
    return new_quat, rand_axis, rand_angle

def random_pos(seed, state):
    origin_state = state.copy()

    # body_pos
    body_dims = [0, 1, 3]
    state, random_vals = eval_random(seed, state, body_dims, rand_range=(-0.1, 0.1))

    # waist and head
    waist_dims = [4, 5, 6, 7]
    state, random_vals = eval_random(seed, state, waist_dims, rand_range=(-0.1, 0.1))

    # arm_pos
    arm_dims = [8,9,10,16,17,18]
    state, random_vals = eval_random(seed, state, arm_dims, rand_range=(-0.1, 0.1))

    # arm_quat
    right_arm_quat = state[11:15]
    left_arm_quat = state[19:23]
    right_arm_quat, rot_axis, rot_angle = add_random_perturb_to_quat(
        original_quat=right_arm_quat,
        seed=seed,
        angle_range=(-10, 10)
    )
    left_arm_quat, rot_axis, rot_angle = add_random_perturb_to_quat(
        original_quat=left_arm_quat,
        seed=seed,
        angle_range=(-10, 10)
    )
    state[11:15] = right_arm_quat
    state[19:23] = left_arm_quat

    return state

if __name__ == "__main__":
    # 配置路径
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    DATASET_PATH = 'data/benchmark_robot_pos'

    # dataset = LeRobotDataset(DATASET_PATH)
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    policy = WebsocketClientPolicy(port=8765)
    
    # 创建控制器实例
    controller = RobotController(XML_PATH, URDF_PATH, save_flag=True, viewer_flag=False)
    print('start!')
    
    dataset_index = dataset.meta.episodes[4]['dataset_from_index']
    init_state = random_pos(42, dataset[dataset_index]['control'].cpu().numpy())

    obs, reward, done, success_flag = controller.step(dataset[dataset_index]['control'], delta_flag=False)

    start = time.time()
    for i in range(300):
        action = policy.act(obs)
        obs, reward, done, success_flag = controller.step(action, delta_flag=True) 
        
        print(f"Step {i}: Reward={reward}, Done={done}, Success={success_flag}")
        pass

    controller.save_episode()
    end = time.time()
    print(end - start)

    # for i in range(len(dataset)):
    #     controller.step(dataset[i]['control'], delta_flag=False)  # 运行1000步