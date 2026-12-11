import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
import multiprocessing
import torch
torch.multiprocessing.set_sharing_strategy('file_system')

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

def controller_worker(controller_id, xml_path, urdf_path, task_queue, result_queue):
    # 创建控制器实例
    controller = RobotController(xml_path, urdf_path, socket_flag=False)
    pid = os.getpid()  # 获取子进程PID
    print(f"控制器 {controller_id} 启动，PID: {pid}")

    try:
        while True:
            # 等待主进程发送的任务（阻塞）
            task = task_queue.get()

            # 收到退出信号则终止进程
            if task == "EXIT":
                print(f"控制器 {controller_id} (PID: {pid}) 收到退出信号，终止运行")
                break

            # 解析任务：(目标进程号, action, delta_flag)
            target_pid, action, delta_flag = task

            # 仅处理发给当前进程的任务（PID匹配）
            if target_pid == pid:
                print(f"控制器 {controller_id} (PID: {pid}) 收到指令，执行 action")
                # 执行 step
                obs, reward, done, success_flag = controller.step(action, delta_flag)
                # 将结果放入结果队列
                result_queue.put({
                    "controller_id": controller_id,
                    "pid": pid,
                    "obs": obs,
                    "reward": reward,
                    "done": done,
                    "success_flag": success_flag,
                    "action": action
                })
            else:
                # 非当前进程的任务，重新放入队列（转发给其他进程，可选）
                task_queue.put(task)
                time.sleep(0.001)

    except Exception as e:
        print(f"控制器 {controller_id} (PID: {pid}) 运行出错: {e}")
        result_queue.put({"controller_id": controller_id, "pid": pid, "error": str(e)})

class Mock_Model():
    def __init__(self, dataset):
        self.dataset = dataset
        # self.dataset_cache = []
        # for i in range(300):
        #     self.dataset_cache.append(self.dataset[i])
    
    def mock_action(self, pid, obs, idx):
        actions = []
        # for i in range(16):
        action = self.dataset[idx]['action']
        return pid, action

if __name__ == "__main__":
    # 配置路径
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    DATASET_PATH = 'data18/data_20251218_215457'

    # 加载数据集
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    mock_actions = []
    mock_model = Mock_Model(dataset)
    print(f"数据集加载完成，共 {len(dataset)} 帧")

    # 配置并行控制器数量
    NUM_CONTROLLERS = 3  # 启动3个控制器进程
    TOTAL_STEPS = 1000   # 总运行步数（可改为 len(dataset)）
    ACTION_CHUNK = 1

    # 创建进程间通信队列
    task_queue = multiprocessing.Queue()    # 主进程→子进程：任务指令
    result_queue = multiprocessing.Queue()  # 子进程→主进程：执行结果

    # 启动子进程（控制器）
    processes = []
    controller_pids = {}  # 记录控制器ID与PID的映射：{controller_id: pid}
    for controller_id in range(NUM_CONTROLLERS):
        p = multiprocessing.Process(
            target=controller_worker,
            args=(controller_id, XML_PATH, URDF_PATH, task_queue, result_queue)
        )
        p.start()
        controller_pids[controller_id] = p.pid  # 保存PID
        processes.append(p)
        print(f"启动控制器 {controller_id}，PID: {p.pid}")

    # 等待控制器初始化完成
    time.sleep(1)

    # 主进程：模拟模型发送指令（进程号+action）
    print("\n主进程开始发送任务指令...")
    try:
        steps = np.zeros(NUM_CONTROLLERS)
        MAX_STEPS = 8
        # init_env
        for i in range(NUM_CONTROLLERS):
            action = dataset[0]['control']
            task = (controller_pids[i], action, False)
            task_queue.put(task)
        start = time.time()
        while True:
            # 读取子进程的执行结果（非阻塞，避免主进程等待）
            print('waiting')
            while not result_queue.empty():
                result = result_queue.get()
                model_start = time.time()
                pid, action = mock_model.mock_action(result['pid'], result['obs'], int(steps[result['controller_id']]))
                model_end = time.time()
                print("model_time:", model_end - model_start)
                steps[result['controller_id']] += ACTION_CHUNK
                print(steps)
                if np.sum(steps)>100:
                    end = time.time()
                    print(end - start)
                if steps[result['controller_id']] > MAX_STEPS:
                    ...
                    # reset todo
                    # steps[result['controller_id']] = 0
                if "error" in result:
                    print(f"控制器 {result['controller_id']} (PID: {result['pid']}) 出错: {result['error']}")
                else:
                    print(f"收到控制器 {result['controller_id']} (PID: {result['pid']}) 的结果，奖励: {result['reward']:.4f}")

                # 发送任务（仅包含PID、数据、delta_flag，避免复杂对象）
                target_pid = result['controller_id']

                # for action in actions:
                    # action_start = time.time()
                task = (pid, action, True)
                task_queue.put(task)
                    # action_end = time.time()
                    # print(action_end - action_start)

    except KeyboardInterrupt:
        print("\n主进程收到中断信号，停止发送任务")
    finally:
        # 发送退出信号给所有子进程
        print("\n发送退出信号给所有控制器...")
        for _ in range(NUM_CONTROLLERS):
            task_queue.put("EXIT")

        # 等待所有子进程终止
        for p in processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
            print(f"控制器进程 {p.pid} 已终止")

    print("主进程退出")