import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from utils.network_utils import WebsocketClientPolicy
from tqdm import tqdm
from utils.data_saver import DataSaver, LIBERO_FEATURES


def obs2frame_data(obs):
    # new_obs = {   
    #     "observation.images.head_right": obs["rgb"][2],
    #     "observation.images.head_left": obs["rgb"][1],
    #     "observation.images.hand_right": obs["rgb"][3],
    #     "observation.images.hand_left": obs["rgb"][4],
    #     "observation.state": obs['state'],
    #     "action": obs['action'],
    #     "control": obs['control'],
    #     "task": "task_0",
    #     "next.success": np.array([0], dtype=np.int64)
    # }
    # return new_obs
    frame_data = obs["frame_data"]
    frame_data["next.success"] = np.zeros(1, dtype=np.int64)
    return frame_data


def eval(policy, init_state, init=True, data_saver=None):
    # start = time.time()

    controller = RobotController(XML_PATH, URDF_PATH, save_flag=False, viewer_flag=False, init=init)
    obs, reward, done, success_flag = controller.step(init_state, delta_flag=False)

    if data_saver is not None:
        frame_data = obs2frame_data(obs)
        data_saver.add_frame(frame_data)
        pass

    for i in range(300):
        action = policy.act(obs)
        obs, reward, done, success_flag = controller.step(action, delta_flag=True) 
        
        if data_saver is not None:
            frame_data = obs2frame_data(obs)
            pass

        if success_flag[0]:
            controller.finalize()
            controller.cleanup()
            
            if data_saver is not None:
                frame_data["next.success"] = np.ones(1, dtype=np.int64)
                data_saver.add_frame(frame_data)
                data_saver.save_episode()
                pass
            return True
        else:
            if data_saver is not None:
                data_saver.add_frame(frame_data)
                pass
            pass
        pass

    data_saver.save_episode()
    controller.finalize()
    controller.cleanup()
    return False


if __name__ == "__main__":
    # 配置路径
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"
    DATASET_PATH = 'data/benchmark_robot_pos'
    output_dataset_path = sys.argv[1]

    # dataset = LeRobotDataset(DATASET_PATH)
    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    policy = WebsocketClientPolicy(port=8766)
    
    # 创建控制器实例
    print('start!')
    
    num_episodes = len(dataset.meta.episodes)

    cnt_success = 0
    cnt_total = 0
    bar = tqdm(total=num_episodes)
    features = LIBERO_FEATURES
    features["next.success"] = {
        "dtype": "int64",
        "shape": (1,),
        "desc": "Whether the current step is successful",
    }
    data_saver = DataSaver(dataset_path=output_dataset_path, features=features)
    for episode_idx in range(num_episodes):
        dataset_index = dataset.meta.episodes[episode_idx]['dataset_from_index']
        init_state = dataset[dataset_index]['control']
        success = eval(policy, init_state, init=(episode_idx==0), data_saver=data_saver)

        if success:
            cnt_success += 1
            pass
        cnt_total += 1
        policy.reset()

        bar.set_postfix({'Success Rate': f'{cnt_success}/{cnt_total}={cnt_success/cnt_total:.2f}'})
        bar.update(1)
        pass

    data_saver.finalize()

    # for i in range(len(dataset)):
    #     controller.step(dataset[i]['control'], delta_flag=False)  # 运行1000步