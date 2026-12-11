"""
Starts VLA server which the client can query to get robot actions.
"""

import logging
import numpy as np
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Union
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import draccus
import torch
from utils.network_utils import WebsocketPolicyServer

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors, get_policy_class
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.processor.pipeline import PolicyProcessorPipeline
from lerobot.envs.utils import preprocess_observation
from lerobot.configs import parser
import datetime as dt
import loguru
import pickle
import time

from config.constants import OLD_MODEl

logger = loguru.logger


# === Policy Wrapper for WebSocket Server ===
class LeRobotPolicy:
    def __init__(self, policy_path, dataset_path) -> None:
        # dataset = LeRobotDataset(repo_id="test", root=dataset_path)
        policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
        policy_cfg.pretrained_path = policy_path
        # dataset_meta = dataset.meta
        # self.action_shape = dataset_meta.shapes["action"]
        # self.dataset = dataset
        # Load model
        # self.policy = make_policy(policy_cfg, ds_meta=dataset_meta)
        policy_cls = get_policy_class(policy_cfg.type)
        self.policy = policy_cls.from_pretrained(
            pretrained_name_or_path=policy_cfg.pretrained_path,
            config=policy_cfg)

        self.policy.to("cuda:0")
        self.policy.eval()
        self.max_action_len = 8

        preprocessor_overrides = {
            "device_processor": {"device": str(self.policy.config.device)},
            "rename_observations_processor": {"rename_map": dict()},
        }
        print(f'policy config type {type(policy_cfg)}')
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=policy_cfg.pretrained_path,
            preprocessor_overrides=preprocessor_overrides,
        )

        # Create environment-specific preprocessor and postprocessor (e.g., for LIBERO environments)
        self.env_preprocessor = PolicyProcessorPipeline(steps=[])
        self.env_postprocessor = PolicyProcessorPipeline(steps=[])
        self.action_idx = 1
        

    def reset(self) -> None:
        # No stateful components to reset for now
        self.policy.reset()
        return None

    def _process_behavior_obs(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        # new_obs = {   
        #     "observation.images.head_right": torch.from_numpy(obs["rgb"][2].astype(np.float32) / 255).permute(2,0,1),  # eye_cam0
        #     "observation.images.head_left": torch.from_numpy(obs["rgb"][1].astype(np.float32) / 255).permute(2,0,1),   # eye_cam1
        #     "observation.images.hand_right": torch.from_numpy(obs["rgb"][3].astype(np.float32) / 255).permute(2,0,1),  # r_cam
        #     "observation.images.hand_left": torch.from_numpy(obs["rgb"][4].astype(np.float32) / 255).permute(2,0,1),   # l_cam
        #     "observation.state": torch.from_numpy(obs['state']).float(),
        #     "task": "task_0"
        # }
        new_obs = dict()

        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                new_obs[k] = torch.from_numpy(v)
            else:
                new_obs[k] = v
                pass
            pass

        return new_obs

    def act(self, obs: Dict[str, Any]) -> torch.Tensor:
        print({k: v.shape if isinstance(v, np.ndarray) else type(v) for k, v in obs.items()})
        # print(obs["robot_r1::robot_r1:zed_link:Camera:0::seg_instance_id"])
        # print(obs["robot_r1::robot_r1:zed_link:Camera:0::seg_instance_id"].max())
        # print(obs["robot_r1::robot_r1:zed_link:Camera:0::seg_instance_id"].min())
        # exit(-1)
        '''
        {'robot_r1::robot_r1:left_realsense_link:Camera:0::rgb': (224, 224, 4), 
        'robot_r1::robot_r1:right_realsense_link:Camera:0::rgb': (224, 224, 4), 
        'robot_r1::robot_r1:zed_link:Camera:0::rgb': (224, 224, 4), 
        'robot_r1::proprio': (256,), 
        'robot_r1::cam_rel_poses': (21,), 'task_id': (1,)}
        '''
        try:
            # if self.actions is not None:
            #     action_ = self.actions[self.action_idx]
            #     self.action_idx += 1
            #     self.action_tensor_ = torch.from_numpy(np.array(action_)).to(torch.float32)
                # return self.action_tensor.squeeze(0)
            obs = self._process_behavior_obs(obs)
            # print({k: v.shape if isinstance(v, np.ndarray) else type(v) for k, v in obs.items()})
            # print(obs['observation.state'])
            # print(self.dataset[self.action_idx]['observation.state'])
            # exit(-1)
            # obs = self.dataset[self.action_idx]
            # self.action_tensor_ = obs["action"]
            for k, v in obs.items():
                if k.startswith("observation."):
                    obs[k] = v[None, ...]
                    pass
                pass
            print(f"raw obs max: {obs['observation.state'].max()}, min: {obs['observation.state'].min()}")
            # print(obs['observation.state'])
            # print(obs['observation.cam_rel_poses'])
            # obs = preprocess_observation(obs)

            # Infer "task" from attributes of environments.
            # observation = add_envs_task(env, observation)
            # Apply environment-specific preprocessing (e.g., LiberoProcessorStep for LIBERO)
            obs = self.env_preprocessor(obs)
            obs = self.preprocessor(obs)
            # print(f"Processed obs max:{obs['observation.state'].max()}, min:{obs['observation.state'].min()}")
            with torch.inference_mode():
                start = time.time()
                results = self.policy.predict_action_chunk(obs)
                # import ipdb; ipdb.set_trace()
                action = results[0]
                success_proba = results[-1]
                # import ipdb; ipdb.set_trace()
                print(f"Success proba: {success_proba}")
                print(time.time() - start)
                pass
            # 兼容部分策略返回 tuple/list（如: (action, extra...)）
            if isinstance(action, (tuple, list)):
                if len(action) == 0:
                    raise ValueError("policy.predict_action_chunk 返回了空 tuple/list")
                # 优先选择第一个 tensor/ndarray 作为 action
                picked = None
                for x in action:
                    if isinstance(x, (torch.Tensor, np.ndarray)):
                        picked = x
                        break
                action = picked if picked is not None else action[0]
            # action = self.dataset[self.action_idx]['action']
            if isinstance(action, torch.Tensor):
                print(f"Raw action output max: {action.max().item()}, min: {action.min().item()}")
            else:
                action_np_dbg = np.asarray(action)
                print(f"Raw action output max: {action_np_dbg.max()}, min: {action_np_dbg.min()}")
            # print(action)
            action = self.postprocessor(action)

            action_transition = {"action": action}
            action_transition = self.env_postprocessor(action_transition)
            action = action_transition["action"]
            action_np = np.asarray(action)
            print(f"action after postprocess output max: {action_np.max()}, min: {action_np.min()}")
            self.action_tensor = torch.from_numpy(np.array(action)).to(torch.float32)
            
            self.action_idx += 1
            # print(self.action_tensor)
            # print(self.action_tensor_)
            # print(((self.action_tensor_.cpu() - self.action_tensor) ** 2).mean())
            # exit(0)
            # print(f"Action shape: {self.action_tensor.shape}, Action max: {self.action_tensor.max()}, Action min: {self.action_tensor.min()}")
            return {"action": self.action_tensor.squeeze(0), "success_proba": success_proba.squeeze(0)}
        
        except:  # noqa: E722
            logging.error(traceback.format_exc())
            raise


def deploy(policy_path: str, dataset_path: str) -> None:
    policy = LeRobotPolicy(policy_path, dataset_path)
    server = WebsocketPolicyServer(
        policy=policy,
        port=8765,
        metadata={"model_family": "lerobot"},
    )
    server.serve_forever()


if __name__ == "__main__":
    policy_path = sys.argv[1]
    # dataset_path = sys.argv[2]
    
    # policy_path = '/home/nvidia/zouxiaochuan/zhenjiyanzheng_model12_delta0'
    # dataset_path = '/home/nvidia/zouxiaochuan/zhenjiyanzheng_data12_delta0'
    deploy(policy_path, "")
