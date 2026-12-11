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

import draccus
import torch
from utils.network_utils import WebsocketPolicyServer

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.processor.pipeline import PolicyProcessorPipeline
from lerobot.envs.utils import preprocess_observation
from lerobot.configs import parser
import datetime as dt
import loguru
import pickle

logger = loguru.logger


# === Policy Wrapper for WebSocket Server ===
class LeRobotPolicy:
    def __init__(self, policy_path, dataset_path) -> None:
        dataset = LeRobotDataset(repo_id="test", root=dataset_path)
        policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
        policy_cfg.pretrained_path = policy_path
        dataset_meta = dataset.meta
        self.action_shape = dataset_meta.shapes["action"]
        self.dataset = dataset
        # Load model
        self.policy = make_policy(policy_cfg, ds_meta=dataset_meta)
        self.policy.to("cuda:0")
        self.policy.eval()
        self.max_action_len = 8

        preprocessor_overrides = {
            "device_processor": {"device": str(self.policy.config.device)},
            "rename_observations_processor": {"rename_map": dict()},
        }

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
        new_obs = {   
            "observation.images.head_right": torch.from_numpy(obs["rgb"][2].astype(np.float32) / 255).permute(2,0,1),  # eye_cam0
            "observation.images.head_left": torch.from_numpy(obs["rgb"][1].astype(np.float32) / 255).permute(2,0,1),   # eye_cam1
            "observation.images.hand_right": torch.from_numpy(obs["rgb"][3].astype(np.float32) / 255).permute(2,0,1),  # r_cam
            "observation.images.hand_left": torch.from_numpy(obs["rgb"][4].astype(np.float32) / 255).permute(2,0,1),   # l_cam
            "observation.state": torch.from_numpy(obs['state']).float(),
            "task": "task_0"
        }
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
                action = self.policy.select_action(obs)
                pass
            # action = self.dataset[self.action_idx]['action']
            print(f"Raw action output max: {action.max()}, min: {action.min()}")
            # print(action)
            action = self.postprocessor(action)

            action_transition = {"action": action}
            action_transition = self.env_postprocessor(action_transition)
            action = action_transition["action"]
            print(action)
            self.action_tensor = torch.from_numpy(np.array(action)).to(torch.float32)
            
            self.action_idx += 1
            # print(self.action_tensor)
            # print(self.action_tensor_)
            # print(((self.action_tensor_.cpu() - self.action_tensor) ** 2).mean())
            # exit(0)
            # print(f"Action shape: {self.action_tensor.shape}, Action max: {self.action_tensor.max()}, Action min: {self.action_tensor.min()}")
            return self.action_tensor.squeeze(0)
        
        except:  # noqa: E722
            logging.error(traceback.format_exc())
            raise


def deploy(policy_path: str, dataset_path: str) -> None:
    policy = LeRobotPolicy(policy_path, dataset_path)
    server = WebsocketPolicyServer(
        policy=policy,
        port=8766,
        metadata={"model_family": "lerobot"},
    )
    server.serve_forever()


if __name__ == "__main__":
    policy_path = sys.argv[1]
    dataset_path = sys.argv[2]
    deploy(policy_path, dataset_path)
