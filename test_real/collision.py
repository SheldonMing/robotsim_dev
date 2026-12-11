import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from IK.mink_IK import MinkIKKinematics
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import time
import mujoco
import mujoco.viewer

class CollisionDetector:
    def __init__(self, urdf_path, xml_path, env_path, viewer_flag=False):
        IK_PARAMS = {
            "position_cost": 0.5,
            "orientation_cost": 0.1,
            "lm_damping": 0.3,
            "base_link": "base_link",
            "ee_link": "link6",
            "ee_site": "attachment_site"
        }
        self.model = mujoco.MjModel.from_xml_path(env_path)
        self.data = mujoco.MjData(self.model)
        self.kinematics = MinkIKKinematics(
            urdf_path=urdf_path,
            xml_path=xml_path,
            **IK_PARAMS
        )
        self.viewer_flag = viewer_flag
        if viewer_flag:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def forward(self, action):
        np.zeros(26)
        xyz = action[8:11]
        quat = action[11:15]
        right_joints = self.kinematics.inverse_kinematics_from_xyz_wxyz(
                xyz,
                quat,
                filter_limits=False,
                filter_ls=False,
                debug=False,
                init_joints=None,  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
            )
        
        xyz = action[16:19]
        quat = action[19:23]
        left_joints = self.kinematics.inverse_kinematics_from_xyz_wxyz(
                xyz,
                quat,
                filter_limits=False,
                filter_ls=False,
                debug=False,
                init_joints=None,  # 使用默认初始值，与 arm_panda.py 的初始化逻辑对应
            )
        
        self.data.qpos[18:24] = right_joints[0]
        self.data.qpos[10:16] = left_joints[0]
        # self.data.qpos[18:24] = left_joints[0]
        # self.data.qpos[10:16] = right_joints[0]
        right_gripper = -0.05 if action[15] < 0.5 else 0.0
        left_gripper = -0.05 if action[23] < 0.5 else 0.0
        self.data.qpos[24:26] = right_gripper
        self.data.qpos[16:18] = left_gripper

        self.data.qvel[:] = np.zeros(26)
        mujoco.mj_step(self.model, self.data)
        return self.check_collision()

    def check_collision(self):
        if self.data.ncon == 0:
            return False

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if con.geom1 == 0 or con.geom2 == 0:
                continue
            geom1 = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                con.geom1
            )
            geom2 = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                con.geom2
            )
            print(f"Contact {i}: {geom1} <-> {geom2}")
            return True

        return False

    def update_viewer(self):
        if self.viewer_flag:
            self.viewer.sync()

if __name__ == "__main__":
    # 配置路径
    XML_PATH = "assets/arm_mink/nscene.xml"
    URDF_PATH = "assets/arm_mink/arm.urdf"
    ENV_PATH = "assets/wheel_robot_desktop/robot_wheel.xml"
    DATASET_PATH = 'real_robot_data/data_20260121_191814_re'
    DATASET_PATH = 'real_robot_data/data_20260121_191404'

    dataset = LeRobotDataset(repo_id='replay', root=DATASET_PATH, video_backend='pyav')
    actions = []
    for i in range(len(dataset)):
        actions.append(dataset[i]['observation.state'])
    
    # 创建控制器实例
    controller = CollisionDetector(URDF_PATH, XML_PATH, ENV_PATH, viewer_flag=True)
    print('start!')

    for action in actions:
        start = time.time()
        controller.forward(action)
        controller.update_viewer()
        end = time.time()
        print(f"Time taken: {end - start} seconds")
        time.sleep(0.1)

