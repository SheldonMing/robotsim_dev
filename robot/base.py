import mujoco
import numpy as np
import cv2
import mujoco.viewer

import zmq
import cv2
import time
import numpy as np
import random

def pad_and_resize(image, target_size=256, pad_value=0):
    """
    对图像进行等比例补边对齐，再缩放到目标尺寸（默认256×256）
    :param image: 输入图像（cv2读取的numpy数组，支持RGB/灰度图）
    :param target_size: 最终缩放的目标尺寸（正方形边长）
    :param pad_value: 补边的填充值，默认0（黑色），RGB图可设为(255,255,255)白色
    :return: 处理后的256×256图像
    """
    # 获取图像原始尺寸
    h, w = image.shape[:2]
    max_dim = max(h, w)
    
    # 计算补边的上下左右像素数（居中对齐）
    top = (max_dim - h) // 2
    bottom = max_dim - h - top
    left = (max_dim - w) // 2
    right = max_dim - w - left
    
    # 执行补边操作
    # 判断是灰度图还是RGB图，选择对应的填充模式
    if len(image.shape) == 3:
        # RGB图像：填充值为3通道
        padded_img = cv2.copyMakeBorder(image, top, bottom, left, right, 
                                        cv2.BORDER_CONSTANT, value=pad_value)
    else:
        # 灰度图像：填充值为单通道
        padded_img = cv2.copyMakeBorder(image, top, bottom, left, right, 
                                        cv2.BORDER_CONSTANT, value=pad_value)
    
    # 缩放到目标尺寸（256×256）
    resized_img = cv2.resize(padded_img, (target_size, target_size), 
                             interpolation=cv2.INTER_LINEAR)
    
    return resized_img

class SimEnv:
    """MuJoCo 仿真环境：加载 MJCF 模型，按关节目标驱动，渲染多路相机并经 ZMQ 推流。"""

    def __init__(self, xml_path, camera_names=("cam0",), viewer_flag=False, socket_flag=True):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.socket_flag = socket_flag

        # 获取相机 ID
        self.camera_names = camera_names
        self.cam_ids = []
        for name in camera_names:
            print("camera name:", name)
            try:
                self.cam_ids.append(self.model.camera(name).id)
            except KeyError:
                raise ValueError(f"Camera '{name}' 不存在，请检查 MJCF 是否包含该相机")

        # 构造渲染器：头部/地面相机 720p 横屏，腕部相机 480x640 竖屏
        self.renderer_head = mujoco.Renderer(self.model, height=720, width=1280)
        self.renderer_hand = mujoco.Renderer(self.model, height=640, width=480)
        
        self.viewer_flag = viewer_flag
        if viewer_flag:
            # 被动式可视化窗口（需图形环境，WSLg 可用）
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        # with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
        #     while viewer.is_running():
        #         mujoco.mj_step(self.model, self.data)
        #         viewer.sync()


        context = zmq.Context()
        if self.socket_flag:
            self.socket = context.socket(zmq.PUB)
            self.socket.bind("tcp://*:5300")  # 监听5300端口

        print("init_done")

    def reset(self, action=None):
        """复位到模型初始状态并前向运动学刷新，返回首帧观测"""
        if action ==None:
            action = 0
        self.data.qpos[:] = action
        self.data.qvel[:] = action
        mujoco.mj_resetData(self.model, self.data)  # 恢复 XML 定义的初始 qpos/qvel
        mujoco.mj_forward(self.model, self.data)   # 只算运动学/接触，不推进时间
        return self._get_obs()

    def step(self, action):
        """单步仿真：写入关节目标 → 物理步进 → 采集观测（gym 风格接口）"""
        # print(action)
        self._apply_action(action)
        if self.viewer_flag:
            if self.viewer.is_running():
                self.viewer.sync()
        # print(self.data.ctrl)
        mujoco.mj_step(self.model, self.data)
        

        obs = self._get_obs()
        reward = self.compute_reward()
        done = self.is_done()
        return obs, reward, done, {}

    # ================================
    # 关键：新版 MuJoCo 渲染接口
    # ================================
    def _get_obs(self):
        """采集观测：各相机 RGB（统一 256x256）+ 关节状态；另拼双目大图经 ZMQ 推流"""
        obs = {
            "rgb": [],
            "state": self.data.qpos.copy(),
        }

        # 假设self是包含mujoco模型/数据/renderer的类实例
        for cam_id in self.cam_ids:
            # ========== 核心修复1：正确切换相机（新版Mujoco Renderer API） ==========
            # 方式1：通过相机名称/ID指定（推荐，兼容官方文档）
            # update_scene时传入camera_id/camera_name，覆盖默认相机
            if cam_id > 2:
                self.renderer = self.renderer_hand
            else:
                self.renderer = self.renderer_head
            self.renderer.update_scene(self.data, camera=cam_id)  # 关键：这里指定相机
            
            # 方式2（备选）：若cam_id是相机名称，也可直接传字符串（比如"cam_left"）
            # self.renderer.update_scene(self.data, camera=str(cam_id))

            # ========== 核心修复2：渲染图像（确保基于切换后的相机） ==========
            img = self.renderer.render()  # 此时渲染的是指定cam_id的视角
            # print(f"Rendered image from camera ID {cam_id} with shape {img.shape}")

            # ========== 原有逻辑（保留，仅做格式校验） ==========
            # MJCF 中相机为倒装，两次翻转 = 旋转 180° 摆正
            img_save = cv2.flip(img, 0)  # 垂直翻转
            img_save = cv2.flip(img_save, 1)  # 水平翻转
            # img_save = cv2.cvtColor(img_save, cv2.COLOR_RGB2BGR)  # 转为BGR格式以保存/显示
            # 左右腕部相机（id 3/4）额外逆时针转 90°
            if cam_id == 3:
                img_save = cv2.rotate(img_save, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if cam_id == 4:
                img_save = cv2.rotate(img_save, cv2.ROTATE_90_COUNTERCLOCKWISE)
            obs["rgb"].append(img_save)

            # 动态窗口名称
            window_name = f"cam_{cam_id}"

            # 显示图像（cv2.imshow会自动忽略alpha通道，不影响显示）
            # cv2.imshow(window_name, img_save)
            # cv2.waitKey(1)  # 确保窗口刷新（1ms延迟）

        # 拼接Alpha通道（注意：cv2.imencode不支持透明通道，jpg会丢弃alpha，建议用png）
        alpha_channel = np.ones((720, 2560), dtype=np.uint8) * 255
        draw_pic = np.ones((720, 2560, 3), dtype=np.uint8) * 255

        # draw_pic[0:480, 320:960] = obs["rgb"][3]
        # draw_pic[0:480, 960:1600] = obs["rgb"][2]
        # draw_pic[0:480, 1600:2240] = obs["rgb"][4]
        # 拼接左右目画面为 2560x720 大图（右目在左半、左目在右半），供前端预览
        l_p = cv2.resize(obs['rgb'][1], (1280, 720))
        r_p = cv2.resize(obs['rgb'][2], (1280, 720))
        draw_pic[0:720,0:1280] = r_p
        draw_pic[:,1280:] = l_p
        img_with_alpha = np.dstack((draw_pic, alpha_channel))  # RGB+Alpha (H,W,4)
        
        # 修复：jpg不支持alpha，改用png编码（否则alpha通道无效  # 改用png
        img_with_alpha = cv2.cvtColor(img_with_alpha, cv2.COLOR_RGB2BGR)
        img_with_alpha = cv2.cvtColor(img_with_alpha, cv2.COLOR_RGBA2BGRA)
        _, buf = cv2.imencode('.jpg', img_with_alpha)
        # cv2.imshow("d", img_with_alpha)
        # cv2.waitKey(1)
        if self.socket_flag==True:
            self.socket.send(buf.tobytes())  # JPEG 字节流经 5300 端口 PUB 给订阅端
        # 各路相机统一补边缩放为 256x256，作为模型输入尺寸
        for i, single_obs in enumerate(obs['rgb']):
            obs["rgb"][i] = pad_and_resize(single_obs, 256)
        # if cam_id == 2:
        #     # img_with_alpha = cv2.resize(img_with_alpha, (2560,720))
        #     _, buf = cv2.imencode('.jpg', img_with_alpha)
        #     self.socket.send(buf.tobytes())
        # if cam_id == 3 or cam_id == 4:
        #     # rotate hand camera image
        #     img_with_alpha = cv2.rotate(img_with_alpha, cv2.ROTATE_90_COUNTERCLOCKWISE)
                       
        # cv2.imshow("dd", draw_pic)
        # cv2.waitKey(1)

        return obs

    # ========== 控制 ==========
    def _apply_action(self, action):
        """运动学驱动：直接写 qpos 目标（非力矩控制），物理步进将其视为下一状态"""
        # 限幅关节速度，防止数值爆炸
        self.data.qvel = np.clip(self.data.qvel, -10, 10)
        if len(action) == 26:
            # 26 维 = 机器人本体关节目标，跳过前 7 维物体自由关节
            self.data.qpos[7:] = action
        else:
            # 33 维 = 含物体自由关节的完整状态
            self.data.qpos[:] = action

    # ========== 任务接口（空实现） ==========
    def compute_reward(self):
        return 0.0

    def is_done(self):
        return False
    

