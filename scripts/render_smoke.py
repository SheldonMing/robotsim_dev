"""冒烟测试可视化：加载轮式双臂机器人模型，渲染 ground_cam 视角存为 PNG。"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
xml = os.path.join(ROOT, "assets", "wheel_robot_1211", "robot_wheel.xml")
out_dir = os.path.join(ROOT, "outputs")
os.makedirs(out_dir, exist_ok=True)

model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=720, width=1280)
renderer.update_scene(data, camera="ground_cam")
img = renderer.render()
renderer.close()

# ground_cam 在 MJCF 中为侧向安装，旋转 90° 摆正（与项目内相机图像处理习惯一致）
img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

out_path = os.path.join(out_dir, "sim_smoke_ground_cam.png")
cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("saved:", out_path, "shape:", img.shape)