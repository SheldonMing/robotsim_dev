"""环境自检：验证仿真核心依赖可导入、eaik IK 可用、MuJoCo 离屏渲染可用。"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

results = []

def check(name, fn):
    try:
        info = fn()
        results.append((name, "OK", info or ""))
    except Exception as e:
        results.append((name, "FAIL", f"{type(e).__name__}: {e}"))

check("eaik UrdfRobot", lambda: __import__("eaik.IK_URDF", fromlist=["UrdfRobot"]).UrdfRobot.__name__)
check("mujoco", lambda: __import__("mujoco").__version__)
check("mink", lambda: __import__("mink").__version__)

def _render():
    import mujoco
    xml = os.path.join(os.path.dirname(__file__), "..", "assets", "wheel_robot_1211", "robot_wheel.xml")
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, height=240, width=320)
    r.update_scene(data, camera="ground_cam")
    img = r.render()
    r.close()
    return f"qpos={model.nq}, render shape={img.shape}, mean={img.mean():.1f}"

check("mujoco load+render(EGL)", _render)

for name, status, info in results:
    print(f"[{status}] {name}: {info}")

sys.exit(0 if all(s == "OK" for _, s, _ in results) else 1)