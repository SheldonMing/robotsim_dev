import multiprocessing as mp
import numpy as np
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class ParallelSimManager:
    """
    固定数量 MuJoCo 仿真进程管理器
    - action 定向发送到指定 env_id
    - env 阻塞等待 action
    - step 后返回 obs（带 env_id）
    """

    def __init__(
        self,
        num_envs: int,
        xml_path: str,
        urdf_path: str,
        start_method: str = "fork",
    ):
        self.num_envs = num_envs
        self.xml_path = xml_path
        self.urdf_path = urdf_path

        # fork 启动（Linux 专用；Windows 需改 spawn 并保证参数可 pickle）
        mp.set_start_method(start_method, force=True)

        # 通信拓扑：每个 env 一条专属 action 队列（定向下发），共用一条结果队列（按 env_id 分拣）
        self.action_queues = [mp.Queue() for _ in range(num_envs)]
        self.result_queue = mp.Queue()
        self.processes = []

        self._launch_workers()

    # ------------------------------------------------
    # Worker 进程
    # ------------------------------------------------
    @staticmethod
    def _worker_loop(
        env_id: int,
        action_queue,
        result_queue,
        xml_path,
        urdf_path,
    ):
        print(f"[Worker {env_id}] 初始化仿真")

        # 延迟导入：让重依赖只在子进程加载
        from envs.env import RobotController

        # 无窗口、无 ZMQ 推流的纯后台仿真
        controller = RobotController(
            xml_path,
            urdf_path,
            viewer_flag=False,
            socket_flag=False
        )

        step_counter = 0

        # 消息协议：None=退出；{"reset":True}=复位；{"done":True}=结束；{"action":...}=步进
        while True:
            msg = action_queue.get()  # 阻塞
            if msg is None:
                break

            if msg.get("reset", False):
                controller.reset()
                step_counter = 0
                continue

            if msg.get("done", False):
                break

            action = msg["action"]
            step_id = msg.get("step_id", step_counter)

            obs = controller.step(action)

            result_queue.put({
                "env_id": env_id,
                "step_id": step_id,
                "obs": obs
            })

            step_counter += 1

        print(f"[Worker {env_id}] 退出")

    # ------------------------------------------------
    # 启动进程
    # ------------------------------------------------
    def _launch_workers(self):
        for env_id in range(self.num_envs):
            p = mp.Process(
                target=self._worker_loop,
                args=(
                    env_id,
                    self.action_queues[env_id],
                    self.result_queue,
                    self.xml_path,
                    self.urdf_path,
                )
            )
            p.start()
            self.processes.append(p)
            print(f"[Main] 启动 env {env_id}, PID={p.pid}")

    # ------------------------------------------------
    # 对外 API
    # ------------------------------------------------
    def reset(self, env_id: int):
        self.action_queues[env_id].put({"reset": True})

    def step(self, env_id: int, action, step_id=None, timeout=None):
        """
        同步 step：发送 action → 等待该 env 的 obs
        """
        self.action_queues[env_id].put({
            "action": action,
            "step_id": step_id,
        })

        start_time = time.time()
        while True:
            if timeout is not None and time.time() - start_time > timeout:
                raise TimeoutError(f"env {env_id} step timeout")

            res = self.result_queue.get()
            if res["env_id"] == env_id:
                return res
            else:
                # 非本 env 的结果，放回队列
                self.result_queue.put(res)

    def close(self):
        """向所有 worker 发退出信号并等待进程结束"""
        for q in self.action_queues:
            q.put(None)

        for p in self.processes:
            p.join()

        print("[Main] 所有 env 已关闭")


# ==================================================
# 测试用例
# ==================================================
if __name__ == "__main__":
    XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
    URDF_PATH = "assets/arm_inverse_1211/arm.urdf"

    manager = ParallelSimManager(
        num_envs=3,
        xml_path=XML_PATH,
        urdf_path=URDF_PATH,
    )

    # reset
    for i in range(manager.num_envs):
        manager.reset(i)

    # mock model
    def fake_model(obs, env_id):
        import torch
        a = np.zeros(24, dtype=np.float32)
        a[env_id % 6] = 0.2
        # 旋转增量设为单位四元数（wxyz），零四元数会被 scipy 拒绝
        a[11] = 1.0
        a[19] = 1.0
        # env.step 内部调用 action.cpu()，需要 torch tensor 而非 numpy
        return torch.from_numpy(a)

    last_obs = {i: None for i in range(manager.num_envs)}

    for t in range(5):
        print(f"\n[Main] Step {t}")
        for env_id in range(manager.num_envs):
            action = fake_model(last_obs[env_id], env_id)
            res = manager.step(env_id, action, step_id=t)
            print(f"[Main] env {env_id} → step {res['step_id']}")
            last_obs[env_id] = res["obs"]

    manager.close()
