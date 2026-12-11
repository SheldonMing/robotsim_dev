import sys
import os
import time
import multiprocessing as mp
from queue import Empty
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.env import RobotController
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ---------------------- 全局配置：5个不同轨迹的数据集路径 ----------------------
# 替换为你实际的5个轨迹数据集路径
TRAJ_DATASETS = {
    "traj_0": "data18/data_20251218_215457",
    "traj_1": "data18/data_20251218_215153",
    "traj_2": "data18/data_20251218_215336",

    "traj_3": "data18/data_20251218_215457",
    "traj_4": "data18/data_20251218_215153",
    "traj_6": "data18/data_20251218_215336",

    "traj_7": "data18/data_20251218_215457",
    "traj_8": "data18/data_20251218_215153",
    "traj_9": "data18/data_20251218_215336",
}
# 仿真XML/URDF路径（所有轨迹共用同一机器人模型，可按需修改）
XML_PATH = "assets/wheel_robot_1211/robot_wheel.xml"
URDF_PATH = r"assets/arm_inverse_1211/arm.urdf"

# ---------------------- 子进程仿真函数：运行单个完整轨迹 ----------------------
def sim_worker(traj_id, traj_name, dataset_path, result_queue, xml_path, urdf_path):
    """
    子进程：运行单个完整轨迹的仿真
    参数：
        traj_id: 轨迹编号（0-4）
        traj_name: 轨迹名称（如"traj_0"）
        dataset_path: 该轨迹的数据集路径
        result_queue: 结果队列，用于返回仿真统计结果
        xml_path/urdf_path: 机器人模型路径
    """
    try:
        # 1. 初始化仿真控制器和数据集（每个轨迹独立实例）
        print(f"[轨迹{traj_id}-{traj_name}] 开始初始化仿真环境...")
        controller = RobotController(xml_path, urdf_path, viewer_flag=False, socket_flag=False)
        dataset = LeRobotDataset(repo_id='replay', root=dataset_path, video_backend='pyav')
        traj_length = len(dataset)
        print(f"[轨迹{traj_id}-{traj_name}] 数据集加载完成，轨迹长度：{traj_length}步")

        # 2. 运行完整轨迹仿真
        start_traj = time.time()
        step_times = []
        for step_idx in range(traj_length):
            step_start = time.time()
            # 执行单步仿真（加载当前轨迹的控制指令）
            controller.step(dataset[step_idx]['control'])
            step_time = time.time() - step_start
            step_times.append(step_time)
            # 打印单步日志（可选，减少输出可提升速度）
            if step_idx % 50 == 0:
                print(f"[轨迹{traj_id}-{traj_name}] 完成第{step_idx}/{traj_length}步，耗时：{step_time:.4f}s")

        # 3. 计算仿真统计结果
        total_traj_time = time.time() - start_traj
        avg_step_time = np.mean(step_times)
        max_step_time = np.max(step_times)
        min_step_time = np.min(step_times)

        # 4. 将结果放入队列（返回主进程）
        result_queue.put({
            "traj_id": traj_id,
            "traj_name": traj_name,
            "traj_length": traj_length,
            "total_time": total_traj_time,
            "avg_step_time": avg_step_time,
            "max_step_time": max_step_time,
            "min_step_time": min_step_time,
            "success": True
        })
        print(f"[轨迹{traj_id}-{traj_name}] 仿真完成！总耗时：{total_traj_time:.2f}s，平均步长：{avg_step_time:.4f}s")

    except Exception as e:
        # 捕获异常，返回错误信息
        result_queue.put({
            "traj_id": traj_id,
            "traj_name": traj_name,
            "success": False,
            "error": str(e)
        })
        print(f"[轨迹{traj_id}-{traj_name}] 仿真失败！错误：{e}")
    finally:
        # 确保控制器资源释放
        if 'controller' in locals():
            del controller

# ---------------------- 主程序：启动多轨迹并行仿真 ----------------------
if __name__ == "__main__":
    # 设置多进程启动方式（Jetson/Linux用fork，Windows用spawn）
    mp.set_start_method('fork', force=True)

    # 1. 创建结果队列（主进程收集各轨迹的仿真结果）
    result_queue = mp.Queue()

    # 2. 启动工作进程（每个轨迹一个进程）
    processes = []
    for traj_id, (traj_name, dataset_path) in enumerate(TRAJ_DATASETS.items()):
        p = mp.Process(
            target=sim_worker,
            args=(traj_id, traj_name, dataset_path, result_queue, XML_PATH, URDF_PATH)
        )
        p.start()
        processes.append(p)
        print(f"主进程：启动轨迹{traj_id}-{traj_name}的仿真进程（PID：{p.pid}）")

    # 3. 主进程收集所有轨迹的仿真结果
    print("\n===== 开始并行运行5个轨迹仿真 =====")
    start_all = time.time()
    results = []
    # 等待所有轨迹仿真完成
    while len(results) < len(TRAJ_DATASETS):
        try:
            res = result_queue.get(timeout=10)  # 超时时间可根据轨迹长度调整
            results.append(res)
            if res["success"]:
                print(f"\n主进程：轨迹{res['traj_id']}-{res['traj_name']}仿真成功！")
                print(f"  - 轨迹长度：{res['traj_length']}步")
                print(f"  - 总耗时：{res['total_time']:.2f}s")
                print(f"  - 平均步长：{res['avg_step_time']:.4f}s")
            else:
                print(f"\n主进程：轨迹{res['traj_id']}-{res['traj_name']}仿真失败！错误：{res['error']}")
        except Empty:
            print("主进程：等待轨迹仿真结果中...")
            continue

    # 4. 等待所有进程结束（确保资源释放）
    for p in processes:
        p.join()
        print(f"\n主进程：轨迹进程（PID：{p.pid}）已退出")

    # 5. 汇总并打印所有轨迹的仿真结果
    total_all_time = time.time() - start_all
    print("\n===== 所有轨迹仿真完成！汇总结果 =====")
    print(f"总并行耗时：{total_all_time:.2f}s")
    print("-" * 60)
    for res in sorted(results, key=lambda x: x["traj_id"]):
        if res["success"]:
            print(f"轨迹{res['traj_id']}-{res['traj_name']}: "
                  f"长度{res['traj_length']}步 | 总耗时{res['total_time']:.2f}s | "
                  f"平均步长{res['avg_step_time']:.4f}s")
        else:
            print(f"轨迹{res['traj_id']}-{res['traj_name']}: 失败（{res['error']}）")
    print("-" * 60)

    # 计算并行加速比（对比串行运行的总耗时）
    if all(res["success"] for res in results):
        serial_total_time = sum([res["total_time"] for res in results])
        speedup = serial_total_time / total_all_time
        print(f"并行加速比：{speedup:.2f}x（串行总耗时{serial_total_time:.2f}s → 并行总耗时{total_all_time:.2f}s）")
