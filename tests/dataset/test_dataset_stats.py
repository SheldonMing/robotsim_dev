"""
LeRobot 数据集统计信息和元数据读取测试脚本

功能：
1. 加载 LeRobot 格式的数据集
2. 打印数据集元数据 (info.json)
3. 打印数据集统计信息 (stats.json)
4. 显示样本数据结构
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from pprint import pprint
import glob
import pyarrow.parquet as pq

# 添加项目根目录到路径
ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def load_json_file(file_path: str) -> dict:
    """加载 JSON 文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def print_separator(title: str, char: str = "=", width: int = 60):
    """打印分隔符"""
    print(f"\n{char * width}")
    print(f" {title}")
    print(f"{char * width}")


def print_metadata(dataset_path: str):
    """打印数据集元数据 (info.json)"""
    info_path = os.path.join(dataset_path, "meta", "info.json")
    
    if not os.path.exists(info_path):
        print(f"[错误] 元数据文件不存在: {info_path}")
        return None
    
    info = load_json_file(info_path)
    
    print_separator("数据集元数据 (info.json)")
    
    # 基本信息
    print(f"\n【基本信息】")
    print(f"  - LeRobot 版本: {info.get('codebase_version', 'N/A')}")
    print(f"  - 机器人类型: {info.get('robot_type', 'N/A')}")
    print(f"  - 总 Episode 数: {info.get('total_episodes', 'N/A')}")
    print(f"  - 总帧数: {info.get('total_frames', 'N/A')}")
    print(f"  - 总任务数: {info.get('total_tasks', 'N/A')}")
    print(f"  - FPS: {info.get('fps', 'N/A')}")
    
    # 存储信息
    print(f"\n【存储信息】")
    print(f"  - Chunk 大小: {info.get('chunks_size', 'N/A')}")
    print(f"  - 数据文件大小: {info.get('data_files_size_in_mb', 'N/A')} MB")
    print(f"  - 视频文件大小: {info.get('video_files_size_in_mb', 'N/A')} MB")
    print(f"  - 数据路径模板: {info.get('data_path', 'N/A')}")
    print(f"  - 视频路径模板: {info.get('video_path', 'N/A')}")
    
    # 数据划分
    print(f"\n【数据划分】")
    splits = info.get('splits', {})
    for split_name, split_range in splits.items():
        print(f"  - {split_name}: {split_range}")
    
    # 特征定义
    print(f"\n【特征定义】")
    features = info.get('features', {})
    for feature_name, feature_info in features.items():
        dtype = feature_info.get('dtype', 'N/A')
        shape = feature_info.get('shape', 'N/A')
        print(f"  - {feature_name}:")
        print(f"      dtype: {dtype}, shape: {shape}")
        if dtype == 'video':
            video_info = feature_info.get('info', {})
            print(f"      video: {video_info.get('video.width', 'N/A')}x{video_info.get('video.height', 'N/A')}, "
                  f"codec: {video_info.get('video.codec', 'N/A')}, fps: {video_info.get('video.fps', 'N/A')}")
    
    return info


def print_stats(dataset_path: str):
    """打印数据集统计信息 (stats.json)"""
    stats_path = os.path.join(dataset_path, "meta", "stats.json")
    
    if not os.path.exists(stats_path):
        print(f"[错误] 统计文件不存在: {stats_path}")
        return None
    
    stats = load_json_file(stats_path)
    
    print_separator("数据集统计信息 (stats.json)")
    
    for feature_name, feature_stats in stats.items():
        print(f"\n【{feature_name}】")
        
        # 检查是否有统计数据
        if isinstance(feature_stats, dict):
            mean = feature_stats.get('mean', None)
            std = feature_stats.get('std', None)
            min_val = feature_stats.get('min', None)
            max_val = feature_stats.get('max', None)
            
            if mean is not None:
                if isinstance(mean, list):
                    print(f"  - Mean (前5维): {mean[:5]}...")
                    print(f"  - Std  (前5维): {std[:5] if std else 'N/A'}...")
                    print(f"  - Min  (前5维): {min_val[:5] if min_val else 'N/A'}...")
                    print(f"  - Max  (前5维): {max_val[:5] if max_val else 'N/A'}...")
                else:
                    print(f"  - Mean: {mean}")
                    print(f"  - Std: {std}")
                    print(f"  - Min: {min_val}")
                    print(f"  - Max: {max_val}")
        else:
            print(f"  - 值: {feature_stats}")
    
    return stats


def print_sample_data(dataset: LeRobotDataset, num_samples: int = 3):
    """打印样本数据结构"""
    print_separator("样本数据结构")
    
    print(f"\n数据集长度: {len(dataset)}")
    
    if len(dataset) == 0:
        print("[警告] 数据集为空")
        return
    
    # 打印第一帧的结构
    sample = dataset[0]
    print(f"\n【帧数据键】")
    for key in sample.keys():
        value = sample[key]
        if hasattr(value, 'shape'):
            print(f"  - {key}: shape={value.shape}, dtype={value.dtype}")
        elif hasattr(value, '__len__') and not isinstance(value, str):
            print(f"  - {key}: len={len(value)}, type={type(value).__name__}")
        else:
            print(f"  - {key}: {value}")
    
    # 打印几个样本的状态和动作
    print(f"\n【前 {num_samples} 帧的 state 和 action】")
    for i in range(min(num_samples, len(dataset))):
        frame = dataset[i]
        print(f"\n  帧 {i}:")
        print(f"    episode_index: {frame.get('episode_index', 'N/A')}")
        print(f"    frame_index: {frame.get('frame_index', 'N/A')}")
        
        if 'observation.state' in frame:
            state = np.asarray(frame['observation.state'])
            print(f"    state (后6维): {state[6:].round(4).tolist()}")
        
        if 'action' in frame:
            action = np.asarray(frame['action'])
            print(f"    action (后6维): {action[6:].round(4).tolist()}")
        
        if 'control' in frame:
            control = np.asarray(frame['control'])
            print(f"    control (后6维): {control[6:].round(4).tolist()}")


def print_episode_info(dataset: LeRobotDataset):
    """打印 Episode 信息"""
    print_separator("Episode 信息")
    
    if len(dataset) == 0:
        print("[警告] 数据集为空")
        return
    
    # 统计每个 episode 的帧数
    episode_frames = {}
    for i in range(len(dataset)):
        frame = dataset[i]
        ep_idx = frame.get('episode_index', 0)
        if isinstance(ep_idx, (np.ndarray, np.generic)):
            ep_idx = int(ep_idx)
        episode_frames[ep_idx] = episode_frames.get(ep_idx, 0) + 1
    
    print(f"\n总 Episode 数: {len(episode_frames)}")
    print(f"\n【各 Episode 帧数】")
    
    total_frames = 0
    for ep_idx in sorted(episode_frames.keys()):
        count = episode_frames[ep_idx]
        total_frames += count
        duration = count / 30.0  # 假设 30 FPS
        print(f"  - Episode {ep_idx}: {count} 帧 ({duration:.2f} 秒)")
    
    print(f"\n平均每 Episode 帧数: {total_frames / len(episode_frames):.1f}")


def load_action_from_parquet(dataset_path: str) -> tuple:
    """
    直接从 parquet 文件加载 action 和 episode_index 列
    比通过 LeRobotDataset 获取 frame 快很多（避免加载视频/图像）
    
    Returns:
        (actions, episode_indices): numpy arrays
    """
    data_dir = os.path.join(dataset_path, "data")
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "**/*.parquet"), recursive=True))
    
    if not parquet_files:
        print(f"[错误] 未找到 parquet 文件: {data_dir}")
        return None, None
    
    all_actions = []
    all_episode_indices = []
    
    for pq_file in parquet_files:
        # 只读取需要的列
        table = pq.read_table(pq_file, columns=['action', 'episode_index'])
        df = table.to_pandas()
        
        all_actions.extend(df['action'].tolist())
        all_episode_indices.extend(df['episode_index'].tolist())
    
    return np.array(all_actions), np.array(all_episode_indices)


def print_episode_initial_states(dataset_path: str):
    """
    打印每条轨迹（episode）的开始第一帧的 state 数据
    用于检查初始化位置是否有差异
    
    直接从 parquet 文件读取，速度快
    """
    print_separator("各 Episode 初始 State 数据")
    
    data_dir = os.path.join(dataset_path, "data")
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "**/*.parquet"), recursive=True))
    
    if not parquet_files:
        print(f"[错误] 未找到 parquet 文件: {data_dir}")
        return
    
    # 读取所有数据
    all_states = []
    all_episode_indices = []
    all_frame_indices = []
    
    for pq_file in parquet_files:
        table = pq.read_table(pq_file, columns=['observation.state', 'episode_index', 'frame_index'])
        df = table.to_pandas()
        
        all_states.extend(df['observation.state'].tolist())
        all_episode_indices.extend(df['episode_index'].tolist())
        all_frame_indices.extend(df['frame_index'].tolist())
    
    # 按 episode 分组，找到每个 episode 的第一帧
    episode_first_frames = {}  # {episode_idx: {'frame_index': int, 'state': array}}
    
    for i in range(len(all_states)):
        ep_idx = int(all_episode_indices[i])
        frame_idx = int(all_frame_indices[i])
        state = np.array(all_states[i])
        
        if ep_idx not in episode_first_frames or frame_idx < episode_first_frames[ep_idx]['frame_index']:
            episode_first_frames[ep_idx] = {
                'frame_index': frame_idx,
                'state': state
            }
    
    print(f"\n共 {len(episode_first_frames)} 条轨迹")
    print(f"\n【各 Episode 初始 State】")
    
    # 收集所有初始 state 用于统计
    all_initial_states = []
    
    for ep_idx in sorted(episode_first_frames.keys()):
        data = episode_first_frames[ep_idx]
        state = data['state']
        all_initial_states.append(state)
        
        print(f"\n  Episode {ep_idx} (frame {data['frame_index']}):")
        print(f"    state 维度: {state.shape}")
        
        # 分段打印 state 数据（假设双臂机器人格式）
        if len(state) >= 8:
            print(f"    [0:8]   底盘/基座: {state[:8].round(4).tolist()}")
        if len(state) >= 16:
            print(f"    [8:16]  右臂位姿:  {state[8:16].round(4).tolist()}")
        if len(state) >= 24:
            print(f"    [16:24] 左臂位姿:  {state[16:24].round(4).tolist()}")
        if len(state) > 24:
            print(f"    [24:]   其他:      {state[24:].round(4).tolist()}")
    
    # 计算初始位置的统计信息（差异分析）
    if len(all_initial_states) > 1:
        all_initial_states = np.array(all_initial_states)
        
        print(f"\n【初始 State 统计分析】")
        print(f"  - Mean:  {np.mean(all_initial_states, axis=0).round(4).tolist()}")
        print(f"  - Std:   {np.std(all_initial_states, axis=0).round(4).tolist()}")
        print(f"  - Min:   {np.min(all_initial_states, axis=0).round(4).tolist()}")
        print(f"  - Max:   {np.max(all_initial_states, axis=0).round(4).tolist()}")
        print(f"  - Range: {(np.max(all_initial_states, axis=0) - np.min(all_initial_states, axis=0)).round(4).tolist()}")
        
        # 计算各维度的变异系数（CV），用于识别差异较大的维度
        mean_vals = np.mean(all_initial_states, axis=0)
        std_vals = np.std(all_initial_states, axis=0)
        # 避免除零
        cv = np.where(np.abs(mean_vals) > 1e-6, std_vals / np.abs(mean_vals), 0)
        
        # 找出差异较大的维度（std > 0.01）
        high_var_dims = np.where(std_vals > 0.01)[0]
        if len(high_var_dims) > 0:
            print(f"\n【差异较大的维度（std > 0.01）】")
            for dim in high_var_dims:
                print(f"    维度 {dim}: std={std_vals[dim]:.4f}, range=[{np.min(all_initial_states[:, dim]):.4f}, {np.max(all_initial_states[:, dim]):.4f}]")


def plot_dual_arm_xyz_trajectory(dataset_path: str):
    """
    绘制双臂 xyz 轨迹的 3D 图
    - 右臂: action[8:11]  (r_x, r_y, r_z)
    - 左臂: action[16:19] (l_x, l_y, l_z)
    
    直接从 parquet 文件读取，速度快
    """
    print_separator("绘制双臂 XYZ 轨迹 3D 图")
    
    # 直接从 parquet 加载，只读取 action 和 episode_index 列
    print("\n正在从 parquet 文件加载数据（仅 action + episode_index）...")
    actions, episode_indices = load_action_from_parquet(dataset_path)
    
    if actions is None or len(actions) == 0:
        print("[警告] 数据集为空或加载失败")
        return
    
    print(f"加载完成，共 {len(actions)} 帧")
    
    # 定义双臂索引
    arm_configs = {
        'right': {'indices': (8, 11), 'title': 'Right Arm (action[8:11])'},
        'left': {'indices': (16, 19), 'title': 'Left Arm (action[16:19])'}
    }
    
    # 按 episode 分组收集双臂轨迹数据
    trajectories = {
        'right': {},  # {episode_idx: {'x': [], 'y': [], 'z': []}}
        'left': {}
    }
    
    print("正在收集轨迹数据...")
    for i in range(len(actions)):
        ep_idx = int(episode_indices[i])
        action = actions[i]
        
        for arm_name, config in arm_configs.items():
            start_idx, end_idx = config['indices']
            
            if ep_idx not in trajectories[arm_name]:
                trajectories[arm_name][ep_idx] = {'x': [], 'y': [], 'z': []}
            
            if len(action) >= end_idx:
                trajectories[arm_name][ep_idx]['x'].append(action[start_idx])
                trajectories[arm_name][ep_idx]['y'].append(action[start_idx + 1])
                trajectories[arm_name][ep_idx]['z'].append(action[start_idx + 2])
    
    print(f"共收集 {len(trajectories['right'])} 条轨迹")
    
    # 创建 1行2列的子图
    fig = plt.figure(figsize=(18, 8))
    
    # 分位数配置
    percentiles = [10, 50, 70, 100]
    markers = ['o', 's', 'D', '^']
    
    for plot_idx, (arm_name, arm_trajs) in enumerate(trajectories.items()):
        ax = fig.add_subplot(1, 2, plot_idx + 1, projection='3d')
        
        # 使用不同颜色绘制每条轨迹
        colors = plt.cm.rainbow(np.linspace(0, 1, len(arm_trajs)))
        
        # 绘制原点
        ax.scatter(0, 0, 0, color='black', marker='*', s=200, label='Origin')
        
        for (ep_idx, traj), color in zip(sorted(arm_trajs.items()), colors):
            x = np.array(traj['x'])
            y = np.array(traj['y'])
            z = np.array(traj['z'])
            
            if len(x) > 0:
                # 计算每个点到原点的距离
                distances = np.sqrt(x**2 + y**2 + z**2)
                
                # 按距离排序，获取排序后的索引
                sorted_indices = np.argsort(distances)
                
                # 获取分位数对应的点
                percentile_points = []
                for p in percentiles:
                    idx = int((p / 100.0) * (len(sorted_indices) - 1))
                    sorted_idx = sorted_indices[idx]
                    percentile_points.append((x[sorted_idx], y[sorted_idx], z[sorted_idx]))
                
                # 绘制从原点经过各分位点的连线
                prev_point = (0, 0, 0)
                for j, ((px, py, pz), marker, p) in enumerate(zip(percentile_points, markers, percentiles)):
                    ax.plot([prev_point[0], px], [prev_point[1], py], [prev_point[2], pz],
                            color=color, linewidth=1.5, alpha=0.6)
                    ax.scatter(px, py, pz, color=color, marker=marker, s=60, alpha=0.8)
        
        # 设置坐标轴标签
        ax.set_xlabel('X (m)', fontsize=11)
        ax.set_ylabel('Y (m)', fontsize=11)
        ax.set_zlabel('Z (m)', fontsize=11)
        ax.set_title(arm_configs[arm_name]['title'], fontsize=13)
        
        # 添加分位数标记说明
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='*', color='black', markersize=10, linestyle='None', label='Origin'),
            Line2D([0], [0], marker='o', color='gray', markersize=7, linestyle='None', label='10%'),
            Line2D([0], [0], marker='s', color='gray', markersize=7, linestyle='None', label='50%'),
            Line2D([0], [0], marker='D', color='gray', markersize=7, linestyle='None', label='70%'),
            Line2D([0], [0], marker='^', color='gray', markersize=7, linestyle='None', label='100%'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=8)
    
    plt.suptitle('Dual Arm XYZ Trajectories by Distance Percentiles', fontsize=14, y=1.02)
    plt.tight_layout()
    
    # 保存图片
    save_path = '/tmp/dual_arm_xyz_trajectory.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n图片已保存到: {save_path}")
    
    plt.show()
    print("3D 轨迹图绘制完成！")


def plot_dual_arm_rotation_trajectory(dataset_path: str):
    """
    绘制双臂旋转（四元数）的 3D 图
    四元数格式: [w, x, y, z]
    - 右臂: action[11:15] (r_qw, r_qx, r_qy, r_qz)
    - 左臂: action[19:23] (l_qw, l_qx, l_qy, l_qz)
    
    将四元数转换为欧拉角 (roll, pitch, yaw) 进行可视化
    """
    from scipy.spatial.transform import Rotation as R
    
    print_separator("绘制双臂旋转轨迹 3D 图")
    
    # 直接从 parquet 加载
    print("\n正在从 parquet 文件加载数据...")
    actions, episode_indices = load_action_from_parquet(dataset_path)
    
    if actions is None or len(actions) == 0:
        print("[警告] 数据集为空或加载失败")
        return
    
    print(f"加载完成，共 {len(actions)} 帧")
    
    # 定义双臂索引（四元数 [w, x, y, z]）
    arm_configs = {
        'right': {'indices': (11, 15), 'title': 'Right Arm Rotation (action[11:15])'},
        'left': {'indices': (19, 23), 'title': 'Left Arm Rotation (action[19:23])'}
    }
    
    # 按 episode 分组收集双臂旋转数据（转换为欧拉角）
    trajectories = {
        'right': {},  # {episode_idx: {'roll': [], 'pitch': [], 'yaw': []}}
        'left': {}
    }
    
    print("正在收集旋转数据并转换为欧拉角...")
    for i in range(len(actions)):
        ep_idx = int(episode_indices[i])
        action = actions[i]
        
        for arm_name, config in arm_configs.items():
            start_idx, end_idx = config['indices']
            
            if ep_idx not in trajectories[arm_name]:
                trajectories[arm_name][ep_idx] = {'roll': [], 'pitch': [], 'yaw': []}
            
            if len(action) >= end_idx:
                # 获取四元数 [w, x, y, z]
                qw = action[start_idx]
                qx = action[start_idx + 1]
                qy = action[start_idx + 2]
                qz = action[start_idx + 3]
                
                # scipy 使用 [x, y, z, w] 格式
                try:
                    rot = R.from_quat([qx, qy, qz, qw])
                    euler = rot.as_euler('xyz', degrees=True)  # roll, pitch, yaw
                    trajectories[arm_name][ep_idx]['roll'].append(euler[0])
                    trajectories[arm_name][ep_idx]['pitch'].append(euler[1])
                    trajectories[arm_name][ep_idx]['yaw'].append(euler[2])
                except:
                    pass  # 跳过无效四元数
    
    print(f"共收集 {len(trajectories['right'])} 条轨迹")
    
    # 创建 1行2列的子图
    fig = plt.figure(figsize=(18, 8))
    
    # 分位数配置
    percentiles = [10, 50, 70, 100]
    markers = ['o', 's', 'D', '^']
    
    for plot_idx, (arm_name, arm_trajs) in enumerate(trajectories.items()):
        ax = fig.add_subplot(1, 2, plot_idx + 1, projection='3d')
        
        # 使用不同颜色绘制每条轨迹
        colors = plt.cm.rainbow(np.linspace(0, 1, len(arm_trajs)))
        
        # 绘制原点 (0, 0, 0)
        ax.scatter(0, 0, 0, color='black', marker='*', s=200, label='Origin')
        
        for (ep_idx, traj), color in zip(sorted(arm_trajs.items()), colors):
            roll = np.array(traj['roll'])
            pitch = np.array(traj['pitch'])
            yaw = np.array(traj['yaw'])
            
            if len(roll) > 0:
                # 计算每个点到原点的距离（在欧拉角空间）
                distances = np.sqrt(roll**2 + pitch**2 + yaw**2)
                
                # 按距离排序
                sorted_indices = np.argsort(distances)
                
                # 获取分位数对应的点
                percentile_points = []
                for p in percentiles:
                    idx = int((p / 100.0) * (len(sorted_indices) - 1))
                    sorted_idx = sorted_indices[idx]
                    percentile_points.append((roll[sorted_idx], pitch[sorted_idx], yaw[sorted_idx]))
                
                # 绘制从原点经过各分位点的连线
                prev_point = (0, 0, 0)
                for j, ((r, p, y), marker, pct) in enumerate(zip(percentile_points, markers, percentiles)):
                    ax.plot([prev_point[0], r], [prev_point[1], p], [prev_point[2], y],
                            color=color, linewidth=1.5, alpha=0.6)
                    ax.scatter(r, p, y, color=color, marker=marker, s=60, alpha=0.8)
        
        # 设置坐标轴标签
        ax.set_xlabel('Roll (°)', fontsize=11)
        ax.set_ylabel('Pitch (°)', fontsize=11)
        ax.set_zlabel('Yaw (°)', fontsize=11)
        ax.set_title(arm_configs[arm_name]['title'], fontsize=13)
        
        # 添加分位数标记说明
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='*', color='black', markersize=10, linestyle='None', label='Origin'),
            Line2D([0], [0], marker='o', color='gray', markersize=7, linestyle='None', label='10%'),
            Line2D([0], [0], marker='s', color='gray', markersize=7, linestyle='None', label='50%'),
            Line2D([0], [0], marker='D', color='gray', markersize=7, linestyle='None', label='70%'),
            Line2D([0], [0], marker='^', color='gray', markersize=7, linestyle='None', label='100%'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=8)
    
    plt.suptitle('Dual Arm Rotation (Euler Angles) by Distance Percentiles', fontsize=14, y=1.02)
    plt.tight_layout()
    
    # 保存图片
    save_path = '/tmp/dual_arm_rotation_trajectory.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n图片已保存到: {save_path}")
    
    plt.show()
    print("3D 旋转轨迹图绘制完成！")


def main():
    """主函数"""
    # 数据集路径
    dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/data_20260203_190204_20'
    # dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou'
    dataset_path = '/home/nvidia/Documents/ZED/datasets/data-20260206'
    dataset_path = '/home/nvidia/Documents/ZED/sim/real_robot_data/merged_huanshou_base'
    dataset_path = '/home/nvidia/Documents/ZED/datasets/merged_huanshou_control-state'
    
    dataset_path = '/home/nvidia/Documents/ZED/datasets/pick_apple_30_base'
    # dataset_path = '/home/nvidia/zouxiaochuan/zhenjiyanzheng_data11_control'
    
    print_separator("LeRobot 数据集分析工具", "=", 60)
    print(f"\n数据集路径: {dataset_path}")
    
    # 检查路径是否存在
    if not os.path.exists(dataset_path):
        print(f"[错误] 数据集路径不存在: {dataset_path}")
        return
    
    # 1. 打印元数据
    metadata = print_metadata(dataset_path)
    
    # 2. 打印统计信息
    stats = print_stats(dataset_path)
    
    # 3. 加载数据集并打印样本信息
    print_separator("加载数据集")
    print("\n正在加载数据集...")
    
    try:
        dataset = LeRobotDataset(
            repo_id='replay',
            root=dataset_path,
            video_backend='pyav'
        )
        print(f"数据集加载成功！")
        
        # 4. 打印样本数据
        print_sample_data(dataset, num_samples=10)
        
        # 5. 打印 Episode 信息
        # print_episode_info(dataset)
        
        # 6. 打印各 Episode 初始 State 数据
        print_episode_initial_states(dataset_path)
        
        # 7. 绘制双臂 XYZ 轨迹 3D 图（直接读 parquet，不需要 dataset）
        plot_dual_arm_xyz_trajectory(dataset_path)
        
        # 8. 绘制双臂旋转轨迹 3D 图（四元数转欧拉角）
        plot_dual_arm_rotation_trajectory(dataset_path)
        
    except Exception as e:
        print(f"[错误] 加载数据集失败: {e}")
        import traceback
        traceback.print_exc()
    
    print_separator("分析完成", "=", 60)


if __name__ == "__main__":
    main()
