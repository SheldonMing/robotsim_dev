"""
数据集处理验证脚本
功能：
1. 原始方式处理（逐帧编解码）
2. 快速方式处理（直接复制视频+只处理parquet）
3. 对比两种方式的输出结果，验证一致性

用法：
    python process_dataset3_verify.py <input_dataset_path>
"""
import sys
import shutil
import numpy as np
import time
import json
import glob

import os
from pathlib import Path
from tqdm import tqdm
import pyarrow.parquet as pq
import pyarrow as pa

ROOT_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(ROOT_DIR))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import write_stats
from utils.data_prepare import action_delta
OBS_3D_POINT = "observation.objects_com"

NEXT_LENGTH = 32


def load_episodes_info(meta_path: Path) -> list:
    """
    加载 episode 信息，兼容 LeRobot 2.x 和 3.0 版本
    
    - LeRobot 2.x: meta/episodes.jsonl
    - LeRobot 3.0: meta/episodes/chunk-xxx/file-xxx.parquet
    
    返回: [{"episode_index": int, "dataset_from_index": int, "dataset_to_index": int}, ...]
    """
    # 尝试 LeRobot 2.x 格式 (episodes.jsonl)
    jsonl_path = meta_path / "episodes.jsonl"
    if jsonl_path.exists():
        print("  检测到 LeRobot 2.x 格式 (episodes.jsonl)")
        with open(jsonl_path, 'r') as f:
            return [json.loads(line) for line in f]
    
    # 尝试 LeRobot 3.0 格式 (meta/episodes/chunk-xxx/file-xxx.parquet)
    episodes_dir = meta_path / "episodes"
    if episodes_dir.exists():
        print("  检测到 LeRobot 3.0 格式 (meta/episodes/*.parquet)")
        parquet_files = sorted(glob.glob(str(episodes_dir / "**/*.parquet"), recursive=True))
        
        if parquet_files:
            all_tables = []
            for pq_file in parquet_files:
                table = pq.read_table(pq_file)
                all_tables.append(table)
            
            combined_table = pa.concat_tables(all_tables)
            df = combined_table.to_pandas()
            
            # 转换为统一格式
            episodes = []
            for _, row in df.iterrows():
                episodes.append({
                    "episode_index": int(row["episode_index"]),
                    "dataset_from_index": int(row["dataset_from_index"]),
                    "dataset_to_index": int(row["dataset_to_index"]),
                })
            return episodes
    
    raise FileNotFoundError(f"未找到 episode 信息文件: {meta_path}")


# ===================== 原始方式（逐帧编解码） =====================
def process_original(dataset_path: str, output_path: str) -> float:
    """
    原始处理方式：逐帧读取（含视频解码）+ 逐帧写入（含视频编码）
    返回处理耗时（秒）
    """
    print("\n" + "="*60)
    print("【原始方式】逐帧编解码处理")
    print("="*60)
    
    shutil.rmtree(output_path, ignore_errors=True)
    
    start_time = time.perf_counter()
    
    dataset = LeRobotDataset(repo_id="", root=dataset_path)
    features = dataset.features.copy()
    features["observation.custom_action"] = {
        "dtype": "float64",
        "shape": (NEXT_LENGTH, features["observation.state"]["shape"][-1]),
    }
    if "keypoint" in features:
        features[OBS_3D_POINT] = {
            "dtype": "float64",
            "shape": (10, 5),
        }

    output_dataset = LeRobotDataset.create(
        repo_id="", root=output_path, features=features, fps=dataset.fps)
    
    actions_sum = np.zeros(features["observation.custom_action"]["shape"][-1])
    actions2_sum = np.zeros(features["observation.custom_action"]["shape"][-1])
    actions_count = 0

    for ei, episode in enumerate(tqdm(dataset.meta.episodes, desc="原始方式处理")):
        start_index = episode["dataset_from_index"]
        final_index = episode["dataset_to_index"]

        for i in range(start_index, final_index):
            obs = dataset[i]
            frame_data = dict()
            for key in obs.keys():
                if key.startswith("observation.images"):
                    img = obs[key]
                    img = img.numpy() * 255
                    img = img.astype("uint8").transpose(1, 2, 0)
                    frame_data[key] = img
                elif key == "keypoint":
                    keypoint = obs[key].numpy().astype(np.float64)
                    keypoint_with_cls = np.zeros((10, 5))
                    keypoint_with_cls[:, 0] = -1
                    if keypoint.ndim == 1:
                        keypoint_with_cls[0, 0] = 0
                        keypoint_with_cls[0, 1] = 0
                        keypoint_with_cls[0, 2:5] = keypoint
                    frame_data[OBS_3D_POINT] = keypoint_with_cls
                    frame_data[key] = keypoint
                elif key in ["observation.state", "action", "control", "control_origin"]:
                    frame_data[key] = obs[key].numpy().astype("float64")
                elif key in ["is_teleop", "is_success"]:
                    frame_data[key] = obs[key].numpy().reshape(-1).astype("float64")
                elif key in ['timestamp', 'index', 'task_index', 'episode_index', 'frame_index']:
                    pass
                else:
                    frame_data[key] = obs[key]
            
            next_states = np.zeros((NEXT_LENGTH, frame_data["observation.state"].shape[-1]))
            target_key = "control"
            for j in range(NEXT_LENGTH):
                target_index = i + j
                if target_index < final_index:
                    next_states[j, :] = dataset.hf_dataset[target_index][target_key]
                else:
                    next_states[j, :] = dataset.hf_dataset[final_index - 1][target_key]
            
            current_state = frame_data["observation.state"]
            actions = action_delta.compute_action_6d(
                next_states, np.tile(current_state[None, ...], (NEXT_LENGTH, 1)))
            
            frame_data["observation.custom_action"] = actions
            actions_sum += np.sum(actions, axis=0)
            actions2_sum += np.sum(actions ** 2, axis=0)
            actions_count += actions.shape[0]
            output_dataset.add_frame(frame_data)
        
        output_dataset.save_episode()

    actions_mean = actions_sum / actions_count
    actions_std = actions2_sum / actions_count - actions_mean ** 2
    actions_std[actions_std < 0] += 1e-8
    actions_std = np.sqrt(actions_std)
    output_dataset.meta.stats["custom_action"] = dict()
    output_dataset.meta.stats["custom_action"]["mean"] = actions_mean.tolist()
    output_dataset.meta.stats["custom_action"]["std"] = actions_std.tolist()
    output_dataset.finalize()
    write_stats(output_dataset.meta.stats, output_dataset.root)
    
    elapsed = time.perf_counter() - start_time
    print(f"原始方式耗时: {elapsed:.2f} 秒")
    return elapsed


# ===================== 快速方式（跳过编解码） =====================
# ===================== 快速方式（跳过编解码） =====================
def process_fast(dataset_path: str, output_path: str) -> float:
    """
    快速处理方式：
    1. 直接复制视频文件（跳过编解码）
    2. 只处理 parquet 中的数值特征
    返回处理耗时（秒）
    """
    print("\n" + "="*60)
    print("【快速方式】直接复制视频 + 只处理数值")
    print("="*60)
    
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    
    shutil.rmtree(output_path, ignore_errors=True)
    output_path.mkdir(parents=True, exist_ok=True)
    
    start_time = time.perf_counter()
    
    # 1. 直接复制视频文件
    videos_src = dataset_path / "videos"
    videos_dst = output_path / "videos"
    if videos_src.exists():
        print("复制视频文件...")
        shutil.copytree(videos_src, videos_dst)
    
    # 2. 复制 meta 目录
    meta_src = dataset_path / "meta"
    meta_dst = output_path / "meta"
    shutil.copytree(meta_src, meta_dst)
    
    # 3. 读取原始 parquet 数据
    print("读取 parquet 数据...")
    data_dir = dataset_path / "data"
    parquet_files = sorted(glob.glob(str(data_dir / "**/*.parquet"), recursive=True))
    
    all_tables = []
    for pq_file in parquet_files:
        table = pq.read_table(pq_file)
        all_tables.append(table)
    
    combined_table = pa.concat_tables(all_tables)
    df = combined_table.to_pandas()
    
    # 4. 读取 episode 信息（兼容 LeRobot 2.x 和 3.0）
    print("读取 episode 信息...")
    episodes = load_episodes_info(meta_src)
    
    # 5. 计算 custom_action
    print("计算 observation.custom_action...")
    state_dim = len(df['observation.state'].iloc[0])
    all_custom_actions = []
    
    actions_sum = np.zeros((NEXT_LENGTH, state_dim))
    actions2_sum = np.zeros((NEXT_LENGTH, state_dim))
    actions_count = 0
    
    for ep in tqdm(episodes, desc="快速方式处理"):
        start_idx = ep['dataset_from_index']
        end_idx = ep['dataset_to_index']
        
        for i in range(start_idx, end_idx):
            next_states = np.zeros((NEXT_LENGTH, state_dim))
            for j in range(NEXT_LENGTH):
                target_idx = i + j
                if target_idx < end_idx:
                    next_states[j] = np.array(df['control'].iloc[target_idx])
                else:
                    next_states[j] = np.array(df['control'].iloc[end_idx - 1])
            
            current_state = np.array(df['observation.state'].iloc[i])
            actions = action_delta.compute_action_6d(
                next_states, 
                np.tile(current_state[None, ...], (NEXT_LENGTH, 1))
            )
            
            all_custom_actions.append(actions)
            actions_sum += actions
            actions2_sum += actions ** 2
            actions_count += 1
    
    # 6. 添加新列到 DataFrame
    # 注意：observation.custom_action 是二维数组 (32, state_dim)
    # LeRobot 使用嵌套 list 格式存储，转为 list of list
    df['observation.custom_action'] = [a.tolist() for a in all_custom_actions]
    
    # 7. 写入新的 parquet（使用 LeRobot 兼容的 schema）
    print("写入新的 parquet 文件...")
    
    # 从原始 parquet 获取 schema，然后添加新列
    orig_schema = pq.read_table(parquet_files[0]).schema
    
    # 为 observation.custom_action 构建 LeRobot 兼容的类型：list<list<double>>
    custom_action_shape = (NEXT_LENGTH, state_dim)
    inner_type = pa.list_(pa.float64(), custom_action_shape[1])
    outer_type = pa.list_(inner_type, custom_action_shape[0])
    
    # 合并 schema：原始列 + 新列
    new_fields = list(orig_schema)
    new_fields.append(pa.field('observation.custom_action', outer_type))
    schema = pa.schema(new_fields)
    
    # 检查原始文件结构，保持一致
    if len(parquet_files) == 1:
        # 单文件情况：直接写入同名文件
        rel_path = Path(parquet_files[0]).relative_to(data_dir)
        output_pq_path = output_path / "data" / rel_path
        output_pq_path.parent.mkdir(parents=True, exist_ok=True)
        new_table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
        pq.write_table(new_table, output_pq_path)
    else:
        # 多文件情况：需要按原文件分割写入
        row_offset = 0
        for pq_file in parquet_files:
            orig_table = pq.read_table(pq_file)
            num_rows = orig_table.num_rows
            
            rel_path = Path(pq_file).relative_to(data_dir)
            output_pq_path = output_path / "data" / rel_path
            output_pq_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 切分对应行
            df_slice = df.iloc[row_offset:row_offset + num_rows].copy()
            new_table = pa.Table.from_pandas(df_slice, schema=schema, preserve_index=False)
            pq.write_table(new_table, output_pq_path)
            
            row_offset += num_rows
    
    # 8. 更新 info.json
    with open(meta_dst / "info.json", 'r') as f:
        info = json.load(f)
    
    info['features']['observation.custom_action'] = {
        "dtype": "float64",
        "shape": [NEXT_LENGTH, state_dim]
    }
    
    with open(meta_dst / "info.json", 'w') as f:
        json.dump(info, f, indent=2)
    
    # 9. 更新 stats.json
    actions_mean = actions_sum / actions_count
    actions_std = np.sqrt(actions2_sum / actions_count - actions_mean ** 2 + 1e-8)
    
    with open(meta_dst / "stats.json", 'r') as f:
        stats = json.load(f)
    
    all_custom_actions_stacked = np.stack(all_custom_actions)
    mask_zero = all_custom_actions_stacked == 0
    # compute mean only for nonzero
    
    stats['custom_action'] = {
        "mean": np.stack(all_custom_actions).mean(axis=0).tolist(),
        "std": actions_std.tolist(),
        "min": np.stack(all_custom_actions).min(axis=0).tolist(),
        "max": np.stack(all_custom_actions).max(axis=0).tolist(),
    }
    
    with open(meta_dst / "stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    elapsed = time.perf_counter() - start_time
    print(f"快速方式耗时: {elapsed:.2f} 秒")
    return elapsed



# ===================== 结果验证（Parquet 直接读取） =====================
def verify_results_parquet(output_original: str, output_fast: str) -> bool:
    """
    验证方式1：直接读取 parquet 文件对比
    """
    print("\n" + "="*60)
    print("【验证方式1】直接读取 Parquet 文件对比")
    print("="*60)
    
    # 加载两个数据集的 parquet 数据
    def load_parquet_data(dataset_path: str) -> dict:
        data_dir = Path(dataset_path) / "data"
        parquet_files = sorted(glob.glob(str(data_dir / "**/*.parquet"), recursive=True))
        all_tables = []
        for pq_file in parquet_files:
            table = pq.read_table(pq_file)
            all_tables.append(table)
        combined_table = pa.concat_tables(all_tables)
        return combined_table.to_pandas()
    
    df_original = load_parquet_data(output_original)
    df_fast = load_parquet_data(output_fast)
    
    print(f"\n原始方式数据行数: {len(df_original)}")
    print(f"快速方式数据行数: {len(df_fast)}")
    
    if len(df_original) != len(df_fast):
        print("[FAIL] 数据行数不一致!")
        return False
    
    # 对比数值特征
    all_passed = True
    numeric_keys = ['observation.state', 'control', 'action', 'observation.custom_action']
    
    for key in numeric_keys:
        if key not in df_original.columns or key not in df_fast.columns:
            print(f"[SKIP] {key} 不存在于两个数据集中")
            continue
        
        print(f"\n验证 {key}...")
        
        # 逐行对比
        max_diff = 0.0
        diff_count = 0
        
        for i in range(len(df_original)):
            val_orig = np.array(df_original[key].iloc[i])
            val_fast = np.array(df_fast[key].iloc[i])
            
            # 统一格式：如果是嵌套 list，转为 numpy 数组
            if val_orig.dtype == object:
                val_orig = np.array(val_orig.tolist())
            if val_fast.dtype == object:
                val_fast = np.array(val_fast.tolist())
            
            if val_orig.shape != val_fast.shape:
                # 尝试 reshape 对齐（处理二维数组存储格式差异）
                if val_orig.size == val_fast.size:
                    val_fast = val_fast.reshape(val_orig.shape)
                else:
                    print(f"  [FAIL] 第 {i} 行 shape 不一致: {val_orig.shape} vs {val_fast.shape}")
                    all_passed = False
                    continue
            
            diff = np.abs(val_orig - val_fast).max()
            max_diff = max(max_diff, diff)
            
            if diff > 1e-6:
                diff_count += 1
        
        if diff_count == 0:
            print(f"  [PASS] 所有 {len(df_original)} 行一致 (max_diff={max_diff:.2e})")
        else:
            print(f"  [WARN] {diff_count}/{len(df_original)} 行存在差异 (max_diff={max_diff:.2e})")
            if max_diff > 1e-4:
                all_passed = False
    
    # 对比 stats.json
    print("\n验证 stats.json...")
    with open(Path(output_original) / "meta" / "stats.json", 'r') as f:
        stats_orig = json.load(f)
    with open(Path(output_fast) / "meta" / "stats.json", 'r') as f:
        stats_fast = json.load(f)
    
    if 'observation.custom_action' in stats_orig and 'observation.custom_action' in stats_fast:
        mean_orig = np.array(stats_orig['observation.custom_action']['mean'])
        mean_fast = np.array(stats_fast['observation.custom_action']['mean'])
        std_orig = np.array(stats_orig['observation.custom_action']['std'])
        std_fast = np.array(stats_fast['observation.custom_action']['std'])
        
        mean_diff = np.abs(mean_orig - mean_fast).max()
        std_diff = np.abs(std_orig - std_fast).max()
        
        print(f"  custom_action mean 最大差异: {mean_diff:.2e}")
        print(f"  custom_action std 最大差异: {std_diff:.2e}")
        
        if mean_diff > 1e-4 or std_diff > 1e-4:
            print("  [WARN] stats 存在较大差异")
        else:
            print("  [PASS] stats 一致")
    
    return all_passed


# ===================== 结果验证（LeRobot API 逐帧读取） =====================
def verify_results_lerobot_api(output_original: str, output_fast: str) -> bool:
    """
    验证方式2：通过 LeRobot Dataset API 逐帧读取对比
    这是更严格的验证，确保输出数据集格式完全兼容官方 API
    """
    print("\n" + "="*60)
    print("【验证方式2】通过 LeRobot Dataset API 逐帧读取对比")
    print("="*60)
    
    try:
        print("\n加载原始方式输出的数据集...")
        dataset_orig = LeRobotDataset(repo_id="", root=output_original, video_backend = "pyav")
        print(f"  成功加载，共 {len(dataset_orig)} 帧")
        
        print("加载快速方式输出的数据集...")
        dataset_fast = LeRobotDataset(repo_id="", root=output_fast, video_backend = "pyav")
        print(f"  成功加载，共 {len(dataset_fast)} 帧")
    except Exception as e:
        print(f"[FAIL] 数据集加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    if len(dataset_orig) != len(dataset_fast):
        print(f"[FAIL] 数据集长度不一致: {len(dataset_orig)} vs {len(dataset_fast)}")
        return False
    
    # 要验证的数值特征列表
    numeric_keys = ['observation.state', 'control', 'action', 'observation.custom_action']
    
    all_passed = True
    total_frames = len(dataset_orig)
    
    # 统计每个特征的最大差异
    max_diffs = {key: 0.0 for key in numeric_keys}
    diff_counts = {key: 0 for key in numeric_keys}
    
    print(f"\n逐帧对比 {total_frames} 帧数据...")
    
    for i in tqdm(range(total_frames), desc="LeRobot API 验证"):
        frame_orig = dataset_orig[i]
        frame_fast = dataset_fast[i]
        
        for key in numeric_keys:
            if key not in frame_orig or key not in frame_fast:
                continue
            
            # 转换为 numpy 数组
            val_orig = frame_orig[key]
            val_fast = frame_fast[key]
            
            # 处理 tensor 类型
            if hasattr(val_orig, 'numpy'):
                val_orig = val_orig.numpy()
            if hasattr(val_fast, 'numpy'):
                val_fast = val_fast.numpy()
            
            val_orig = np.array(val_orig)
            val_fast = np.array(val_fast)
            
            # 统一格式：如果是嵌套 list，转为 numpy 数组
            if val_orig.dtype == object:
                val_orig = np.array(val_orig.tolist())
            if val_fast.dtype == object:
                val_fast = np.array(val_fast.tolist())
            
            # 检查 shape
            if val_orig.shape != val_fast.shape:
                # 尝试 reshape 对齐（处理二维数组存储格式差异）
                if val_orig.size == val_fast.size:
                    val_fast = val_fast.reshape(val_orig.shape)
                else:
                    print(f"\n  [FAIL] 帧 {i} 的 {key} shape 不一致: {val_orig.shape} vs {val_fast.shape}")
                    all_passed = False
                    continue
            
            # 计算差异
            diff = np.abs(val_orig - val_fast).max()
            max_diffs[key] = max(max_diffs[key], diff)
            
            if diff > 1e-6:
                diff_counts[key] += 1
    
    # 打印每个特征的验证结果
    print("\n【逐帧对比结果】")
    for key in numeric_keys:
        if key not in frame_orig:
            print(f"  {key}: [SKIP] 特征不存在")
            continue
        
        if diff_counts[key] == 0:
            print(f"  {key}: [PASS] 所有 {total_frames} 帧一致 (max_diff={max_diffs[key]:.2e})")
        else:
            status = "WARN" if max_diffs[key] <= 1e-4 else "FAIL"
            print(f"  {key}: [{status}] {diff_counts[key]}/{total_frames} 帧存在差异 (max_diff={max_diffs[key]:.2e})")
            if max_diffs[key] > 1e-4:
                all_passed = False
    
    # 额外验证：检查 episode 信息
    print("\n验证 episode 信息...")
    if len(dataset_orig.meta.episodes) == len(dataset_fast.meta.episodes):
        print(f"  [PASS] episode 数量一致: {len(dataset_orig.meta.episodes)}")
    else:
        print(f"  [FAIL] episode 数量不一致: {len(dataset_orig.meta.episodes)} vs {len(dataset_fast.meta.episodes)}")
        all_passed = False
    
    # 验证 features 定义
    print("\n验证 features 定义...")
    orig_features = set(dataset_orig.features.keys())
    fast_features = set(dataset_fast.features.keys())
    
    if orig_features == fast_features:
        print(f"  [PASS] features 一致: {len(orig_features)} 个特征")
    else:
        missing_in_fast = orig_features - fast_features
        extra_in_fast = fast_features - orig_features
        if missing_in_fast:
            print(f"  [WARN] 快速方式缺少特征: {missing_in_fast}")
        if extra_in_fast:
            print(f"  [WARN] 快速方式多出特征: {extra_in_fast}")
    
    return all_passed


# ===================== 主程序 =====================
def verify_fast():
    if len(sys.argv) < 2:
        print("用法: python process_dataset3_verify.py <input_dataset_path>")
        print("示例: python process_dataset3_verify.py /path/to/dataset")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_original = "/tmp/verify_original_0322"
    output_fast = "/tmp/verify_fast_0322"
    
    print("="*60)
    print("数据集处理验证")
    print("="*60)
    print(f"输入数据集: {input_path}")
    print(f"原始方式输出: {output_original}")
    print(f"快速方式输出: {output_fast}")
    
    # 1. 原始方式处理
    time_original = process_original(input_path, output_original)
    
    # 2. 快速方式处理
    time_fast = process_fast(input_path, output_fast)
    
    # 3. 验证方式1：直接读取 Parquet 文件对比
    passed_parquet = verify_results_parquet(output_original, output_fast)
    
    # 4. 验证方式2：通过 LeRobot Dataset API 逐帧读取对比
    passed_api = verify_results_lerobot_api(output_original, output_fast)
    
    # 5. 打印汇总
    print("\n" + "="*60)
    print("【汇总】")
    print("="*60)
    print(f"原始方式耗时: {time_original:.2f} 秒")
    print(f"快速方式耗时: {time_fast:.2f} 秒")
    print(f"加速比: {time_original / time_fast:.1f}x")
    print(f"")
    print(f"验证方式1 (Parquet 直接读取): {'PASS' if passed_parquet else 'FAIL'}")
    print(f"验证方式2 (LeRobot API 逐帧):  {'PASS' if passed_api else 'FAIL'}")
    print(f"")
    
    overall_passed = passed_parquet and passed_api
    print(f"综合结果: {'PASS - 快速方式可以放心使用' if overall_passed else 'FAIL - 存在差异，需要检查'}")
    
    # 清理临时文件（可选）
    # shutil.rmtree(output_original, ignore_errors=True)
    # shutil.rmtree(output_fast, ignore_errors=True)
    
    return 0 if overall_passed else 1

def main():
    # if len(sys.argv) < 3:
    #     print("用法: python process_dataset3.py <input_dataset_path> <output dataset path>")
    #     print("示例: python process_dataset3.py /path/to/dataset /path/to/output")
    #     sys.exit(1)
    
    input_path = "/opt/project/robosim/real_robot_data/data_20260402_225933_33"
    output_fast = "/opt/project/robosim/real_robot_data/whole_body_pick_33_delta_action"
    
    print("="*60)
    print("数据集处理验证")
    print("="*60)
    print(f"输入数据集: {input_path}")
    print(f"快速方式输出: {output_fast}")
  
    # 2. 快速方式处理
    time_fast = process_fast(input_path, output_fast)
     
    # 5. 打印汇总
    print("\n" + "="*60)
    print("【汇总】")
    print("="*60)
    print(f"快速方式耗时: {time_fast:.2f} 秒")
    
  
if __name__ == "__main__":
    main()
