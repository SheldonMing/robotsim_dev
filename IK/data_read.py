"""
遥操作轨迹生成模块

包含：
- generate_teleop_trajectory: 生成模拟遥操作笛卡尔轨迹
- load_trajectory_from_csv: 从CSV文件加载轨迹
"""

from typing import Tuple, List, Optional
from loguru import logger
import numpy as np
import csv
import re
from pathlib import Path
from typing import List, Tuple, Union, Sequence
import numpy as np


def parse_tensor_value(value: str) -> float:
    """
    解析可能包含tensor格式的字符串值
    
    Args:
        value: 可能是普通数字字符串或 'tensor(value)' 格式的字符串
        
    Returns:
        float: 解析后的浮点数值
    """
    value = value.strip()
    # 检查是否是 tensor(value) 格式
    match = re.match(r'tensor\(([^)]+)\)', value)
    if match:
        return float(match.group(1))
    # 否则直接转换为float
    return float(value)


def read_hand_tracking_csv(
    filepath: Union[str, Path],
    xyz_cols: Sequence[str],
    quat_wxyz_cols: Sequence[str],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    从CSV文件读取追踪数据（列名可配置）

    Args:
        filepath: CSV文件路径
        xyz_cols: 位置列名，长度=3，顺序为 [px, py, pz]
        quat_wxyz_cols: 四元数列名，长度=4，顺序为 [qw, qx, qy, qz]

    Returns:
        Tuple[List[np.ndarray], List[np.ndarray]]:
            - xyz_list: 位置列表，每个元素为 np.ndarray [px, py, pz]
            - quat_list: 四元数列表，每个元素为 np.ndarray [qw, qx, qy, qz]
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"文件不存在: {filepath}")

    if xyz_cols is None or len(xyz_cols) != 3:
        raise ValueError(f"xyz_cols 必须是长度为3的列名序列，当前: {xyz_cols}")
    if quat_wxyz_cols is None or len(quat_wxyz_cols) != 4:
        raise ValueError(f"quat_wxyz_cols 必须是长度为4的列名序列（wxyz顺序），当前: {quat_wxyz_cols}")

    required_cols = list(xyz_cols) + list(quat_wxyz_cols)

    xyz_list: List[np.ndarray] = []
    quat_list: List[np.ndarray] = []

    with open(filepath, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError("CSV文件为空或格式错误")

        missing_cols = [c for c in required_cols if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"CSV文件缺少必需的列: {missing_cols}")

        for row_idx, row in enumerate(reader):
            try:
                px = parse_tensor_value(row[xyz_cols[0]])
                py = parse_tensor_value(row[xyz_cols[1]])
                pz = parse_tensor_value(row[xyz_cols[2]])
                xyz_list.append(np.array([px, py, pz], dtype=float))

                qw = parse_tensor_value(row[quat_wxyz_cols[0]])
                qx = parse_tensor_value(row[quat_wxyz_cols[1]])
                qy = parse_tensor_value(row[quat_wxyz_cols[2]])
                qz = parse_tensor_value(row[quat_wxyz_cols[3]])
                quat_list.append(np.array([qw, qx, qy, qz], dtype=float))
            except (KeyError, ValueError) as e:
                raise ValueError(f"第 {row_idx+2} 行数据解析失败: {e}") from e  # +2 含表头行

    return xyz_list, quat_list

def check_xyz_distance_alarm(
    pose_xyz_list: List[np.ndarray],
    max_distance: float,
    origin: Optional[np.ndarray] = None,
) -> tuple[bool, List[int], List[float]]:
    """
    检查 pose_xyz_list 中每个点到原点的欧式距离，超过最大值 L 时报警
    
    Args:
        pose_xyz_list: 位置列表，每个元素是 [x, y, z] 的 numpy 数组
        max_distance: 最大允许距离 L (单位: m)
        origin: 原点坐标，默认为 [0, 0, 0]
        
    Returns:
        tuple[bool, List[int], List[float]]: 
            - has_alarm: 是否有超过阈值的点
            - alarm_indices: 超过阈值的点的索引列表
            - alarm_distances: 对应的距离列表
    """
    if origin is None:
        origin = np.array([0.0, 0.0, 0.0])
    else:
        origin = np.asarray(origin, dtype=float)
    
    alarm_indices = []
    alarm_distances = []
    
    for idx, xyz in enumerate(pose_xyz_list):
        xyz_arr = np.asarray(xyz, dtype=float)
        if len(xyz_arr) < 3:
            logger.warning(f"第 {idx} 个点的坐标维度不足3: {xyz_arr}")
            continue
        
        # 计算到原点的欧式距离
        distance = np.linalg.norm(xyz_arr[:3] - origin[:3])
        
        if distance > max_distance:
            alarm_indices.append(idx)
            alarm_distances.append(float(distance))
            logger.warning(
                f"⚠️  距离报警: 第 {idx} 个点距离原点 {distance:.4f}m 超过最大值 {max_distance:.4f}m, "
                f"坐标: [{xyz_arr[0]:.4f}, {xyz_arr[1]:.4f}, {xyz_arr[2]:.4f}]"
            )
    
    has_alarm = len(alarm_indices) > 0
    
    if has_alarm:
        logger.error(
            f"✗ 共发现 {len(alarm_indices)} 个点超过最大距离 {max_distance:.4f}m: "
            f"索引 {alarm_indices[:10]}{'...' if len(alarm_indices) > 10 else ''}, "
            f"最大距离 {max(alarm_distances):.4f}m"
        )
    else:
        max_dist = max([np.linalg.norm(np.asarray(xyz, dtype=float)[:3] - origin[:3]) 
                       for xyz in pose_xyz_list]) if pose_xyz_list else 0.0
        logger.info(f"✓ 所有点距离原点均未超过 {max_distance:.4f}m (最大距离: {max_dist:.4f}m)")
    
    return has_alarm, alarm_indices, alarm_distances



def generate_teleop_trajectory(
    num_points: int = 100,
    amplitude: float = 0.1,
    frequency: float = 0.5,
    trajectory_type: str = "arc",
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """生成遥操作笛卡尔轨迹"""
    start_xyz = np.array([0.38851482, 0.00495638, 0.45399243])
    start_quat = np.array([2.59734347e-06, 7.07105483e-01, -2.59735301e-06, 7.07108080e-01])

    xyz_list, quat_list = [], []

    if trajectory_type == "arc":
        t_values = np.linspace(0, 2 * np.pi * frequency, num_points, endpoint=False)
        for t in t_values:
            xyz = start_xyz.copy()
            xyz[0] += amplitude * np.sin(t)
            xyz[2] += amplitude * (1 - np.cos(t))
            xyz_list.append(xyz)
            quat_list.append(start_quat.copy())
    else:  # spike
        num_spikes = max(1, int(frequency))
        pts_per_spike = num_points // num_spikes or num_points
        for i in range(num_points):
            spike_idx, local_idx = divmod(i, pts_per_spike)
            t_norm = local_idx / max(pts_per_spike - 1, 1)
            spike_val = 2 * min(t_norm, 1 - t_norm)
            angle = spike_idx * np.pi / 2.0
            xyz = start_xyz.copy()
            xyz[0] += amplitude * spike_val * np.sin(angle)
            xyz[2] += amplitude * spike_val * np.cos(angle)
            xyz_list.append(xyz)
            quat_list.append(start_quat.copy())

    return xyz_list, quat_list


def load_trajectory_from_csv(
    csv_path: str,
    xyz_cols = ["r_x", "r_y", "r_z"],
    quat_cols = ["r_qw", "r_qx", "r_qy", "r_qz"],
    sample_interval: int = 1,
    max_points: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    从CSV文件读取手部追踪数据作为笛卡尔轨迹
    
    Args:
        csv_path: CSV文件路径
        sample_interval: 采样间隔，每隔n行抽取一个点 (默认1，即不跳过)
        max_points: 最大点数限制 (None表示不限制)
        
    Returns:
        Tuple[List[np.ndarray], List[np.ndarray]]: 
            - xyz_list: 位置列表
            - quat_list: 四元数列表
    """
    # 读取CSV文件
    xyz_all, quat_all = read_hand_tracking_csv(csv_path, xyz_cols, quat_cols)
    
    logger.info(f"CSV文件共 {len(xyz_all)} 行数据")
    
    # 按间隔采样
    indices = range(0, len(xyz_all), sample_interval)
    original_count = len(list(indices))
    if max_points is not None:
        indices = list(indices)[:max_points]
        if original_count > max_points:
            logger.info(f"采样间隔 {sample_interval} 原本可得到 {original_count} 个点，但受 max_points={max_points} 限制，实际采样 {len(indices)} 个点")
    
    xyz_list = [xyz_all[i] for i in indices]
    quat_list = [quat_all[i] for i in indices]
    
    logger.info(f"采样间隔: {sample_interval}, 采样后点数: {len(xyz_list)}")
    check_xyz_distance_alarm(xyz_list, 0.74)
    return xyz_list, quat_list

if __name__ == "__main__":
    csv_path = r"D:\github\th_github\mink\examples\data.csv"
    xyz_list, quat_list = load_trajectory_from_csv(csv_path)
    print(xyz_list)
    print(quat_list)