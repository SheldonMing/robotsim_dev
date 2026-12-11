"""
遥操作数据发送客户端（全身版）

从 CSV 文件读取数据，按指定频率通过 ZeroMQ DEALER socket 发送给 ROUTER 服务端

CSV 格式：
  base_x, base_y, base_z, base_pitch, waist_height, waist_roll, 
  head_rx, head_rz, 
  r_x, r_y, r_z, r_qw, r_qx, r_qy, r_qz, r_finger,
  l_x, l_y, l_z, l_qw, l_qx, l_qy, l_qz, l_finger

发送的 24 维数组格式：
  control[0:6] = base_x, base_y, base_z, base_pitch, waist_height, waist_roll (保留，但服务器可能不使用)
  control[6] = head_rx
  control[7] = head_rz
  control[8:16] = r_x, r_y, r_z, r_qw, r_qx, r_qy, r_qz, r_finger
  control[16:24] = l_x, l_y, l_z, l_qw, l_qx, l_qy, l_qz, l_finger
"""

import sys
import signal
import time
import argparse
import json
import re
from pathlib import Path
from datetime import datetime
from typing import List, Optional

from loguru import logger
import numpy as np
import zmq

logger.remove()
fmt = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{file.name}:{line}</cyan> - <level>{message}</level>"
logger.add(sys.stderr, format=fmt, level="INFO")

_interrupted = False


def _signal_handler(signum, frame):
    global _interrupted
    _interrupted = True
    logger.info(f"\n收到中断信号 ({signum})，正在停止...")


def _extract_tensor_value(value_str: str) -> float:
    """
    从 tensor(value) 格式中提取数值
    
    Args:
        value_str: 字符串，如 "tensor(0.0681)" 或 "0.0681"
    
    Returns:
        提取的浮点数值
    """
    if not value_str or value_str.strip() == "":
        return 0.0
    
    # 尝试匹配 tensor(value) 格式
    match = re.search(r'tensor\s*\(\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)\s*\)', value_str)
    if match:
        return float(match.group(1))
    
    # 如果不是 tensor 格式，直接尝试转换为 float
    try:
        return float(value_str.strip())
    except ValueError:
        logger.warning(f"无法解析数值: {value_str}，使用 0.0")
        return 0.0


def load_csv_data(csv_file: str) -> List[List[float]]:
    """
    从 CSV 文件加载数据
    
    Args:
        csv_file: CSV 文件路径
    
    Returns:
        数据列表，每个元素是一个 24 维数组
    """
    csv_path = Path(csv_file)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 文件不存在: {csv_file}")
    
    logger.info(f"正在加载 CSV 文件: {csv_file}")
    
    data_list = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        # 读取表头
        header = f.readline().strip()
        if not header:
            raise ValueError("CSV 文件为空或格式错误")
        
        columns = [col.strip() for col in header.split(',')]
        logger.info(f"CSV 列数: {len(columns)}")
        logger.debug(f"CSV 列名: {columns}")
        
        # 读取数据行
        line_num = 1
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            line_num += 1
            values = [v.strip() for v in line.split(',')]
            
            if len(values) != len(columns):
                logger.warning(f"第 {line_num} 行列数不匹配: 期望 {len(columns)}，实际 {len(values)}，跳过")
                continue
            
            try:
                # 提取数值
                float_values = [_extract_tensor_value(v) for v in values]
                
                # 构建 24 维数组
                # 顺序：base_x, base_y, base_z, base_pitch, waist_height, waist_roll,
                #       head_rx, head_rz,
                #       r_x, r_y, r_z, r_qw, r_qx, r_qy, r_qz, r_finger,
                #       l_x, l_y, l_z, l_qw, l_qx, l_qy, l_qz, l_finger
                control_24 = [
                    float_values[0],   # base_x
                    float_values[1],   # base_y
                    float_values[2],   # base_z
                    float_values[3],   # base_pitch
                    float_values[4],   # waist_height
                    float_values[5],   # waist_roll
                    float_values[6],   # head_rx
                    float_values[7],   # head_rz
                    float_values[8],   # r_x
                    float_values[9],   # r_y
                    float_values[10],  # r_z
                    float_values[11],  # r_qw
                    float_values[12],  # r_qx
                    float_values[13],  # r_qy
                    float_values[14],  # r_qz
                    float_values[15],  # r_finger
                    float_values[16],  # l_x
                    float_values[17],  # l_y
                    float_values[18],  # l_z
                    float_values[19],  # l_qw
                    float_values[20],  # l_qx
                    float_values[21],  # l_qy
                    float_values[22],  # l_qz
                    float_values[23],  # l_finger
                ]
                
                if len(control_24) != 24:
                    logger.warning(f"第 {line_num} 行数据维度错误: {len(control_24)}，期望 24，跳过")
                    continue
                
                data_list.append(control_24)
                
            except Exception as e:
                logger.warning(f"第 {line_num} 行解析失败: {e}，跳过")
                continue
    
    logger.info(f"✓ 成功加载 {len(data_list)} 条数据")
    return data_list


def _make_dealer(zmq_context: zmq.Context, host: str, port: int, identity: str) -> zmq.Socket:
    sock = zmq_context.socket(zmq.DEALER)
    sock.setsockopt(zmq.IDENTITY, identity.encode())
    addr = f"tcp://{host}:{port}"
    sock.connect(addr)
    logger.info(f"  DEALER 已连接: {addr}  (identity={identity})")
    return sock


def _broadcast(sockets: List[zmq.Socket], msg: dict) -> None:
    payload = json.dumps(msg).encode("utf-8")
    for s in sockets:
        s.send(payload)


def send_teleop_data(
    csv_file: str,
    right_port: int = 8848,
    left_port: int = 8849,
    host: str = "127.0.0.1",
    client_id: str = "teleop_client",
    frequency: float = 50.0,
    loop: bool = False,
    start_delay: float = 1.0,
):
    global _interrupted
    _interrupted = False
    
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    zmq_context = zmq.Context()
    logger.info("正在连接到左右臂 ROUTER...")
    sock_right = _make_dealer(zmq_context, host, right_port, f"{client_id}_right")
    sock_left = _make_dealer(zmq_context, host, left_port, f"{client_id}_left")
    sockets = [sock_right, sock_left]

    logger.info(f"  发送频率: {frequency} Hz")
    logger.info(f"  循环模式: {'是' if loop else '否'}")

    time.sleep(0.5)
    
    try:
        logger.info("发送开始命令...")
        start_msg = {"command": "start"}
        for _ in range(4):
            _broadcast(sockets, start_msg)
            time.sleep(0.1)

        if start_delay > 0:
            logger.info(f"等待 {start_delay} 秒...")
            time.sleep(start_delay)

        origin_xyz = [0.0003, -0.34, 0.42]
        quat_wxyz = [0.7057, 0.7085, 0.0010, -0.0006]
        control_data = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.4,
            0.1,
            origin_xyz[0], origin_xyz[1], origin_xyz[2],
            quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3],
            0,
            origin_xyz[0], origin_xyz[1], origin_xyz[2],
            quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3],
            0,
        ]
        together_msg = {
            "command": "together",
            "data": control_data,
            "timestamp": time.time(),
        }

        logger.info("=" * 70)
        logger.info("进入循环: back_zero -> sleep 5s -> together -> sleep 5s -> 重复（Ctrl+C 退出）")
        logger.info("=" * 70)

        while not _interrupted:
            back_zero_msg = {"command": "back_zero", "timestamp": time.time()}
            logger.info(f"发送 back_zero: {back_zero_msg}")
            _broadcast(sockets, back_zero_msg)
            time.sleep(0.1)
            time.sleep(2)

            if _interrupted:
                break

            together_msg["timestamp"] = time.time()
            logger.info(f"发送 together: {together_msg}")
            _broadcast(sockets, together_msg)
            time.sleep(0.1)
            time.sleep(3)

        logger.info("=" * 70)
        logger.info("✓ 循环已退出")
        logger.info("=" * 70)
        
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在停止...")
    except Exception as e:
        logger.error(f"发送过程中出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        for s in sockets:
            s.close()
        zmq_context.term()
        logger.info("ZeroMQ 连接已关闭")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="遥操作数据发送客户端（全身版，DEALER 模式）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        示例:
        python teleop_client_back_together.py --host 127.0.0.1
        python teleop_client_back_together.py --right-port 8848 --left-port 8849
        """
    )
    
    parser.add_argument("--csv-file", type=str, default=None, help="CSV 文件路径")
    parser.add_argument("--right-port", type=int, default=8848, help="右臂 ROUTER 端口（默认: 8848）")
    parser.add_argument("--left-port", type=int, default=8849, help="左臂 ROUTER 端口（默认: 8849）")
    parser.add_argument("--host", type=str, default="192.168.2.100", help="ROUTER 服务端地址（默认: 127.0.0.1）")
    parser.add_argument("--client-id", type=str, default="teleop_client", help="DEALER 身份标识前缀（默认: teleop_client）")
    parser.add_argument("--frequency", type=float, default=10.0, help="发送频率 (Hz，默认: 10.0)")
    parser.add_argument("--loop", action="store_true", help="循环发送数据")
    parser.add_argument("--start-delay", type=float, default=1.0, help="开始发送前的延迟（秒，默认: 1.0）")
    
    args = parser.parse_args()
    
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"teleop_client_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logger.add(
        str(log_file),
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {file.name}:{line} - {message}",
        level="DEBUG",
        rotation="50 MB",
        retention="7 days",
        compression="zip",
        encoding="utf-8",
        enqueue=True,
        backtrace=True,
        diagnose=False,
    )
    
    logger.info(f"日志文件: {log_file}")
    logger.info("")
    
    send_teleop_data(
        csv_file=args.csv_file,
        right_port=args.right_port,
        left_port=args.left_port,
        host=args.host,
        client_id=args.client_id,
        frequency=args.frequency,
        loop=args.loop,
        start_delay=args.start_delay,
    )
