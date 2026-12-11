"""
统计 body_ctl 日志中相邻两帧的时间间隔（基于 JSON 内的 timestamp 字段）。
输出：最大、最小、平均延迟，以及延迟分布直方图。
"""

import re
import json
import sys
import numpy as np

LOG_PATH = "/tmp/ctl2.log"


def parse_body_ctl_entries(log_path: str):
    """从日志文件中提取所有 body_ctl 消息的 timestamp 和行号。"""
    entries = []  # list of (line_no, timestamp, log_time_str)
    pattern = re.compile(r"Sent control message: b'(.+)'$")
    log_time_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+)")

    with open(log_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if "body_ctl" not in line:
                continue
            m = pattern.search(line.strip())
            if not m:
                continue
            try:
                msg = json.loads(m.group(1))
                if msg.get("command") == "body_ctl" and "timestamp" in msg:
                    log_time = ""
                    tm = log_time_pattern.match(line)
                    if tm:
                        log_time = tm.group(1)
                    entries.append((line_no, msg["timestamp"], log_time))
            except (json.JSONDecodeError, KeyError):
                continue

    return entries


def analyze(entries, threshold_ms: float = 150.0):
    """计算相邻帧时间间隔统计，并打印超过阈值的大间隔帧。"""
    timestamps = [e[1] for e in entries]
    ts = np.array(timestamps)
    intervals = np.diff(ts) * 1000  # 转为毫秒

    print(f"总 body_ctl 帧数: {len(ts)}")
    print(f"有效间隔数:       {len(intervals)}")
    print(f"时间跨度:         {ts[-1] - ts[0]:.3f} s")
    print()
    print(f"最小间隔: {intervals.min():.3f} ms")
    print(f"最大间隔: {intervals.max():.3f} ms")
    print(f"平均间隔: {intervals.mean():.3f} ms")
    print(f"中位数:   {np.median(intervals):.3f} ms")
    print(f"标准差:   {intervals.std():.3f} ms")
    print()

    # 分位数
    for p in [1, 5, 25, 50, 75, 95, 99]:
        print(f"  P{p:2d}: {np.percentile(intervals, p):.3f} ms")

    print()
    # 简单直方图
    bins = [0, 50, 80, 100, 120, 150, 200, 300, 500, 1000, float("inf")]
    labels = [
        "  0- 50ms",
        " 50- 80ms",
        " 80-100ms",
        "100-120ms",
        "120-150ms",
        "150-200ms",
        "200-300ms",
        "300-500ms",
        "500ms-1s ",
        "   >1s   ",
    ]
    counts, _ = np.histogram(intervals, bins=bins)
    print("间隔分布:")
    for label, cnt in zip(labels, counts):
        pct = cnt / len(intervals) * 100
        bar = "#" * int(pct / 2)
        print(f"  {label}: {cnt:5d} ({pct:5.1f}%) {bar}")

    # ===== 打印大间隔帧明细 =====
    large_mask = intervals >= threshold_ms
    large_count = int(large_mask.sum())
    print()
    print(f"========== 大间隔帧 (>= {threshold_ms:.0f}ms): 共 {large_count} 帧 ==========")
    if large_count == 0:
        print("  无")
        return

    # 按间隔从大到小排序输出
    large_indices = np.where(large_mask)[0]
    sorted_idx = large_indices[np.argsort(-intervals[large_indices])]

    print(f"{'排名':>4}  {'帧序号':>6}  {'间隔(ms)':>10}  {'日志行号':>8}  {'日志时间'}")
    print("-" * 72)
    for rank, i in enumerate(sorted_idx, 1):
        frame_no = i + 1  # 第 i 个间隔 = 帧 i+1 与帧 i 之间
        line_no_prev = entries[i][0]
        line_no_curr = entries[i + 1][0]
        log_time = entries[i + 1][2]
        print(
            f"{rank:>4}  {frame_no:>6}  {intervals[i]:>10.3f}  "
            f"L{line_no_prev}-L{line_no_curr}  {log_time}"
        )


def main():
    log_path = sys.argv[1] if len(sys.argv) > 1 else LOG_PATH
    # 可选第二个参数：大间隔阈值(ms)，默认 150
    threshold_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0

    entries = parse_body_ctl_entries(log_path)

    if len(entries) < 2:
        print(f"body_ctl 帧数不足（仅 {len(entries)} 帧），无法计算间隔。")
        return

    analyze(entries, threshold_ms=threshold_ms)


if __name__ == "__main__":
    main()
