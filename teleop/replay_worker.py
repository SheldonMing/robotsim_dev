"""
Web 控制台用的数据集 replay：加载 LeRobot 数据集 control 列，经 rot6d2origin 后按周期 ZMQ 下发。

与 test_real/replay.py 逻辑对齐，但不依赖 Robot 类。
在本机 **bind** PUB（与 test_teleop_robot.init_control_pub 一致），默认同时：
  - tcp://0.0.0.0:8848（远端 SUB 可 connect 本机 IP:8848）
  - ipc:///tmp/teleop_8848

注意：若遥操作进程已占用 8848 或该 IPC，replay 启动会 bind 失败，需先停遥操作或改环境变量。
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import zmq

def _default_bind_endpoints() -> list[str]:
    """与遥操作 publisher 一致：TCP 8848 + IPC，均可被 SUB connect。"""
    tcp = os.environ.get("TELEOP_REPLAY_BIND_TCP", "tcp://0.0.0.0:8848").strip()
    ipc = os.environ.get("TELEOP_REPLAY_BIND_IPC", "ipc:///tmp/teleop_8848").strip()
    out: list[str] = []
    if tcp:
        out.append(tcp)
    if ipc:
        out.append(ipc)
    return out or ["tcp://0.0.0.0:8848"]


CONTROL_HZ = float(os.environ.get("TELEOP_REPLAY_HZ", "10"))
CONTROL_INTERVAL = 1.0 / max(1.0, CONTROL_HZ)


class DatasetReplayWorker:
    """单例式后台 replay；同一时间只允许一路 replay。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._status: dict[str, Any] = {
            "phase": "idle",  # idle | loading | running
            "running": False,
            "loading": False,
            "dataset": None,
            "episodes": None,
            "index": 0,
            "total": 0,
            "load_current": 0,
            "load_total": 0,
            "load_pct": 0.0,
            "run_pct": 0.0,
            "error": None,
            "zmq_endpoints": _default_bind_endpoints(),
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._reset_idle_status(clear_error=False)
                return False, "当前没有在进行的 replay（未加载或未运行）。"
            self._stop.set()
        self._thread.join(timeout=8.0)
        with self._lock:
            self._reset_idle_status(clear_error=False)
            self._thread = None
        return True, "已请求停止 replay。"

    def _reset_idle_status(self, clear_error: bool = True) -> None:
        self._status["phase"] = "idle"
        self._status["running"] = False
        self._status["loading"] = False
        self._status["index"] = 0
        self._status["total"] = 0
        self._status["load_current"] = 0
        self._status["load_total"] = 0
        self._status["load_pct"] = 0.0
        self._status["run_pct"] = 0.0
        if clear_error:
            self._status["error"] = None

    def start(self, dataset_root: Path, episodes: list[int]) -> tuple[bool, str]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False, "已有 replay 任务在进行（加载或运行中），请先停止。"
            self._stop.clear()
            self._status["error"] = None
            self._status["dataset"] = dataset_root.name
            self._status["episodes"] = list(episodes)
            self._reset_idle_status(clear_error=False)
            self._status["phase"] = "loading"
            self._status["loading"] = True
            self._status["zmq_endpoints"] = list(_default_bind_endpoints())

            self._thread = threading.Thread(
                target=self._load_and_run,
                args=(dataset_root, list(episodes)),
                name="dataset-replay",
                daemon=True,
            )
            self._thread.start()
        return True, "已开始后台加载，请查看加载进度条；完成后自动开始下发。"

    def _set_load_progress(self, current: int, total: int) -> None:
        with self._lock:
            self._status["load_total"] = total
            self._status["load_current"] = current
            self._status["load_pct"] = round(100.0 * current / total, 2) if total > 0 else 0.0

    def _load_and_run(self, dataset_root: Path, episodes: list[int]) -> None:
        endpoints = list(_default_bind_endpoints())
        try:
            controls = _load_controls(
                dataset_root,
                episodes,
                progress_cb=self._set_load_progress,
                stop_event=self._stop,
            )
        except InterruptedError:
            with self._lock:
                self._reset_idle_status(clear_error=False)
                self._status["error"] = "加载已取消"
                self._status["load_current"] = 0
                self._status["load_total"] = 0
                self._status["load_pct"] = 0.0
                self._thread = None
            return
        except Exception as e:
            with self._lock:
                self._status["loading"] = False
                self._status["phase"] = "idle"
                self._status["error"] = str(e)
                self._status["load_pct"] = 0.0
                self._status["load_current"] = 0
                self._status["load_total"] = 0
                self._thread = None
            return

        if self._stop.is_set():
            with self._lock:
                self._reset_idle_status(clear_error=False)
                self._status["error"] = "已取消"
                self._thread = None
            return

        if not controls:
            with self._lock:
                self._status["loading"] = False
                self._status["phase"] = "idle"
                self._status["error"] = "未加载到任何控制帧"
                self._thread = None
            return

        with self._lock:
            self._status["loading"] = False
            self._status["total"] = len(controls)
            self._status["index"] = 0
            self._status["run_pct"] = 0.0
            self._status["phase"] = "running"
            self._status["running"] = True

        self._run_loop(controls, endpoints)

    def _run_loop(self, controls: list[np.ndarray], bind_endpoints: list[str]) -> None:
        ctx = zmq.Context()
        pub = ctx.socket(zmq.PUB)
        try:
            for ep in bind_endpoints:
                pub.bind(ep)
        except zmq.ZMQError as e:
            with self._lock:
                self._status["running"] = False
                self._status["phase"] = "idle"
                self._status["error"] = (
                    f"ZMQ bind 失败: {e}（若遥操作已在跑，8848/IP C 可能被占用；先停遥操作或设置 "
                    "TELEOP_REPLAY_BIND_TCP / TELEOP_REPLAY_BIND_IPC）"
                )
            pub.close()
            ctx.term()
            with self._lock:
                self._thread = None
            return

        # PUB 慢加入：与遥操作端一致稍作等待
        time.sleep(0.3)
        try:
            pub.send_multipart([b"control", json.dumps({"command": "start"}).encode("utf-8")])
        except zmq.ZMQError:
            pass

        idx = 0
        try:
            while not self._stop.is_set():
                start = time.perf_counter()
                control = controls[idx]
                msg = {
                    "command": "body_ctl",
                    "data": np.asarray(control, dtype=np.float64).tolist(),
                    "timestamp": time.time(),
                }
                try:
                    pub.send_multipart([b"control", json.dumps(msg).encode("utf-8")])
                except zmq.ZMQError as e:
                    with self._lock:
                        self._status["error"] = str(e)
                    break

                n = len(controls)
                with self._lock:
                    self._status["index"] = idx
                    self._status["run_pct"] = round(100.0 * (idx + 1) / n, 2) if n else 0.0
                idx = (idx + 1) % n  # 播完自动循环

                elapsed = time.perf_counter() - start
                wait = CONTROL_INTERVAL - elapsed
                if wait > 0:
                    time.sleep(wait)
        finally:
            pub.close()
            ctx.term()
            with self._lock:
                self._status["running"] = False
                self._status["phase"] = "idle"
                self._status["run_pct"] = 0.0
                self._thread = None


def _decode_control_vector(raw: np.ndarray, frame_index: int) -> np.ndarray:
    """control 列统一成 24 维：24 维直通，28 维 rot6d 转回四元数表示"""
    raw = np.asarray(raw, dtype=np.float64).ravel()
    if raw.size == 24:
        return raw
    if raw.size == 28:
        try:
            from utils.action_delta import rot6d2origin
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "数据为 28 维 rot6d，需要 `utils.action_delta`（依赖 torch）。"
                "请安装 torch，或改用 24 维 control 数据集。"
            ) from e
        return np.asarray(rot6d2origin(raw), dtype=np.float64)
    raise ValueError(f"帧 {frame_index} control 维度异常: {raw.size}，期望 24 或 28")


def _load_controls(
    dataset_root: Path,
    episodes: list[int],
    progress_cb: Callable[[int, int], None] | None = None,
    stop_event: threading.Event | None = None,
) -> list[np.ndarray]:
    """预加载指定 episodes 的全部 control 帧到内存（支持进度回调与中途取消）"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id="replay",
        root=str(dataset_root),
        video_backend="pyav",
        episodes=list(episodes),
    )
    n = len(dataset)
    if progress_cb is not None:
        progress_cb(0, n)
    controls: list[np.ndarray] = []
    for i in range(n):
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("replay stop during load")
        raw = np.array(dataset[i]["control"], dtype=np.float64)
        controls.append(_decode_control_vector(raw, i))
        if progress_cb is not None:
            progress_cb(i + 1, n)
    return controls


_replay_singleton: DatasetReplayWorker | None = None


def get_replay_worker() -> DatasetReplayWorker:
    global _replay_singleton
    if _replay_singleton is None:
        _replay_singleton = DatasetReplayWorker()
    return _replay_singleton
