"""线程安全的遥操作仪表盘状态，供 Web 服务与控制循环共享。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TeleopDashboardState:
    """控制循环写入、HTTP 层只读快照。"""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    running: bool = True
    recording: bool = False
    start_flag: bool = False
    task_id: int = 0
    frames_buffered: int = 0
    last_loop_dt_s: float = 0.0
    loop_hz: float = 0.0
    robot_addr: str = ""
    control_freq_target_hz: float = 10.0
    messages: list[str] = field(default_factory=list)
    _max_messages: int = 50

    def log(self, text: str) -> None:
        with self._lock:
            self.messages.append(f"{time.strftime('%H:%M:%S')} {text}")
            if len(self.messages) > self._max_messages:
                self.messages = self.messages[-self._max_messages :]

    def apply_tick(
        self,
        *,
        recording: bool,
        start_flag: bool,
        task_id: int,
        frames_buffered: int,
        loop_dt_s: float,
    ) -> None:
        with self._lock:
            self.recording = recording
            self.start_flag = start_flag
            self.task_id = task_id
            self.frames_buffered = frames_buffered
            self.last_loop_dt_s = loop_dt_s
            if loop_dt_s > 1e-6:
                self.loop_hz = 1.0 / loop_dt_s

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "recording": self.recording,
                "start_flag": self.start_flag,
                "task_id": self.task_id,
                "frames_buffered": self.frames_buffered,
                "last_loop_dt_ms": round(self.last_loop_dt_s * 1000, 2),
                "loop_hz": round(self.loop_hz, 2),
                "control_freq_target_hz": self.control_freq_target_hz,
                "robot_addr": self.robot_addr,
                "messages": list(self.messages),
            }

    def set_running(self, value: bool) -> None:
        with self._lock:
            self.running = value
