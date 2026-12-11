"""
评测（V8/V9 预测）工作进程与 Web 控制台之间的 PID 协作。

与 `teleop/supervisor.py` 类似：仅做轻量 PID 记录与停止。
"""

from __future__ import annotations

import atexit
import os
import signal
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "test_real" / ".runtime"
PID_FILENAME = "eval_worker.pid"

_registered_pid: int | None = None
_atexit_registered = False


def eval_pid_path() -> Path:
    return RUNTIME_DIR / PID_FILENAME


def ensure_runtime_dir() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def read_eval_pid() -> int | None:
    p = eval_pid_path()
    if not p.exists():
        return None
    try:
        return int(p.read_text().strip())
    except (ValueError, OSError):
        return None


def is_process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_eval_worker_running() -> bool:
    """PID 文件存在且进程仍存活。"""
    pid = read_eval_pid()
    if pid is None:
        return False
    if not is_process_alive(pid):
        try:
            eval_pid_path().unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True


def register_eval_worker_pid() -> None:
    """在子进程进入主循环之前调用，写入当前进程 PID。"""
    global _registered_pid, _atexit_registered
    ensure_runtime_dir()
    pid = os.getpid()
    eval_pid_path().write_text(str(pid))
    _registered_pid = pid
    if not _atexit_registered:
        atexit.register(_atexit_clear_pid_if_ours)
        _atexit_registered = True


def _atexit_clear_pid_if_ours() -> None:
    global _registered_pid
    if _registered_pid is None:
        return
    try:
        p = eval_pid_path()
        if p.exists() and p.read_text().strip() == str(_registered_pid):
            p.unlink()
    except OSError:
        pass


def stop_eval_worker(grace_sec: float = 3.0, force_kill: bool = True) -> tuple[bool, str]:
    """向登记 PID 的进程发送 SIGTERM；超时后可选 SIGKILL。"""
    pid = read_eval_pid()
    if pid is None:
        return False, "没有登记的 eval worker PID（服务未在运行）。"
    if not is_process_alive(pid):
        try:
            eval_pid_path().unlink(missing_ok=True)
        except OSError:
            pass
        return False, "PID 文件存在但进程已退出，已清理登记。"

    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as e:
            return False, str(e)

    deadline = time.time() + max(0.0, grace_sec)
    while time.time() < deadline:
        if not is_process_alive(pid):
            return True, f"eval worker PID {pid} 已停止（SIGTERM）。"
        time.sleep(0.1)

    if not force_kill:
        return False, f"SIGTERM 后 {grace_sec:.1f}s 仍未退出（PID {pid}）。"

    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    time.sleep(0.2)
    if not is_process_alive(pid):
        try:
            eval_pid_path().unlink(missing_ok=True)
        except OSError:
            pass
        return True, f"eval worker PID {pid} 已强制停止（SIGKILL）。"

    return False, f"发送 SIGKILL 后进程仍存活（PID {pid}），请手动排查。"

