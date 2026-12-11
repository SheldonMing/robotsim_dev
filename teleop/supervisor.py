"""
遥操作工作进程与 Web 控制台之间的轻量协调：PID 文件。

Web 服务独立进程，通过本文件路径判断「遥操作是否已启动」。
"""

from __future__ import annotations

import atexit
import os
import signal
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "test_real" / ".runtime"
PID_FILENAME = "teleop_worker.pid"

_registered_pid: int | None = None
_atexit_registered = False

# 通过命令行子串识别 teleop 进程（用于处理 pid 文件残留）
TELEOP_CMD_SUBSTRING = str(REPO_ROOT / "test_real" / "test_teleop_robot.py")


def _find_teleop_pids() -> list[int]:
    """扫描 /proc，找出仍在跑的 teleop 主进程 PID（用于 pid 文件残留时兜底）。"""
    pids: list[int] = []
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            cmdline_path = f"/proc/{pid}/cmdline"
            try:
                raw = open(cmdline_path, "rb").read()
            except OSError:
                continue
            if not raw:
                continue
            # cmdline: \0 分隔
            try:
                cmdline = raw.decode("utf-8", errors="ignore")
            except Exception:
                cmdline = str(raw)
            if TELEOP_CMD_SUBSTRING in cmdline:
                pids.append(pid)
    except Exception:
        return []
    # 去重并排序，稳定选择“最老/最小 PID”
    return sorted(set(pids))


def teleop_pid_path() -> Path:
    return RUNTIME_DIR / PID_FILENAME


def ensure_runtime_dir() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def read_teleop_pid() -> int | None:
    p = teleop_pid_path()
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


def is_teleop_worker_running() -> bool:
    """若 PID 文件存在且进程仍存活，视为遥操作服务已起来。"""
    pid = read_teleop_pid()
    if pid is None:
        # pid 文件不存在：尝试兜底查进程
        found = _find_teleop_pids()
        if found:
            # 同步写回 pid 文件，便于后续 stop 快速定位
            ensure_runtime_dir()
            try:
                teleop_pid_path().write_text(str(found[0]))
            except OSError:
                pass
            return True
        return False
    if not is_process_alive(pid):
        try:
            teleop_pid_path().unlink(missing_ok=True)
        except OSError:
            pass
        # pid 文件残留，但进程可能仍在：继续扫描兜底
        found = _find_teleop_pids()
        if found:
            ensure_runtime_dir()
            try:
                teleop_pid_path().write_text(str(found[0]))
            except OSError:
                pass
            return True
        return False
    return True


def register_teleop_worker_pid() -> None:
    """
    在工作进程进入「等待 XR 按 A」等主循环之前调用，写入当前进程 PID。
    """
    global _registered_pid, _atexit_registered
    ensure_runtime_dir()
    pid = os.getpid()
    teleop_pid_path().write_text(str(pid))
    _registered_pid = pid
    if not _atexit_registered:
        atexit.register(_atexit_clear_pid_if_ours)
        _atexit_registered = True


def _atexit_clear_pid_if_ours() -> None:
    global _registered_pid
    if _registered_pid is None:
        return
    try:
        p = teleop_pid_path()
        if p.exists() and p.read_text().strip() == str(_registered_pid):
            p.unlink()
    except OSError:
        pass


def unregister_teleop_worker_pid() -> None:
    """在 main 的 finally 中显式调用，与 atexit 双保险。"""
    _atexit_clear_pid_if_ours()


def stop_teleop_worker(grace_sec: float = 3.0, force_kill: bool = True) -> tuple[bool, str]:
    """
    向登记 PID 的遥操作进程发送 SIGTERM，促使其走 finally 清理。
    若未登记或进程已不存在，返回 (False, 原因)。
    """
    pid = read_teleop_pid()
    target_pids: list[int] = []
    if pid is not None and is_process_alive(pid):
        target_pids = [pid]
    else:
        # pid 文件为空或残留：兜底扫描真实进程
        try:
            if pid is not None:
                teleop_pid_path().unlink(missing_ok=True)
        except OSError:
            pass
        target_pids = _find_teleop_pids()
        if not target_pids:
            return False, "没有找到仍在运行的遥操作主进程（pid 文件无效/残留已清理）。"

    def _kill_pid_group(p: int, sig: int) -> None:
        """尽量杀掉进程组；失败则退化为仅杀 pid。"""
        try:
            pgid = os.getpgid(p)
            os.killpg(pgid, sig)
        except Exception:
            try:
                os.kill(p, sig)
            except OSError:
                pass
    # 发信号给所有匹配进程
    for p in target_pids:
        _kill_pid_group(p, signal.SIGTERM)

    deadline = time.time() + max(0.0, grace_sec)
    while time.time() < deadline:
        alive = [p for p in target_pids if is_process_alive(p)]
        if not alive:
            return True, "遥操作主进程已停止（SIGTERM）。"
        time.sleep(0.1)

    if not force_kill:
        return False, f"SIGTERM 后 {grace_sec:.1f}s 仍未退出（pids={target_pids}）。"

    for p in target_pids:
        _kill_pid_group(p, signal.SIGKILL)

    time.sleep(0.2)
    alive = [p for p in target_pids if is_process_alive(p)]
    if not alive:
        try:
            teleop_pid_path().unlink(missing_ok=True)
        except OSError:
            pass
        return True, "已强制停止遥操作主进程（SIGKILL）。"

    return False, f"发送 SIGKILL 后仍存活（pids={alive}），请手动排查系统权限/僵尸进程。"
