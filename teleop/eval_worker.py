"""
V8/V9 预测评测后台进程（给 Web 控制台控制暂停/停止并开始录制）。

通过 ZMQ 在固定 IPC 上接收控制指令：
  - {"cmd":"pause","paused":true/false}
  - {"cmd":"stop_and_record"}
  - {"cmd":"status"}

Web 控制台也可以通过 SIGTERM 停止进程。
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import zmq

# eval_worker 作为脚本运行时，sys.path[0] 会是 teleop/ 目录本身，
# 这会导致导入 `teleop.*` 时优先匹配到 teleop/teleop.py（把它当成模块而非 package）。
# 因此：强制把仓库根目录插到 sys.path 最前，确保 teleop 被识别为包。
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from teleop.eval_supervisor import register_eval_worker_pid


CTRL_IPC_DEFAULT = "ipc:///tmp/teleop_eval_ctrl"
TEST_REAL_DIR = REPO_ROOT / "test_real"


def _ipc_path_from_addr(addr: str) -> str:
    # "ipc:///tmp/x" -> "/tmp/x"
    if not addr.startswith("ipc://"):
        return addr
    return addr[len("ipc://") :]


def _try_unlink_ipc(addr: str) -> None:
    try:
        p = _ipc_path_from_addr(addr)
        if p and os.path.exists(p):
            os.unlink(p)
    except OSError:
        pass


class _EvalCtrlState:
    """控制状态：布尔标记供查询，Event 供评测循环阻塞/唤醒（暂停/停预测/开录制）"""

    def __init__(self) -> None:
        self.paused = False
        self.stop_prediction = False
        self.start_recording = False
        self.version: str = "unknown"
        self.duration: float | None = None
        self.started_at = time.time()

        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.record_event = threading.Event()


def _jsonify(x: Any) -> Any:
    """尽量把各种 numpy/xrobotoolkit 类型转换为可 JSON 序列化。"""
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if hasattr(x, "item"):
        try:
            return x.item()
        except Exception:
            pass
    if hasattr(x, "tolist"):
        try:
            return x.tolist()
        except Exception:
            pass
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    return str(x)


def _run_tester(
    tester: Any,
    duration: float,
    state: _EvalCtrlState,
) -> None:
    fn = tester.run
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {"duration": duration}
    params = sig.parameters
    # 仅当 RealEnvTester.run 支持这些关键字参数时才传入
    if "pause_requests_event" in params:
        kwargs["pause_requests_event"] = state.pause_event
    if "stop_prediction_event" in params:
        kwargs["stop_prediction_event"] = state.stop_event
    if "start_recording_event" in params:
        kwargs["start_recording_event"] = state.record_event
    fn(**kwargs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v9", help="v8/v9")
    ap.add_argument("--duration", type=float, default=300.0, help="DURATION_TIME（与脚本内部 duration 含义一致）")
    args = ap.parse_args()

    # 固定控制端口：保证 Web 侧不需要知道 job_id
    ctrl_ipc = os.environ.get("EVAL_CTRL_IPC", CTRL_IPC_DEFAULT).strip()
    ctrl_ipc_path = _ipc_path_from_addr(ctrl_ipc)

    _try_unlink_ipc(ctrl_ipc)
    register_eval_worker_pid()

    state = _EvalCtrlState()
    state.version = args.version
    state.duration = args.duration

    # 控制监听线程
    tester_ref: Any | None = None

    def ctrl_loop() -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        try:
            sock.bind(ctrl_ipc)
        except Exception as e:
            # 直接退出，让主线程报错
            # （REP 失败通常是旧 socket 未清理）
            print(f"[eval_worker] bind ctrl ipc failed: {ctrl_ipc} ({e})", flush=True)
            return

        while True:
            try:
                msg = sock.recv_json(flags=0)
            except Exception:
                time.sleep(0.05)
                continue

            try:
                cmd = msg.get("cmd")
                if cmd == "pause":
                    paused = bool(msg.get("paused", True))
                    if not state.stop_event.is_set():
                        state.paused = paused
                        if paused:
                            state.pause_event.set()
                        else:
                            state.pause_event.clear()
                    resp = {"ok": True, "paused": state.paused}
                elif cmd == "stop_and_record":
                    state.stop_prediction = True
                    state.start_recording = True
                    state.stop_event.set()
                    state.record_event.set()
                    state.paused = True
                    state.pause_event.set()
                    resp = {"ok": True, "stop_prediction": True, "start_recording": True}
                elif cmd == "status":
                    t = tester_ref
                    recording_frames = None
                    control_current = None
                    action_seq_shape = None
                    action_last_row = None
                    current_step = None
                    dataset_save_path = None
                    try:
                        if t is not None:
                            current_step = getattr(t, "current_step", None)
                            dataset_save_path = getattr(t, "dataset_save_path", None)
                            recording_frames = len(getattr(t, "frames", [])) if getattr(t, "shared_data", None) else None
                            control_current = getattr(t, "target_control_current", None)
                            action_seq = getattr(t, "target_action_sequence", None)
                            if action_seq is not None and hasattr(action_seq, "shape"):
                                action_seq_shape = tuple(action_seq.shape)  # type: ignore[arg-type]
                            if action_seq is not None:
                                # 尽量取最后一行作为预览
                                try:
                                    action_last_row = action_seq[-1]
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    resp = {
                        "running": True,
                        "version": state.version,
                        "duration": state.duration,
                        "paused": state.pause_event.is_set(),
                        "stop_prediction": state.stop_event.is_set(),
                        "start_recording": state.record_event.is_set(),
                        "started_at": state.started_at,
                        "current_step": _jsonify(current_step),
                        "recording_frames": _jsonify(recording_frames),
                        "dataset_save_path": _jsonify(dataset_save_path),
                        "target_control_current": _jsonify(control_current),
                        "target_action_sequence_shape": _jsonify(action_seq_shape),
                        "target_action_last_row": _jsonify(action_last_row),
                    }
                else:
                    resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
            except Exception as e:
                resp = {"ok": False, "error": str(e)}

            try:
                sock.send_json(resp)
            except Exception:
                pass

    ctrl_thread = threading.Thread(target=ctrl_loop, name="eval-ctrl-loop", daemon=True)
    ctrl_thread.start()

    # 加载对应 vX 脚本（test_real/test_eval_robot_vX.py）
    # 注意：test_real 目录可能没有 __init__.py，故不通过包导入，而是把目录加入 sys.path。
    if str(TEST_REAL_DIR) not in sys.path:
        sys.path.insert(0, str(TEST_REAL_DIR))
    module_name = f"test_eval_robot_{args.version}"
    mod = importlib.import_module(module_name)
    # xrobotoolkit 相关：与 teleop/test_eval_robot demo 保持一致
    try:
        import xrobotoolkit_sdk as xrt  # type: ignore

        xrt.init()
    except Exception as e:
        print(f"[eval_worker] xrt.init() failed: {e}", flush=True)
    tester = mod.RealEnvTester()
    tester_ref = tester

    # 响应 SIGTERM：尽量让 tester.stop() 执行（不会保证所有硬件安全退出）
    terminate = threading.Event()

    def _sigterm(_signum: int, _frame: Any) -> None:
        terminate.set()

    signal.signal(signal.SIGTERM, _sigterm)

    try:
        _run_tester(tester=tester, duration=args.duration, state=state)
    finally:
        try:
            # stop() 内部会处理录制保存
            tester.stop()
        except Exception as e:
            print(f"[eval_worker] tester.stop() failed: {e}", flush=True)

        # 清理 ipc 文件（尽力）
        try:
            if ctrl_ipc_path and os.path.exists(ctrl_ipc_path):
                os.unlink(ctrl_ipc_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()

