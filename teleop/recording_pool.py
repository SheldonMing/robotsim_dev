"""
后台录制落盘队列：把「按 Y 后确认保存」的重活挂到独立线程，支持多任务排队。

状态写入 test_real/.runtime/recording_tasks.json，供独立 Web 控制台轮询展示进度。
"""

from __future__ import annotations

import json
import queue
import pickle
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from teleop.supervisor import RUNTIME_DIR

RECORDING_TASKS_JSON = RUNTIME_DIR / "recording_tasks.json"
RECORDING_FRAMES_DIR = RUNTIME_DIR / "recording_frames"
MAX_TASKS_IN_FILE = 48
PROGRESS_ADD_FRAME_WEIGHT = 95.0  # 剩余留给 save_episode


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 临时文件必须唯一，避免并发写时同名 tmp 被覆盖/删除导致 os.replace 源不存在
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def read_recording_tasks() -> dict[str, Any]:
    """供 Web 进程只读；与 worker 通过原子替换文件协作。"""
    if not RECORDING_TASKS_JSON.exists():
        return {"tasks": []}
    try:
        return json.loads(RECORDING_TASKS_JSON.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"tasks": []}


def _read_tasks_obj() -> dict[str, Any]:
    return read_recording_tasks()


def _update_task(job_id: str, patch: dict[str, Any]) -> None:
    obj = _read_tasks_obj()
    tasks = list(obj.get("tasks", []))
    for t in tasks:
        if t.get("job_id") == job_id:
            t.update(patch)
            t["updated_at"] = _now_iso()
            break
    _atomic_write_json(RECORDING_TASKS_JSON, {"tasks": tasks})


def submit_save_process(
    frames: list[dict],
    task_id: int,
    *,
    root_data_dir: str,
    dataset_prefix: str,
    mark_last_success: bool,
) -> str:
    """
    方案 B：用独立进程保存 episode（主进程可继续预测/不必等待）。

    做法：将 frames pickle 到 runtime 目录，然后 Popen 启动本模块的 worker 子进程。
    """
    RECORDING_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    frames_path = RECORDING_FRAMES_DIR / f"{job_id}.pkl"
    with open(frames_path, "wb") as f:
        pickle.dump(list(frames), f, protocol=pickle.HIGHEST_PROTOCOL)

    tasks_obj = _read_tasks_obj()
    tasks = list(tasks_obj.get("tasks", []))
    tasks.insert(
        0,
        {
            "job_id": job_id,
            "task_label": f"task_{task_id}",
            "status": "queued",
            "progress_pct": 0.0,
            "frames_total": len(frames),
            "frames_written": 0,
            "error": None,
            "updated_at": _now_iso(),
            "frames_path": str(frames_path),
        },
    )
    _atomic_write_json(RECORDING_TASKS_JSON, {"tasks": tasks[:MAX_TASKS_IN_FILE]})

    cmd = [
        "python3",
        "-m",
        "teleop.recording_pool",
        "--process-worker",
        "--job-id",
        job_id,
        "--task-id",
        str(task_id),
        "--frames-path",
        str(frames_path),
        "--root-data-dir",
        root_data_dir,
        "--dataset-prefix",
        dataset_prefix,
    ]
    if mark_last_success:
        cmd.append("--mark-last-success")
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return job_id


@dataclass
class _TaskRecord:
    job_id: str
    task_label: str
    status: str  # queued | running | done | failed
    progress_pct: float
    frames_total: int
    frames_written: int
    error: str | None
    updated_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "task_label": self.task_label,
            "status": self.status,
            "progress_pct": round(self.progress_pct, 1),
            "frames_total": self.frames_total,
            "frames_written": self.frames_written,
            "error": self.error,
            "updated_at": self.updated_at,
        }


class BackgroundRecordingSaver:
    """
    单 worker 线程顺序执行 save，避免多线程同时操作 DataSaver。
    submit_save 会做浅拷贝列表并将 frames 交给后台线程，主循环可立即清空 buffers。

    :param daemon: False（默认）时 interpreter 退出会等待本线程结束，适合 teleop 里 finally shutdown。
        True 时主进程可不等待直接退出；未完成的落盘可能被中断，需配合调用方不显式 join。
    """

    def __init__(self, data_saver, *, daemon: bool = False) -> None:
        self._data_saver = data_saver
        # (job_id, task_id, frames, mark_last_success)
        self._q: queue.Queue[tuple[str, int, list, bool] | None] = queue.Queue()
        self._tasks: list[_TaskRecord] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="recording-saver", daemon=daemon)
        self._thread.start()
        _atomic_write_json(RECORDING_TASKS_JSON, {"tasks": []})

    def _persist(self) -> None:
        with self._lock:
            snap = [t.to_dict() for t in self._tasks[-MAX_TASKS_IN_FILE:]]
        _atomic_write_json(RECORDING_TASKS_JSON, {"tasks": list(reversed(snap))})

    def _upsert(self, rec: _TaskRecord) -> None:
        with self._lock:
            for i, t in enumerate(self._tasks):
                if t.job_id == rec.job_id:
                    self._tasks[i] = rec
                    break
            else:
                self._tasks.append(rec)
            if len(self._tasks) > MAX_TASKS_IN_FILE:
                self._tasks = self._tasks[-MAX_TASKS_IN_FILE:]
        self._persist()

    def submit_save(self, frames: list, task_id: int, *, mark_last_success: bool = True) -> str:
        job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        n = len(frames)
        rec = _TaskRecord(
            job_id=job_id,
            task_label=f"task_{task_id}",
            status="queued",
            progress_pct=0.0,
            frames_total=n,
            frames_written=0,
            error=None,
        )
        self._upsert(rec)
        # 只做浅拷贝，避免深拷贝大图造成主线程卡顿
        frames_copy = list(frames)
        self._q.put((job_id, task_id, frames_copy, mark_last_success))
        return job_id

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            job_id, task_id, frames, mark_last_success = item
            label = f"task_{task_id}"
            total = len(frames)
            progress_pct = 0.0
            frames_written = 0
            try:
                rec = _TaskRecord(
                    job_id=job_id,
                    task_label=label,
                    status="running",
                    progress_pct=0.0,
                    frames_total=total,
                    frames_written=0,
                    error=None,
                )
                self._upsert(rec)
                for i, frame in enumerate(frames):
                    if mark_last_success and i == total - 1:
                        frame["is_success"] = np.array([1], dtype=np.float64)
                    self._data_saver.add_frame(frame)
                    frames_written = i + 1
                    progress_pct = (i + 1) / max(total, 1) * PROGRESS_ADD_FRAME_WEIGHT
                    self._upsert(
                        _TaskRecord(
                            job_id=job_id,
                            task_label=label,
                            status="running",
                            progress_pct=progress_pct,
                            frames_total=total,
                            frames_written=frames_written,
                            error=None,
                        )
                    )
                self._data_saver.save_episode(parallel_encoding=False)
                self._upsert(
                    _TaskRecord(
                        job_id=job_id,
                        task_label=label,
                        status="done",
                        progress_pct=100.0,
                        frames_total=total,
                        frames_written=total,
                        error=None,
                    )
                )
            except Exception as e:
                self._upsert(
                    _TaskRecord(
                        job_id=job_id,
                        task_label=label,
                        status="failed",
                        progress_pct=progress_pct,
                        frames_total=total,
                        frames_written=frames_written,
                        error=str(e),
                    )
                )
            finally:
                self._q.task_done()

    def shutdown(self, timeout: float | None = 600.0) -> None:
        """等待队列中任务全部完成，再结束线程。"""
        self._q.join()
        self._q.put(None)
        self._thread.join(timeout=timeout)


def _process_worker_main(argv: list[str] | None = None) -> int:
    """独立进程版落盘 worker：读 pickle 帧文件 → 逐帧写入 → save_episode → 更新进度 JSON。
    与线程版 BackgroundRecordingSaver 二选一，进程版彻底不占主进程 GIL。"""
    import argparse
    from utils.recording_utils import init_data_saver as init_common_data_saver

    p = argparse.ArgumentParser()
    p.add_argument("--process-worker", action="store_true")
    p.add_argument("--job-id", required=True)
    p.add_argument("--task-id", required=True)
    p.add_argument("--frames-path", required=True)
    p.add_argument("--root-data-dir", required=True)
    p.add_argument("--dataset-prefix", required=True)
    p.add_argument("--mark-last-success", action="store_true")
    args = p.parse_args(argv)

    job_id = args.job_id
    frames_path = Path(args.frames_path)
    _update_task(job_id, {"status": "running", "progress_pct": 0.0, "error": None})
    try:
        with open(frames_path, "rb") as f:
            frames: list[dict] = pickle.load(f)
        total = len(frames)
        ds = init_common_data_saver(root_data_dir=args.root_data_dir, dataset_prefix=args.dataset_prefix)
        dataset_path = getattr(ds, "dataset_path", None)
        _update_task(job_id, {"frames_total": total, "dataset_path": dataset_path})
        last_idx = total - 1
        for i, frame in enumerate(frames):
            if args.mark_last_success and i == last_idx:
                frame["is_success"] = np.array([1], dtype=np.float64)
            ds.add_frame(frame)
            if total > 0 and (i == 0 or i == last_idx or (i + 1) % max(total // 20, 1) == 0):
                _update_task(
                    job_id,
                    {
                        "frames_written": i + 1,
                        "progress_pct": round((i + 1) / max(total, 1) * PROGRESS_ADD_FRAME_WEIGHT, 1),
                    },
                )
        ds.save_episode(parallel_encoding=False)
        try:
            ds.finalize()
        except Exception:
            pass
        _update_task(job_id, {"status": "done", "progress_pct": 100.0, "frames_written": total})
        return 0
    except Exception as e:
        _update_task(job_id, {"status": "failed", "error": str(e)})
        return 1
    finally:
        try:
            frames_path.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    # 支持 `python -m teleop.recording_pool --process-worker ...`
    import sys

    if "--process-worker" in sys.argv:
        raise SystemExit(_process_worker_main())
