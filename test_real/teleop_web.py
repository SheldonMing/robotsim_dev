"""
独立 Web 控制台：监测遥操作工作进程是否已启动，并一键拉起工作进程。

与工作进程完全解耦：不 import 遥操作主逻辑，仅通过 subprocess + PID 文件协作。

用法（在项目根目录）:
  python test_real/teleop_web.py --port 8080

浏览器打开 http://127.0.0.1:8080/
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
import zmq

import pyarrow.parquet as pq
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
TELEOP_SCRIPT = ROOT_DIR / "test_real" / "test_teleop_robot.py"
TELEOP_RUNTIME_DIR = ROOT_DIR / "test_real" / ".runtime"
TELEOP_LOG_PATH = TELEOP_RUNTIME_DIR / "teleop_worker.log"
EVAL_WORKER_SCRIPT = ROOT_DIR / "teleop" / "eval_worker.py"
EVAL_LOG_PATH = TELEOP_RUNTIME_DIR / "eval_worker.log"
EVAL_CTRL_IPC = os.environ.get("EVAL_CTRL_IPC", "ipc:///tmp/teleop_eval_ctrl").strip()
DATA_ROOT = ROOT_DIR / "real_robot_data"
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}
VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}

# 确保可导入 teleop.supervisor
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from teleop.recording_pool import read_recording_tasks  # noqa: E402
from teleop.replay_worker import get_replay_worker  # noqa: E402
from teleop.supervisor import (  # noqa: E402
    is_teleop_worker_running,
    read_teleop_pid,
    REPO_ROOT,
    stop_teleop_worker,
)
from teleop.eval_supervisor import (  # noqa: E402
    is_eval_worker_running,
    read_eval_pid,
    stop_eval_worker,
)


def _read_teleop_log_tail(max_bytes: int = 384_000, max_lines: int = 500) -> tuple[str, str]:
    """
    返回 (日志文本, 说明)。stderr 已与 stdout 合并写入同一文件。
    """
    path = TELEOP_LOG_PATH
    if not path.is_file():
        return (
            "",
            f"尚无日志文件。启动遥操作后写入: {path}",
        )
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size <= max_bytes:
                raw = f.read()
            else:
                f.seek(-max_bytes, os.SEEK_END)
                raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        hints: list[str] = []
        if size > max_bytes:
            hints.append(f"文件较大，仅读取末尾约 {max_bytes // 1024} KB")
        if len(lines) > max_lines:
            lines = lines[-max_lines:]
            hints.append(f"仅显示末尾 {max_lines} 行")
        text = "\n".join(lines)
        hint = "；".join(hints) if hints else ""
        return text, hint

    except OSError as e:
        return "", f"读取日志失败: {e}"


def _read_eval_log_tail(max_bytes: int = 384_000, max_lines: int = 500) -> tuple[str, str]:
    """eval worker stdout/stderr 尾部（便于在网页查看 Traceback）。"""
    path = EVAL_LOG_PATH
    if not path.is_file():
        return (
            "",
            f"尚无 eval 日志文件。启动预测后写入: {path}",
        )
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size <= max_bytes:
                raw = f.read()
            else:
                f.seek(-max_bytes, os.SEEK_END)
                raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        hints: list[str] = []
        if size > max_bytes:
            hints.append(f"文件较大，仅读取末尾约 {max_bytes // 1024} KB")
        if len(lines) > max_lines:
            lines = lines[-max_lines:]
            hints.append(f"仅显示末尾 {max_lines} 行")
        text = "\n".join(lines)
        hint = "；".join(hints) if hints else ""
        return text, hint
    except OSError as e:
        return "", f"读取日志失败: {e}"


def _eval_ctrl_request(payload: dict[str, Any], timeout_ms: int = 2000) -> dict[str, Any]:
    """给 eval_worker 的 ZMQ ctrl 发送请求。"""
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.connect(EVAL_CTRL_IPC)
    try:
        sock.send_json(payload)
        resp = sock.recv_json()
        return resp if isinstance(resp, dict) else {"ok": False, "error": "invalid response"}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        try:
            sock.close()
        except Exception:
            pass


def _safe_dataset_dir(name: str) -> Path | None:
    p = (DATA_ROOT / name).resolve()
    try:
        p.relative_to(DATA_ROOT.resolve())
    except ValueError:
        return None
    if not p.is_dir():
        return None
    return p


def _dataset_summary(ds_dir: Path) -> dict[str, Any]:
    info_path = ds_dir / "meta" / "info.json"
    episodes = None
    total_frames = None
    if info_path.is_file():
        try:
            import json

            info = json.loads(info_path.read_text(encoding="utf-8"))
            episodes = info.get("total_episodes")
            total_frames = info.get("total_frames")
        except Exception:
            pass
    return {
        "name": ds_dir.name,
        "episodes": episodes,
        "total_frames": total_frames,
    }


def _list_dataset_videos(ds_dir: Path) -> list[dict[str, str]]:
    videos: list[dict[str, str]] = []
    for ext in VIDEO_EXTS:
        for p in ds_dir.rglob(f"*{ext}"):
            if not p.is_file():
                continue
            rel = p.relative_to(ds_dir).as_posix()
            videos.append(
                {
                    "relative_path": rel,
                    "name": p.name,
                    "url": f"/api/datasets/{ds_dir.name}/video?path={rel}",
                }
            )
    videos.sort(key=lambda x: x["relative_path"])
    return videos


def _list_dataset_parquets(ds_dir: Path) -> list[dict[str, str]]:
    files: list[dict[str, str]] = []
    for p in ds_dir.rglob("*.parquet"):
        if not p.is_file():
            continue
        rel = p.relative_to(ds_dir).as_posix()
        files.append({"relative_path": rel, "name": p.name})
    files.sort(key=lambda x: x["relative_path"])
    return files


def _to_float_vector(v: Any) -> list[float] | None:
    if v is None:
        return None
    if hasattr(v, "as_py"):
        v = v.as_py()
    if not isinstance(v, (list, tuple)):
        return None
    out: list[float] = []
    for x in v:
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            return None
    return out


def _extract_hand_xyz(rows: list[Any], start: int) -> dict[str, list[float | None]]:
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for row in rows:
        vec = _to_float_vector(row)
        if vec is None or len(vec) < start + 3:
            xs.append(None)
            ys.append(None)
            zs.append(None)
            continue
        xs.append(vec[start + 0])
        ys.append(vec[start + 1])
        zs.append(vec[start + 2])
    return {"x": xs, "y": ys, "z": zs}


def _parse_parquet_plot_data(parquet_path: Path) -> dict[str, Any]:
    table = pq.read_table(str(parquet_path), columns=["observation.state", "control"])
    data = table.to_pydict()
    obs_rows = data.get("observation.state")
    ctl_rows = data.get("control")
    if not isinstance(obs_rows, list) or not isinstance(ctl_rows, list):
        raise ValueError("parquet 中缺少 observation.state 或 control 列。")
    n = min(len(obs_rows), len(ctl_rows))
    obs_rows = obs_rows[:n]
    ctl_rows = ctl_rows[:n]
    return {
        "frames": n,
        "observation": {
            "right_xyz": _extract_hand_xyz(obs_rows, 7),  # 8~10 (1-based)
            "left_xyz": _extract_hand_xyz(obs_rows, 17),  # 18~20 (1-based)
        },
        "control": {
            "right_xyz": _extract_hand_xyz(ctl_rows, 7),
            "left_xyz": _extract_hand_xyz(ctl_rows, 17),
        },
    }

CONSOLE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>遥操作控制台</title>
  <style>
    :root { --bg:#0d1117; --card:#161b22; --text:#e6edf3; --muted:#8b949e; --ok:#238636; --bad:#da3633; --btn:#238636; --warn:#d29922; }
    body { font-family: system-ui, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 2rem; max-width: 720px; }
    h1 { font-size: 1.25rem; margin: 0 0 0.5rem; }
    p { color: var(--muted); margin: 0 0 1.5rem; line-height: 1.5; }
    .card { background: var(--card); border: 1px solid #30363d; border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem; }
    .row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
    .pill { padding: 0.35rem 0.75rem; border-radius: 999px; font-weight: 600; font-size: 0.85rem; }
    .pill.on { background: var(--ok); color: #fff; }
    .pill.off { background: #30363d; color: var(--muted); }
    button { background: var(--btn); color: #fff; border: none; padding: 0.65rem 1.25rem; border-radius: 8px;
             font-size: 1rem; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.danger { background: var(--bad); }
    #msg { margin-top: 1rem; font-size: 0.9rem; color: var(--muted); white-space: pre-wrap; }
    code { font-size: 0.8rem; background: #010409; padding: 0.15rem 0.4rem; border-radius: 4px; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-top: 0.5rem; }
    .pool-title { font-weight: 600; margin: 0 0 0.75rem; font-size: 0.95rem; color: var(--text); }
    .task { border: 1px solid #30363d; border-radius: 8px; padding: 0.65rem 0.85rem; margin-bottom: 0.5rem; background: #0d1117; }
    .task .meta { display: flex; justify-content: space-between; gap: 0.5rem; flex-wrap: wrap; font-size: 0.8rem; color: var(--muted); margin-bottom: 0.35rem; }
    .task .tag { font-size: 0.72rem; font-weight: 700; padding: 0.15rem 0.45rem; border-radius: 4px; text-transform: uppercase; }
    .tag.queued { background: #21262d; color: var(--muted); }
    .tag.running { background: #1f3d2c; color: #7ee787; }
    .tag.done { background: #1f3d2c; color: var(--ok); }
    .tag.failed { background: #3d1f1f; color: #ff7b72; }
    .bar { height: 6px; background: #21262d; border-radius: 3px; overflow: hidden; margin-top: 0.35rem; }
    .bar > i { display: block; height: 100%; background: linear-gradient(90deg, #238636, #2ea043); border-radius: 3px; transition: width 0.2s; }
    .bar.failed > i { background: var(--bad); }
    .empty-pool { color: var(--muted); font-size: 0.85rem; margin: 0; }
    .input-row { display: flex; gap: 0.75rem; flex-wrap: wrap; }
    select { background: #0d1117; color: var(--text); border: 1px solid #30363d; border-radius: 8px; padding: 0.45rem 0.6rem; min-width: 280px; }
    video { width: 100%; max-height: 360px; background: #000; border-radius: 8px; border: 1px solid #30363d; margin-top: 0.75rem; }
    .plot-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 0.75rem; margin-top: 0.75rem; }
    .plot-card { border:1px solid #30363d; border-radius: 8px; padding: 0.5rem; background:#0d1117; }
    .plot-title { font-size:0.8rem; color:var(--muted); margin:0 0 0.4rem; }
    svg.plot { width:100%; height:180px; display:block; background:#010409; border-radius:6px; border:1px solid #21262d; }
    .log-panel { margin-top: 0.75rem; max-height: min(50vh, 420px); overflow: auto; background: #010409; border: 1px solid #30363d;
                  border-radius: 8px; padding: 0.65rem 0.85rem; font-family: ui-monospace, monospace; font-size: 0.72rem; line-height: 1.45;
                  color: #c9d1d9; white-space: pre-wrap; word-break: break-all; }
    .log-panel .empty { color: var(--muted); font-style: italic; }
    .log-meta { font-size: 0.75rem; color: var(--muted); margin-top: 0.35rem; }
  </style>
</head>
<body>
  <h1>遥操作控制台</h1>
  <p>本页与遥操作进程<strong>独立</strong>。下方状态表示 <code>test_teleop_robot.py</code> 是否已运行并进入等待阶段（按 XR A 开始）。</p>
  <div class="card">
    <div class="row">
      <span>遥操作服务</span>
      <span id="status" class="pill off">检测中…</span>
    </div>
    <div class="row" style="margin-top:0.75rem;">
      <span style="color:var(--muted);font-size:0.85rem;">PID</span>
      <span id="pid" style="font-family:monospace;">—</span>
    </div>
  </div>
  <div class="card">
    <div class="btn-row">
      <button type="button" id="btn">一键启动遥操作服务</button>
      <button type="button" id="btn-stop" class="danger" disabled>停止遥操作服务</button>
    </div>
    <p style="margin:0.75rem 0 0;font-size:0.85rem;color:var(--muted);">将后台启动工作脚本；首次就绪需数秒（机器人与 XR 初始化）。停止会向进程发送 SIGTERM，后台录制队列会尽量写完再退出。</p>
    <div id="msg"></div>
    <p style="margin:1rem 0 0.35rem;font-size:0.9rem;font-weight:600;">遥操作进程输出（stdout + stderr，含 Traceback）</p>
    <p style="margin:0 0 0.5rem;font-size:0.8rem;color:var(--muted);">由子进程写入 <code>test_real/.runtime/teleop_worker.log</code>，下方每 1.5s 自动刷新末尾若干行。</p>
    <pre id="teleopLog" class="log-panel" aria-live="polite"><span class="empty">加载中…</span></pre>
    <div id="teleopLogMeta" class="log-meta"></div>
  </div>
  <div class="card">
    <p style="margin:0 0 0.5rem;font-size:0.9rem;font-weight:600;">V8/V9 评测进程输出（stdout + stderr）</p>
    <p style="margin:0 0 0.75rem;font-size:0.8rem;color:var(--muted);">由子进程写入 <code>test_real/.runtime/eval_worker.log</code>，下方每 1.5s 自动刷新末尾若干行。</p>
    <pre id="evalLog" class="log-panel" aria-live="polite"><span class="empty">加载中…</span></pre>
    <div id="evalLogMeta" class="log-meta"></div>
  </div>
  <div class="card">
    <p class="pool-title">数据集 Replay（ZMQ 下发 body_ctl）</p>
    <p style="margin:0 0 0.75rem;font-size:0.85rem;color:var(--muted);">从 <code>real_robot_data</code> 选 LeRobot 数据集目录，指定 episode 索引（可多集连续加载），按 10Hz <strong>在本机 bind PUB</strong>，默认与遥操作一致：<code>tcp://0.0.0.0:8848</code> + <code>ipc:///tmp/teleop_8848</code>。远端 <code>SUB.connect("tcp://本机IP:8848")</code> 即可收。若遥操作已在跑会占端口，需先停遥操作或改环境变量 <code>TELEOP_REPLAY_BIND_TCP</code> / <code>TELEOP_REPLAY_BIND_IPC</code>。</p>
    <div class="input-row" style="align-items:flex-end;">
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">数据集目录</div>
        <select id="replayDatasetSelect"></select>
      </div>
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">Episodes（逗号分隔，如 0 或 0,1）</div>
        <input id="replayEpisodes" type="text" value="0" style="background:#0d1117;color:var(--text);border:1px solid #30363d;border-radius:8px;padding:0.45rem 0.6rem;width:140px;" />
      </div>
      <button type="button" id="btn-replay-start">开始 Replay</button>
      <button type="button" id="btn-replay-stop" class="danger" disabled>停止 Replay</button>
    </div>
    <div style="margin-top:1rem;">
      <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.3rem;">加载进度 <span id="replayLoadLabel"></span></div>
      <div class="bar"><i id="replayLoadBar" style="width:0%"></i></div>
    </div>
    <div style="margin-top:0.75rem;">
      <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.3rem;">运行进度 <span id="replayRunLabel"></span></div>
      <div class="bar"><i id="replayRunBar" style="width:0%"></i></div>
    </div>
    <div id="replayMsg" style="margin-top:0.75rem;font-size:0.9rem;color:var(--muted);"></div>
    <div id="replayStatus" style="margin-top:0.5rem;font-size:0.8rem;color:var(--muted);font-family:monospace;"></div>
  </div>
  <div class="card">
    <p class="pool-title">V 预测评测（V8/V9）</p>
    <p style="margin:0 0 0.75rem;font-size:0.85rem;color:var(--muted);">可暂停发送预测请求；停止预测并开始录制后，数据由后台进程保存。</p>
    <div class="input-row" style="align-items:flex-end;">
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">模型版本</div>
        <select id="evalModelSelect">
          <option value="v8">v8</option>
          <option value="v9" selected>v9</option>
        </select>
      </div>
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">DURATION_TIME</div>
        <input id="evalDurationTime" type="number" value="300" step="1" style="background:#0d1117;color:var(--text);border:1px solid #30363d;border-radius:8px;padding:0.45rem 0.6rem;width:140px;" />
      </div>
      <button type="button" id="btn-eval-start">执行</button>
      <button type="button" id="btn-eval-pause" disabled>暂停发送预测请求</button>
      <button type="button" id="btn-eval-stoprecord" class="danger" disabled>停止预测并开始录制</button>
      <button type="button" id="btn-eval-stop" class="danger" disabled>停止进程</button>
    </div>
    <div id="evalStatus" style="margin-top:0.75rem;font-size:0.8rem;color:var(--muted);font-family:monospace;"></div>
  </div>
  <div class="card">
    <p class="pool-title">录制落盘任务池</p>
    <p style="margin:0 0 0.75rem;font-size:0.85rem;color:var(--muted);">遥操作进程在「按 Y → 按 A 保存」时把写盘挂到后台队列；下方为排队中 / 写入中 / 已完成任务及进度（仅 save_data=True 时有数据）。</p>
    <div id="pool"></div>
  </div>
  <div class="card">
    <p class="pool-title">数据读取与视频预览</p>
    <p style="margin:0 0 0.75rem;font-size:0.85rem;color:var(--muted);">从 <code>real_robot_data</code> 选择数据集目录，再选择其中视频文件直接播放。</p>
    <div class="input-row">
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">数据集目录</div>
        <select id="datasetSelect"></select>
      </div>
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">视频文件</div>
        <select id="videoSelect"></select>
      </div>
    </div>
    <div id="datasetMeta" style="font-size:0.8rem;color:var(--muted);margin-top:0.6rem;"></div>
    <video id="videoPlayer" controls preload="metadata"></video>
  </div>
  <div class="card">
    <p class="pool-title">Parquet 曲线（observation.state / control）</p>
    <p style="margin:0 0 0.75rem;font-size:0.85rem;color:var(--muted);">每条数据 28 维，按你的约定：8~18 为右手、18~28 为左手；此处仅绘制两侧前三维 xyz。</p>
    <div class="input-row">
      <div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:0.35rem;">Parquet 文件</div>
        <select id="parquetSelect"></select>
      </div>
    </div>
    <div id="parquetMeta" style="font-size:0.8rem;color:var(--muted);margin-top:0.6rem;"></div>
    <div class="plot-grid">
      <div class="plot-card"><div class="plot-title">observation.state - 右手 xyz</div><svg id="plotObsRight" class="plot" viewBox="0 0 600 180"></svg></div>
      <div class="plot-card"><div class="plot-title">observation.state - 左手 xyz</div><svg id="plotObsLeft" class="plot" viewBox="0 0 600 180"></svg></div>
      <div class="plot-card"><div class="plot-title">control - 右手 xyz</div><svg id="plotCtlRight" class="plot" viewBox="0 0 600 180"></svg></div>
      <div class="plot-card"><div class="plot-title">control - 左手 xyz</div><svg id="plotCtlLeft" class="plot" viewBox="0 0 600 180"></svg></div>
    </div>
  </div>
  <script>
    function escapeHtml(s) {
      if (s == null) return '';
      return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }
    function renderPool(tasks) {
      const el = document.getElementById('pool');
      if (!tasks || !tasks.length) {
        el.innerHTML = '<p class="empty-pool">暂无挂起的录制任务（或服务未启动 / 未产生保存）。</p>';
        return;
      }
      el.innerHTML = tasks.map(t => {
        const pct = Math.min(100, Math.max(0, Number(t.progress_pct) || 0));
        const tag = (t.status || 'unknown').toLowerCase();
        const barCls = tag === 'failed' ? 'bar failed' : 'bar';
        const err = t.error ? '<div style="color:#ff7b72;font-size:0.8rem;margin-top:0.35rem;">' + escapeHtml(t.error) + '</div>' : '';
        return '<div class="task">'
          + '<div class="meta"><span><strong>' + escapeHtml(t.task_label || '') + '</strong> · ' + escapeHtml(t.job_id || '') + '</span>'
          + '<span class="tag ' + escapeHtml(tag) + '">' + escapeHtml(tag) + '</span></div>'
          + '<div style="font-size:0.8rem;color:var(--muted);">' + (t.frames_written != null ? t.frames_written : 0) + ' / ' + (t.frames_total != null ? t.frames_total : 0) + ' 帧 · ' + pct + '%</div>'
          + '<div class="' + barCls + '"><i style="width:' + pct + '%"></i></div>'
          + (t.updated_at ? '<div style="font-size:0.72rem;color:var(--muted);margin-top:0.35rem;">' + escapeHtml(t.updated_at) + '</div>' : '')
          + err + '</div>';
      }).join('');
    }
    async function refreshTeleopLog() {
      const pre = document.getElementById('teleopLog');
      const meta = document.getElementById('teleopLogMeta');
      try {
        const r = await fetch('/api/teleop-log?lines=600');
        const d = await r.json();
        if (!r.ok || !d.ok) {
          pre.innerHTML = '<span class="empty">' + escapeHtml(d.detail || '加载失败') + '</span>';
          meta.textContent = '';
          return;
        }
        const t = d.content || '';
        if (!t.trim()) {
          pre.innerHTML = '<span class="empty">' + escapeHtml(d.hint || '（暂无内容）') + '</span>';
        } else {
          pre.textContent = t;
        }
        const parts = [];
        if (d.path) parts.push(d.path);
        if (d.hint) parts.push(d.hint);
        meta.textContent = parts.join(' · ');
      } catch (e) {
        pre.innerHTML = '<span class="empty">请求失败: ' + escapeHtml(String(e)) + '</span>';
        meta.textContent = '';
      }
    }
    async function refreshEvalLog() {
      const pre = document.getElementById('evalLog');
      const meta = document.getElementById('evalLogMeta');
      try {
        const r = await fetch('/api/eval-log?lines=600');
        const d = await r.json();
        if (!r.ok || !d.ok) {
          pre.innerHTML = '<span class="empty">' + escapeHtml(d.detail || '加载失败') + '</span>';
          meta.textContent = '';
          return;
        }
        const t = d.content || '';
        if (!t.trim()) {
          pre.innerHTML = '<span class="empty">' + escapeHtml(d.hint || '（暂无内容）') + '</span>';
        } else {
          pre.textContent = t;
        }
        const parts = [];
        if (d.path) parts.push(d.path);
        if (d.hint) parts.push(d.hint);
        meta.textContent = parts.join(' · ');
      } catch (e) {
        pre.innerHTML = '<span class="empty">请求失败: ' + escapeHtml(String(e)) + '</span>';
        meta.textContent = '';
      }
    }
    async function refreshPool() {
      try {
        const r = await fetch('/api/recording-tasks');
        const d = await r.json();
        renderPool(d.tasks || []);
      } catch (e) {
        document.getElementById('pool').innerHTML = '<p class="empty-pool">录制任务列表加载失败。</p>';
      }
    }
    async function refreshDatasets() {
      const dsEl = document.getElementById('datasetSelect');
      const metaEl = document.getElementById('datasetMeta');
      try {
        const r = await fetch('/api/datasets');
        const d = await r.json();
        const items = d.datasets || [];
        if (!items.length) {
          dsEl.innerHTML = '<option value="">未找到数据目录</option>';
          const rDs0 = document.getElementById('replayDatasetSelect');
          if (rDs0) rDs0.innerHTML = '<option value="">未找到数据目录</option>';
          metaEl.textContent = 'real_robot_data 下暂无数据目录。';
          document.getElementById('videoSelect').innerHTML = '<option value="">无视频</option>';
          document.getElementById('videoPlayer').removeAttribute('src');
          return;
        }
        dsEl.innerHTML = items.map((it, idx) =>
          '<option value="' + escapeHtml(it.name) + '"' + (idx===0?' selected':'') + '>' + escapeHtml(it.name) + '</option>'
        ).join('');
        const rDs = document.getElementById('replayDatasetSelect');
        if (rDs) rDs.innerHTML = dsEl.innerHTML;
        await refreshDatasetVideos();
      } catch (e) {
        dsEl.innerHTML = '<option value="">加载失败</option>';
        metaEl.textContent = '加载数据目录失败。';
      }
    }
    async function refreshDatasetVideos() {
      const dsEl = document.getElementById('datasetSelect');
      const vEl = document.getElementById('videoSelect');
      const metaEl = document.getElementById('datasetMeta');
      const player = document.getElementById('videoPlayer');
      const dataset = dsEl.value;
      if (!dataset) {
        vEl.innerHTML = '<option value="">无视频</option>';
        player.removeAttribute('src');
        return;
      }
      try {
        const r = await fetch('/api/datasets/' + encodeURIComponent(dataset) + '/videos');
        const d = await r.json();
        const videos = d.videos || [];
        const episodes = d.summary && d.summary.episodes != null ? d.summary.episodes : '未知';
        const frames = d.summary && d.summary.total_frames != null ? d.summary.total_frames : '未知';
        metaEl.textContent = 'episodes: ' + episodes + '，frames: ' + frames + '，videos: ' + videos.length;
        if (!videos.length) {
          vEl.innerHTML = '<option value="">该目录没有视频文件</option>';
          player.removeAttribute('src');
          player.load();
          return;
        }
        vEl.innerHTML = videos.map((it, idx) =>
          '<option value="' + escapeHtml(it.relative_path) + '"' + (idx===0?' selected':'') + '>' + escapeHtml(it.relative_path) + '</option>'
        ).join('');
        refreshVideoPlayer();
        await refreshParquets();
      } catch (e) {
        vEl.innerHTML = '<option value="">加载失败</option>';
        metaEl.textContent = '加载视频列表失败。';
      }
    }
    function buildPolyline(values, color) {
      const w = 600, h = 180, pad = 12;
      const valid = values.filter(v => Number.isFinite(v));
      if (!valid.length) return '';
      let vmin = Math.min(...valid), vmax = Math.max(...valid);
      if (Math.abs(vmax - vmin) < 1e-9) { vmin -= 1; vmax += 1; }
      const n = values.length;
      const pts = [];
      for (let i = 0; i < n; i++) {
        const v = values[i];
        if (!Number.isFinite(v)) continue;
        const x = pad + (n <= 1 ? 0 : i * (w - 2 * pad) / (n - 1));
        const y = h - pad - ((v - vmin) / (vmax - vmin)) * (h - 2 * pad);
        pts.push(x.toFixed(2) + ',' + y.toFixed(2));
      }
      if (!pts.length) return '';
      return '<polyline fill="none" stroke="' + color + '" stroke-width="1.8" points="' + pts.join(' ') + '"></polyline>';
    }
    function drawXYZ(svgId, xyz) {
      const svg = document.getElementById(svgId);
      const x = (xyz && xyz.x) || [];
      const y = (xyz && xyz.y) || [];
      const z = (xyz && xyz.z) || [];
      svg.innerHTML =
        '<line x1="12" y1="168" x2="588" y2="168" stroke="#30363d" stroke-width="1"></line>' +
        '<line x1="12" y1="12" x2="12" y2="168" stroke="#30363d" stroke-width="1"></line>' +
        buildPolyline(x, '#ff7b72') +
        buildPolyline(y, '#3fb950') +
        buildPolyline(z, '#58a6ff');
    }
    async function refreshParquets() {
      const dsEl = document.getElementById('datasetSelect');
      const pEl = document.getElementById('parquetSelect');
      const metaEl = document.getElementById('parquetMeta');
      const dataset = dsEl.value;
      if (!dataset) {
        pEl.innerHTML = '<option value="">无 parquet</option>';
        metaEl.textContent = '';
        drawXYZ('plotObsRight', null); drawXYZ('plotObsLeft', null); drawXYZ('plotCtlRight', null); drawXYZ('plotCtlLeft', null);
        return;
      }
      try {
        const r = await fetch('/api/datasets/' + encodeURIComponent(dataset) + '/parquets');
        const d = await r.json();
        const files = d.parquets || [];
        if (!files.length) {
          pEl.innerHTML = '<option value="">该目录没有 parquet</option>';
          metaEl.textContent = '未找到 parquet 文件。';
          drawXYZ('plotObsRight', null); drawXYZ('plotObsLeft', null); drawXYZ('plotCtlRight', null); drawXYZ('plotCtlLeft', null);
          return;
        }
        pEl.innerHTML = files.map((it, idx) =>
          '<option value="' + escapeHtml(it.relative_path) + '"' + (idx===0?' selected':'') + '>' + escapeHtml(it.relative_path) + '</option>'
        ).join('');
        await refreshParquetPlot();
      } catch (e) {
        pEl.innerHTML = '<option value="">加载失败</option>';
        metaEl.textContent = '加载 parquet 列表失败。';
      }
    }
    async function refreshParquetPlot() {
      const dataset = document.getElementById('datasetSelect').value;
      const path = document.getElementById('parquetSelect').value;
      const metaEl = document.getElementById('parquetMeta');
      if (!dataset || !path) {
        metaEl.textContent = '';
        return;
      }
      try {
        const r = await fetch('/api/datasets/' + encodeURIComponent(dataset) + '/parquet-plot?path=' + encodeURIComponent(path));
        const d = await r.json();
        if (!r.ok || !d.ok) {
          metaEl.textContent = d.detail || ('HTTP ' + r.status);
          return;
        }
        metaEl.textContent = 'frames: ' + (d.frames || 0) + '，红/绿/蓝分别对应 x/y/z';
        drawXYZ('plotObsRight', d.observation && d.observation.right_xyz);
        drawXYZ('plotObsLeft', d.observation && d.observation.left_xyz);
        drawXYZ('plotCtlRight', d.control && d.control.right_xyz);
        drawXYZ('plotCtlLeft', d.control && d.control.left_xyz);
      } catch (e) {
        metaEl.textContent = '读取 parquet 失败: ' + e;
      }
    }
    function refreshVideoPlayer() {
      const dataset = document.getElementById('datasetSelect').value;
      const rel = document.getElementById('videoSelect').value;
      const player = document.getElementById('videoPlayer');
      if (!dataset || !rel) {
        player.removeAttribute('src');
        player.load();
        return;
      }
      player.src = '/api/datasets/' + encodeURIComponent(dataset) + '/video?path=' + encodeURIComponent(rel);
      player.load();
    }
    async function refresh() {
      try {
        const r = await fetch('/api/teleop-status');
        const d = await r.json();
        const on = d.running;
        const el = document.getElementById('status');
        el.textContent = on ? '运行中' : '未运行';
        el.className = 'pill ' + (on ? 'on' : 'off');
        document.getElementById('pid').textContent = d.pid != null ? d.pid : '—';
        document.getElementById('btn').disabled = on;
        document.getElementById('btn-stop').disabled = !on;
      } catch (e) {
        document.getElementById('status').textContent = '请求失败';
        document.getElementById('status').className = 'pill off';
        document.getElementById('btn-stop').disabled = true;
      }
    }
    document.getElementById('btn').onclick = async () => {
      const msg = document.getElementById('msg');
      msg.textContent = '正在启动…';
      try {
        const r = await fetch('/api/start-teleop', { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.ok) {
          msg.textContent = d.message || '已下发启动命令，请稍候刷新状态。';
        } else {
          msg.textContent = d.detail || d.message || ('HTTP ' + r.status);
        }
      } catch (e) {
        msg.textContent = '请求失败: ' + e;
      }
      refresh();
      refreshPool();
    };
    document.getElementById('btn-stop').onclick = async () => {
      const msg = document.getElementById('msg');
      msg.textContent = '正在停止…';
      try {
        const r = await fetch('/api/stop-teleop', { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.ok) {
          msg.textContent = d.message || '已发送停止信号。';
        } else {
          msg.textContent = d.detail || d.message || ('HTTP ' + r.status);
        }
      } catch (e) {
        msg.textContent = '请求失败: ' + e;
      }
      refresh();
      refreshPool();
    };
    function parseReplayEpisodes(text) {
      const parts = String(text || '').split(/[,\\s]+/).map(s => s.trim()).filter(Boolean);
      const out = [];
      for (const p of parts) {
        const n = parseInt(p, 10);
        if (Number.isNaN(n)) return { error: 'episode 必须为整数: ' + p };
        out.push(n);
      }
      if (!out.length) return { error: '至少填写一个 episode' };
      return { episodes: out };
    }
    function setReplayBar(innerId, pct) {
      const inner = document.getElementById(innerId);
      if (inner) inner.style.width = Math.min(100, Math.max(0, Number(pct) || 0)) + '%';
    }
    async function refreshReplayStatus() {
      const el = document.getElementById('replayStatus');
      const stopBtn = document.getElementById('btn-replay-stop');
      const startBtn = document.getElementById('btn-replay-start');
      const loadLabel = document.getElementById('replayLoadLabel');
      const runLabel = document.getElementById('replayRunLabel');
      try {
        const r = await fetch('/api/replay/status');
        const d = await r.json();
        const running = !!d.running;
        const loading = !!d.loading;
        const busy = loading || running;
        if (stopBtn) stopBtn.disabled = !busy;
        if (startBtn) startBtn.disabled = busy;
        const loadPct = Number(d.load_pct) || 0;
        const runPct = Number(d.run_pct) || 0;
        const lc = d.load_current != null ? d.load_current : 0;
        const lt = d.load_total != null ? d.load_total : 0;
        const idx = d.index != null ? d.index : 0;
        const tot = d.total != null ? d.total : 0;
        if (loadLabel) {
          if (loading && lt > 0) {
            loadLabel.textContent = '(' + lc + ' / ' + lt + ' 帧 · ' + loadPct.toFixed(1) + '%)';
          } else if (loading) {
            loadLabel.textContent = '(打开数据集中…)';
          } else if (lt > 0) {
            loadLabel.textContent = '(已加载 ' + lt + ' 帧)';
          } else {
            loadLabel.textContent = '';
          }
        }
        if (runLabel) {
          if (running && tot > 0) {
            runLabel.textContent = '(当前帧 ' + (idx + 1) + ' / ' + tot + ' · ' + runPct.toFixed(1) + '% · 循环播放)';
          } else {
            runLabel.textContent = '';
          }
        }
        let loadBarW = 0;
        if (loading) loadBarW = loadPct;
        else if (lt > 0) loadBarW = 100;
        setReplayBar('replayLoadBar', loadBarW);
        setReplayBar('replayRunBar', running ? runPct : 0);
        if (!el) return;
        const zmqEp = Array.isArray(d.zmq_endpoints) ? d.zmq_endpoints.join(' | ') : (d.zmq_addr || '');
        if (loading) {
          el.textContent = '加载中 · ' + (d.dataset || '') + ' · episodes ' + JSON.stringify(d.episodes || []) + ' · bind 目标: ' + zmqEp;
        } else if (running) {
          el.textContent = '运行中 · ' + (d.dataset || '') + ' · episodes ' + JSON.stringify(d.episodes || []) + ' · 帧 ' + (idx + 1) + '/' + tot + ' · ' + zmqEp;
        } else {
          el.textContent = (d.error ? ('上次错误: ' + d.error) : '空闲') + (zmqEp ? (' · 将 bind: ' + zmqEp) : '');
        }
      } catch (e) {
        if (el) el.textContent = '状态请求失败';
      }
    }
    document.getElementById('btn-replay-start').onclick = async () => {
      const msg = document.getElementById('replayMsg');
      const dataset = document.getElementById('replayDatasetSelect').value;
      const parsed = parseReplayEpisodes(document.getElementById('replayEpisodes').value);
      if (parsed.error) {
        msg.textContent = parsed.error;
        return;
      }
      if (!dataset) {
        msg.textContent = '请选择数据集目录。';
        return;
      }
      msg.textContent = '正在启动 replay…';
      try {
        const r = await fetch('/api/replay/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dataset: dataset, episodes: parsed.episodes }),
        });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.ok) {
          msg.textContent = d.message || '已开始。';
        } else {
          msg.textContent = d.detail || d.message || ('HTTP ' + r.status);
        }
      } catch (e) {
        msg.textContent = '请求失败: ' + e;
      }
      refreshReplayStatus();
    };
    document.getElementById('btn-replay-stop').onclick = async () => {
      const msg = document.getElementById('replayMsg');
      try {
        const r = await fetch('/api/replay/stop', { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        msg.textContent = (r.ok && d.ok) ? (d.message || '已停止。') : (d.detail || d.message || ('HTTP ' + r.status));
      } catch (e) {
        msg.textContent = '请求失败: ' + e;
      }
      refreshReplayStatus();
    };
    let evalLast = { running: false, paused: false };
    async function refreshEvalStatus() {
      const el = document.getElementById('evalStatus');
      const startBtn = document.getElementById('btn-eval-start');
      const pauseBtn = document.getElementById('btn-eval-pause');
      const stopRecBtn = document.getElementById('btn-eval-stoprecord');
      const stopBtn = document.getElementById('btn-eval-stop');
      try {
        const r = await fetch('/api/eval/status');
        const d = await r.json();
        const running = !!d.running;
        const paused = !!d.paused;
        evalLast.running = running;
        evalLast.paused = paused;

        if (startBtn) startBtn.disabled = running;
        if (pauseBtn) {
          pauseBtn.disabled = !running;
          pauseBtn.textContent = paused ? '继续发送预测请求' : '暂停发送预测请求';
        }
        if (stopRecBtn) stopRecBtn.disabled = !running || !!d.stop_prediction;
        if (stopBtn) stopBtn.disabled = !running;

        if (el) {
          if (!running) {
            el.textContent = '空闲';
          } else {
            const step = (d.current_step != null ? d.current_step : '—');
            const recFrames = (d.recording_frames != null ? d.recording_frames : '—');
            const dsPath = d.dataset_save_path ? String(d.dataset_save_path) : '';
            let ctlPreview = '';
            if (Array.isArray(d.target_control_current) && d.target_control_current.length > 0) {
              const a = d.target_control_current.slice(0, 10).map(x => (Number(x).toFixed ? Number(x).toFixed(3) : x));
              ctlPreview = ' · ctl[0..9]=' + a.join(', ');
            }
            let actPreview = '';
            if (Array.isArray(d.target_action_last_row) && d.target_action_last_row.length > 0) {
              const b = d.target_action_last_row.slice(0, 10).map(x => (Number(x).toFixed ? Number(x).toFixed(3) : x));
              actPreview = ' · act[0..9]=' + b.join(', ');
            }
            el.textContent =
              'running · ' + (d.version || '') +
              ' · step=' + step +
              ' · paused=' + paused +
              ' · stop_prediction=' + (!!d.stop_prediction) +
              ' · recording_frames=' + recFrames +
              (d.duration != null ? (' · duration=' + Number(d.duration).toFixed(0) + 's') : '') +
              (dsPath ? (' · save=' + dsPath) : '') +
              ctlPreview +
              (d.target_action_sequence_shape ? (' · action_shape=' + JSON.stringify(d.target_action_sequence_shape)) : '') +
              actPreview;
          }
        }
      } catch (e) {
        if (el) el.textContent = '状态请求失败';
        if (startBtn) startBtn.disabled = false;
        if (pauseBtn) pauseBtn.disabled = true;
        if (stopRecBtn) stopRecBtn.disabled = true;
        if (stopBtn) stopBtn.disabled = true;
      }
    }

    document.getElementById('btn-eval-start').onclick = async () => {
      const model = document.getElementById('evalModelSelect').value;
      const duration = Number(document.getElementById('evalDurationTime').value);
      const el = document.getElementById('evalStatus');
      try {
        el.textContent = '正在启动 eval worker…';
        const r = await fetch('/api/eval/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ version: model, duration_time: duration }),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok || !d.ok) {
          el.textContent = d.detail || d.message || ('HTTP ' + r.status);
        } else {
          el.textContent = d.message || '已启动。';
        }
      } catch (e) {
        el.textContent = '请求失败: ' + e;
      }
      refreshEvalStatus();
      refreshPool();
    };

    document.getElementById('btn-eval-pause').onclick = async () => {
      try {
        const nextPaused = !evalLast.paused;
        const r = await fetch('/api/eval/pause', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ paused: nextPaused }),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok || !d.ok) throw new Error(d.detail || d.message || ('HTTP ' + r.status));
      } catch (e) {
        const el = document.getElementById('evalStatus');
        el.textContent = '请求失败: ' + e;
      }
      refreshEvalStatus();
    };

    document.getElementById('btn-eval-stoprecord').onclick = async () => {
      try {
        const el = document.getElementById('evalStatus');
        el.textContent = '正在停止预测并开始录制…';
        const r = await fetch('/api/eval/stop-and-record', { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        if (!r.ok || !d.ok) throw new Error(d.detail || d.message || ('HTTP ' + r.status));
      } catch (e) {
        const el = document.getElementById('evalStatus');
        el.textContent = '请求失败: ' + e;
      }
      refreshEvalStatus();
      refreshPool();
    };

    document.getElementById('btn-eval-stop').onclick = async () => {
      try {
        const el = document.getElementById('evalStatus');
        el.textContent = '正在停止 eval worker…';
        const r = await fetch('/api/eval/stop', { method: 'POST' });
        const d = await r.json().catch(() => ({}));
        if (!r.ok || !d.ok) throw new Error(d.detail || d.message || ('HTTP ' + r.status));
      } catch (e) {
        const el = document.getElementById('evalStatus');
        el.textContent = '请求失败: ' + e;
      }
      refreshEvalStatus();
      refreshPool();
    };

    refreshEvalStatus();
    document.getElementById('datasetSelect').onchange = refreshDatasetVideos;
    document.getElementById('videoSelect').onchange = refreshVideoPlayer;
    document.getElementById('parquetSelect').onchange = refreshParquetPlot;
    refresh();
    refreshPool();
    refreshTeleopLog();
    refreshEvalLog();
    refreshDatasets();
    refreshReplayStatus();
    setInterval(refresh, 2000);
    setInterval(refreshPool, 1500);
    setInterval(refreshTeleopLog, 1500);
    setInterval(refreshEvalLog, 1500);
    setInterval(refreshReplayStatus, 300);
    setInterval(refreshEvalStatus, 500);
  </script>
</body>
</html>
"""


def create_console_app() -> FastAPI:
    app = FastAPI(title="Teleop Console", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return CONSOLE_HTML

    @app.get("/api/teleop-status")
    async def teleop_status() -> dict:
        running = is_teleop_worker_running()
        pid = read_teleop_pid() if running else None
        return {"running": running, "pid": pid}

    @app.get("/api/replay/status")
    async def replay_status() -> dict:
        return get_replay_worker().status()

    @app.post("/api/replay/stop")
    async def replay_stop() -> JSONResponse:
        ok, msg = get_replay_worker().stop()
        if not ok:
            return JSONResponse(status_code=400, content={"ok": False, "detail": msg})
        return {"ok": True, "message": msg}

    @app.post("/api/replay/start")
    async def replay_start(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        name = body.get("dataset")
        if not name or not isinstance(name, str):
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "缺少 dataset（数据集目录名）。"},
            )
        ds_dir = _safe_dataset_dir(name.strip())
        if ds_dir is None:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "数据集目录不存在或路径非法。"},
            )
        eps = body.get("episodes")
        if eps is None:
            episodes = [0]
        elif isinstance(eps, list):
            try:
                episodes = [int(x) for x in eps]
            except (TypeError, ValueError):
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "detail": "episodes 须为整数数组。"},
                )
        else:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "episodes 须为整数数组。"},
            )
        ok, msg = get_replay_worker().start(ds_dir, episodes)
        if not ok:
            return JSONResponse(status_code=400, content={"ok": False, "detail": msg})
        return {"ok": True, "message": msg}

    @app.get("/api/eval-log")
    async def eval_log(lines: int = 600) -> JSONResponse:
        n = max(20, min(2500, int(lines)))
        content, hint = _read_eval_log_tail(max_lines=n)
        return JSONResponse(
            content={
                "ok": True,
                "path": str(EVAL_LOG_PATH),
                "content": content,
                "hint": hint or None,
            }
        )

    # ===================== V8/V9 预测评测控制 =====================
    @app.get("/api/eval/status")
    async def eval_status() -> dict[str, Any]:
        running = is_eval_worker_running()
        if not running:
            return {"running": False}
        resp = _eval_ctrl_request({"cmd": "status"})
        # resp 形如 {running:true, paused:..., ok:true/false}
        if not isinstance(resp, dict):
            resp = {"ok": False, "error": "invalid resp"}
        resp.setdefault("running", True)
        return resp

    @app.post("/api/eval/start")
    async def eval_start(request: Request) -> JSONResponse:
        body: dict[str, Any]
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        version = body.get("version")
        if version not in ("v8", "v9"):
            return JSONResponse(status_code=400, content={"ok": False, "detail": "version 只能是 v8 或 v9。"})
        duration_time = body.get("duration_time", 300)
        try:
            duration_time = float(duration_time)
        except (TypeError, ValueError):
            duration_time = 300.0
        if duration_time <= 0:
            duration_time = 300.0

        if is_eval_worker_running():
            return JSONResponse(status_code=409, content={"ok": False, "detail": "eval worker 已在运行。"})
        if not EVAL_WORKER_SCRIPT.is_file():
            return JSONResponse(status_code=500, content={"ok": False, "detail": f"找不到脚本: {EVAL_WORKER_SCRIPT}"})

        try:
            TELEOP_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            log_f = open(EVAL_LOG_PATH, "a", encoding="utf-8")
            log_f.write(f"\n--- spawn eval {version} {datetime.now()} ---\n")
            log_f.flush()
            child_env = os.environ.copy()
            child_env.setdefault("PYTHONUNBUFFERED", "1")
            child_env["EVAL_WEB_WORKER"] = "1"
            child_env["EVAL_CTRL_IPC"] = EVAL_CTRL_IPC

            eval_python = os.environ.get("EVAL_PYTHON", "python3.10").strip()
            subprocess.Popen(
                [eval_python, "-u", str(EVAL_WORKER_SCRIPT), "--version", version, "--duration", str(duration_time)],
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=child_env,
            )
        except OSError as e:
            return JSONResponse(status_code=500, content={"ok": False, "detail": str(e)})

        return {"ok": True, "message": "已启动 eval worker。"}

    @app.post("/api/eval/pause")
    async def eval_pause(request: Request) -> JSONResponse:
        body: dict[str, Any]
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        paused = body.get("paused", True)
        paused = bool(paused)
        if not is_eval_worker_running():
            return JSONResponse(status_code=409, content={"ok": False, "detail": "eval worker 未在运行。"})
        resp = _eval_ctrl_request({"cmd": "pause", "paused": paused})
        if isinstance(resp, dict) and resp.get("ok") is False:
            return JSONResponse(status_code=400, content=resp)
        return JSONResponse(status_code=200, content=resp)

    @app.post("/api/eval/stop-and-record")
    async def eval_stop_and_record() -> JSONResponse:
        if not is_eval_worker_running():
            return JSONResponse(status_code=409, content={"ok": False, "detail": "eval worker 未在运行。"})
        resp = _eval_ctrl_request({"cmd": "stop_and_record"})
        if isinstance(resp, dict) and resp.get("ok") is False:
            return JSONResponse(status_code=400, content=resp)
        return JSONResponse(status_code=200, content=resp)

    @app.post("/api/eval/stop")
    async def eval_stop() -> JSONResponse:
        ok, detail = stop_eval_worker()
        if not ok:
            return JSONResponse(status_code=400, content={"ok": False, "detail": detail})
        return {"ok": True, "message": detail}

    @app.get("/api/teleop-log")
    async def teleop_log(lines: int = 500) -> JSONResponse:
        """遥操作子进程 stdout/stderr 合并日志的尾部（便于在网页查看 Traceback）。"""
        n = max(20, min(2000, int(lines)))
        content, hint = _read_teleop_log_tail(max_lines=n)
        return JSONResponse(
            content={
                "ok": True,
                "path": str(TELEOP_LOG_PATH),
                "content": content,
                "hint": hint or None,
            }
        )

    @app.post("/api/start-teleop")
    async def start_teleop() -> JSONResponse:
        if is_teleop_worker_running():
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "detail": "遥操作服务已在运行，请勿重复启动。",
                },
            )
        if not TELEOP_SCRIPT.is_file():
            return JSONResponse(
                status_code=500,
                content={
                    "ok": False,
                    "detail": f"找不到脚本: {TELEOP_SCRIPT}",
                },
            )
        try:
            TELEOP_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            log_f = open(TELEOP_LOG_PATH, "a", encoding="utf-8")
            log_f.write(f"\n--- spawn {datetime.now()} ---\n")
            log_f.flush()
            child_env = os.environ.copy()
            # 行缓冲/尽快把 print 与 Traceback 刷入日志文件，便于 Web 端看到
            child_env.setdefault("PYTHONUNBUFFERED", "1")
            subprocess.Popen(
                [sys.executable, "-u", str(TELEOP_SCRIPT)],
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=child_env,
            )
        except OSError as e:
            return JSONResponse(
                status_code=500,
                content={"ok": False, "detail": str(e)},
            )
        return {
            "ok": True,
            "message": "已启动遥操作子进程。初始化完成后状态将变为「运行中」；本页下方可查看实时日志（含 Traceback）。",
        }

    @app.post("/api/stop-teleop")
    async def stop_teleop() -> JSONResponse:
        ok, detail = stop_teleop_worker()
        if not ok:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": detail},
            )
        return {"ok": True, "message": detail}

    @app.get("/api/recording-tasks")
    async def recording_tasks() -> dict:
        data = read_recording_tasks()
        tasks = data.get("tasks")
        if not isinstance(tasks, list):
            tasks = []
        return {"tasks": tasks}

    @app.get("/api/datasets")
    async def list_datasets() -> dict:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        dirs = [p for p in DATA_ROOT.iterdir() if p.is_dir()]
        dirs.sort(key=lambda p: p.name, reverse=True)
        return {"datasets": [_dataset_summary(p) for p in dirs]}

    @app.get("/api/datasets/{dataset_name}/videos")
    async def list_dataset_videos(dataset_name: str) -> JSONResponse:
        ds_dir = _safe_dataset_dir(dataset_name)
        if ds_dir is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "detail": "数据集目录不存在。"},
            )
        return JSONResponse(
            content={
                "ok": True,
                "summary": _dataset_summary(ds_dir),
                "videos": _list_dataset_videos(ds_dir),
            }
        )

    @app.get("/api/datasets/{dataset_name}/parquets")
    async def list_dataset_parquets(dataset_name: str) -> JSONResponse:
        ds_dir = _safe_dataset_dir(dataset_name)
        if ds_dir is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "detail": "数据集目录不存在。"},
            )
        return JSONResponse(content={"ok": True, "parquets": _list_dataset_parquets(ds_dir)})

    @app.get("/api/datasets/{dataset_name}/parquet-plot")
    async def get_parquet_plot_data(dataset_name: str, path: str) -> JSONResponse:
        ds_dir = _safe_dataset_dir(dataset_name)
        if ds_dir is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "detail": "数据集目录不存在。"},
            )
        if not path:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "缺少 parquet 路径参数 path。"},
            )
        target = (ds_dir / path).resolve()
        try:
            target.relative_to(ds_dir)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "非法路径。"},
            )
        if not target.is_file() or target.suffix.lower() != ".parquet":
            return JSONResponse(
                status_code=404,
                content={"ok": False, "detail": "parquet 文件不存在。"},
            )
        try:
            payload = _parse_parquet_plot_data(target)
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": f"解析 parquet 失败: {e}"},
            )
        return JSONResponse(content={"ok": True, **payload})

    @app.get("/api/datasets/{dataset_name}/video")
    async def stream_dataset_video(dataset_name: str, path: str):
        ds_dir = _safe_dataset_dir(dataset_name)
        if ds_dir is None:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "detail": "数据集目录不存在。"},
            )
        if not path:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "缺少视频路径参数 path。"},
            )
        target = (ds_dir / path).resolve()
        try:
            target.relative_to(ds_dir)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "非法路径。"},
            )
        if not target.is_file():
            return JSONResponse(
                status_code=404,
                content={"ok": False, "detail": "视频文件不存在。"},
            )
        if target.suffix.lower() not in VIDEO_EXTS:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "detail": "不是支持的视频格式。"},
            )
        return FileResponse(
            path=str(target),
            media_type=VIDEO_MEDIA_TYPES.get(target.suffix.lower(), "application/octet-stream"),
            filename=target.name,
        )

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "service": "teleop_console"}

    return app


def main() -> None:
    import argparse
    import uvicorn

    p = argparse.ArgumentParser(description="遥操作独立 Web 控制台")
    p.add_argument("--host", default="127.0.0.1", help="默认仅本机，避免误暴露启动接口")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    app = create_console_app()
    print(f"控制台: http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
