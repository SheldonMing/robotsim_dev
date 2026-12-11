"""遥操作仪表盘：单页 + JSON API。"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from teleop.dashboard_state import TeleopDashboardState

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Teleop 服务</title>
  <style>
    :root { --bg:#0f1419; --card:#1a2332; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; }
    * { box-sizing: border-box; }
    body { font-family: ui-sans-serif, system-ui, sans-serif; background: var(--bg); color: var(--text);
           margin: 0; padding: 1.5rem; line-height: 1.5; }
    h1 { font-size: 1.35rem; font-weight: 600; margin: 0 0 1rem; }
    .grid { display: grid; gap: 1rem; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); }
    .card { background: var(--card); border-radius: 10px; padding: 1rem; border: 1px solid #30363d; }
    .card h2 { font-size: 0.75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
               margin: 0 0 0.5rem; font-weight: 600; }
    .value { font-size: 1.5rem; font-weight: 600; color: var(--accent); }
    .sub { font-size: 0.85rem; color: var(--muted); margin-top: 0.35rem; }
    pre { background: #010409; border-radius: 8px; padding: 0.75rem; font-size: 0.78rem;
          overflow: auto; max-height: 280px; margin: 0; border: 1px solid #30363d; }
    .pill { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; font-size: 0.75rem;
            font-weight: 600; }
    .on { background: #238636; color: #fff; }
    .off { background: #30363d; color: var(--muted); }
    footer { margin-top: 1.5rem; font-size: 0.8rem; color: var(--muted); }
  </style>
</head>
<body>
  <h1>遥操作服务面板</h1>
  <p style="color:var(--muted); margin-top:0;">状态由控制循环推送；后续可在此加相机预览、按钮与配置项。</p>
  <div class="grid" id="metrics"></div>
  <div class="card" style="margin-top:1rem;">
    <h2>最近日志</h2>
    <pre id="log"></pre>
  </div>
  <footer>API: <code>/api/status</code> · 每 500ms 刷新</footer>
  <script>
    function pill(on, label) {
      return '<span class="pill ' + (on ? 'on' : 'off') + '">' + label + '</span>';
    }
    async function refresh() {
      try {
        const r = await fetch('/api/status');
        const d = await r.json();
        document.getElementById('metrics').innerHTML =
          '<div class="card"><h2>运行中</h2><div>' + pill(d.running, d.running ? '是' : '否') + '</div></div>' +
          '<div class="card"><h2>已开始遥操作</h2><div>' + pill(d.start_flag, d.start_flag ? '是' : '否') + '</div></div>' +
          '<div class="card"><h2>录制中</h2><div>' + pill(d.recording, d.recording ? '录制' : '空闲') + '</div></div>' +
          '<div class="card"><h2>当前任务 ID</h2><div class="value">' + d.task_id + '</div></div>' +
          '<div class="card"><h2>缓冲帧数</h2><div class="value">' + d.frames_buffered + '</div></div>' +
          '<div class="card"><h2>循环频率</h2><div class="value">' + d.loop_hz + ' Hz</div>' +
          '<div class="sub">目标 ' + d.control_freq_target_hz + ' Hz · 周期 ' + d.last_loop_dt_ms + ' ms</div></div>' +
          '<div class="card"><h2>机器人</h2><div style="word-break:break-all;font-size:0.9rem;">' +
          (d.robot_addr || '—') + '</div></div>';
        document.getElementById('log').textContent = (d.messages || []).join('\\n') || '（暂无）';
      } catch (e) {
        document.getElementById('log').textContent = '拉取失败: ' + e;
      }
    }
    refresh();
    setInterval(refresh, 500);
  </script>
</body>
</html>
"""


def create_dashboard_app(state: TeleopDashboardState) -> FastAPI:
    """构建仪表盘应用：/ 返回内嵌单页（500ms 轮询），/api/status 返回状态快照"""
    app = FastAPI(title="Teleop Dashboard", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/status")
    async def api_status() -> dict:
        return state.snapshot()

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True}

    return app
