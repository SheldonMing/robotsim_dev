"""
仅启动仪表盘 Web 服务（无 XR / 机器人循环），用于检查端口与页面。

用法:
  python -m teleop.run_dashboard_only --port 8765
"""

from __future__ import annotations

import argparse

import uvicorn

from teleop.dashboard_state import TeleopDashboardState
from teleop.web_app import create_dashboard_app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    state = TeleopDashboardState(robot_addr="(standalone demo)")
    state.log("仪表盘已启动（无遥操作循环）")
    app = create_dashboard_app(state)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
