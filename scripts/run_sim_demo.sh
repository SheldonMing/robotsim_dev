#!/usr/bin/env bash
# 纯仿真最小闭环启动脚本：3 个并行 MuJoCo 环境 + fake model
# 用法: bash scripts/run_sim_demo.sh
set -e
cd "$(dirname "$0")/.."

# MuJoCo 离屏渲染走 EGL（WSL2 GPU 直通已验证可用）
export MUJOCO_GL=egl
# 项目根目录进 PYTHONPATH，保证 envs/utils/robot 可导入
export PYTHONPATH="$PWD:$PWD/stubs:${PYTHONPATH:-}"

exec .venv/bin/python envs/eval.py "$@"