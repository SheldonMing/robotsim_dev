#!/usr/bin/env bash
# 注释后回归：语法编译检查 + 重跑最小仿真闭环
set -e
cd /home/shaw/Projects/robosim-dev

echo '=== py_compile 语法检查 ==='
.venv/bin/python -m py_compile \
  robot/base.py envs/env.py envs/eval.py \
  utils/action_delta.py utils/eaik_sdk.py utils/rigidbind.py utils/is_success.py \
  IK/mink_IK.py
echo 'syntax OK'

echo '=== 重跑最小仿真闭环 ==='
bash scripts/run_sim_demo.sh