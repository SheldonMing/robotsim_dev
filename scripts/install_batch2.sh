#!/usr/bin/env bash
# 修正轮子文件名（%2B -> +）后安装，再装 lerobot
set -e
cd /home/shaw/Projects/robosim-dev/.wheels
for f in *%2B*.whl; do
  [ -f "$f" ] || continue
  new="${f//%2B/+}"
  mv -v "$f" "$new"
done
cd /home/shaw/Projects/robosim-dev

echo '=== install torch cpu ==='
.venv/bin/pip install ".wheels/torch-2.10.0+cpu-cp310-cp310-manylinux_2_28_x86_64.whl" 2>&1 | tail -3
echo '=== install torchvision cpu ==='
.venv/bin/pip install ".wheels/torchvision-0.25.0+cpu-cp310-cp310-manylinux_2_28_x86_64.whl" 2>&1 | tail -3

echo '=== lerobot ==='
.venv/bin/pip install lerobot 2>&1 | tail -6

echo '=== verify ==='
.venv/bin/python - <<'PY'
import torch, torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
print("lerobot datasets import OK")
PY
echo 'ALL DONE'