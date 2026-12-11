# robosim 纯仿真运行说明（WSL 副本专用）

本目录是 `D:\Study\vscode\robosim-dev` 的 WSL 副本，已完成无硬件纯仿真适配。

所有依赖装在项目内 `.venv`（Python 3.10 虚拟环境），**不影响系统 Python、ROS 及其他项目**。

## 快速运行



```
cd /home/shaw/Projects/robosim-dev

# 最小仿真闭环：3 个并行 MuJoCo 环境 + fake model，各跑 5 步
bash scripts/run_sim_demo.sh

# 环境自检（eaik / mujoco / EGL 渲染）
.venv/bin/python scripts/check_env.py

# 渲染一张机器人场景图到 outputs/
.venv/bin/python scripts/render_smoke.py
```

## 环境要点



* venv：`.venv`，Python 3.10.12（系统自带，未 apt 安装任何包）

* 关键包：mujoco 3.5.0 /mink 1.1.0 /eaik 1.2.2 /torch 2.10.0+cpu /lerobot 0.4.4

* torch 为 CPU 版（纯仿真够用）；以后要跑真模型推理可换 cu126 版：

  从 [https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/](https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/) 下载对应轮子安装

* 渲染后端：`MUJOCO_GL=egl`（WSL2 GPU 直通，已验证）

* VR SDK 替身：`stubs/xrobotoolkit_sdk.py`，通过 `.venv/.../site-packages/robosim_stubs.pth`

  注入，仅本 venv 生效；调用真实设备读数接口会明确报错

## 相对原代码的修改（均为纯仿真适配）



1. `utils/eaik_sdk.py`：恢复被注释的 `from eaik.IK_URDF import UrdfRobot`（eaik 是纯软件解析 IK 库）

2. `envs/env.py`：`target_control` 初始四元数置单位四元数（槽位 11、19），修复零范数崩溃

3. `envs/eval.py`：fake\_model 返回 torch tensor 且旋转增量为单位四元数

4. 新增 `stubs/`、`scripts/run_sim_demo.sh`、`scripts/check_env.py`、`scripts/render_smoke.py`、

   `scripts/install_batch2.sh`（依赖安装复现脚本，轮子缓存在 `.wheels/`）

## 已验证 / 未验证



* ✅ 3 并行环境 × 5 步：IK、抓取绑定、5 相机渲染、进程通信全链路，退出码 0

* ✅ EGL 离屏渲染出图（outputs/sim\_smoke\_ground\_cam.png）

* ⚠️ numpy 被 lerobot 升到 2.2.6（原 requirements 为 1.26.4），冒烟测试无兼容问题，

  跑数据处理脚本时若遇 numpy 2 不兼容再处理

* ❌ 数据回放（envs/env.py **main**）：需要真实 LeRobot 数据集，assets/test\_data 视频为占位空壳

* ❌ 真实 VLA 推理：本地无 checkpoint，可用 test\_real/mock\_model\_server.py 假模型替代

* ❌ 真机 / ROS / VR 遥操作：需硬件，stub 只保证不报错

## 隔离性说明



* 未改 `~/.bashrc`，未 apt 安装系统包，未动系统 pip / ROS

* 删除本项目环境只需删除 `.venv` 目录，零残留