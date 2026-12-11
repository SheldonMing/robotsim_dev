"""xrobotoolkit_sdk 纯仿真替身（stub）。

原 SDK 用于 Pico VR 头显遥操作，属于硬件依赖。
纯仿真路径只会调用 init()（且可用 RobotController(init=False) 跳过），
不会真正读取设备数据。本模块保证 import 不报错；
任何试图读取真实设备数据的调用都会抛出明确的错误提示。

仅通过项目 venv 的 robosim_stubs.pth 注入搜索路径，不影响系统或其他项目。
"""

import numpy as np

_INITIALIZED = False


def init():
    """无硬件初始化：仅打标记，不做任何设备连接。"""
    global _INITIALIZED
    _INITIALIZED = True


def close():
    global _INITIALIZED
    _INITIALIZED = False


def is_initialized():
    return _INITIALIZED


def _no_hardware(*args, **kwargs):
    raise RuntimeError(
        "xrobotoolkit_sdk 当前为纯仿真 stub，未连接 Pico VR 设备。"
        "如需遥操作请安装官方 XRoboToolkit SDK 并连接头显。"
    )


# 遥操作路径用到的读数接口，全部指向明确的报错
get_body_joints_pose = _no_hardware
get_left_controller_pose = _no_hardware
get_right_controller_pose = _no_hardware
get_left_controller_axis = _no_hardware
get_right_controller_axis = _no_hardware
get_left_trigger = _no_hardware
get_right_trigger = _no_hardware
get_left_grip = _no_hardware
get_right_grip = _no_hardware
get_headset_pose = _no_hardware