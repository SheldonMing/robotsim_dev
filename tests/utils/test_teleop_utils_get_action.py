"""
集成测试：与 test_real/test_teleop_robot.py 一致地初始化 XR + Mink IK，
在循环中直接调用 utils.teleop_utils.get_action 读取真实动作数据。

无 XR / 无 xrobotoolkit_sdk 时自动 skip，不做 fake 桩。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

pytest.importorskip("xrobotoolkit_sdk")

from IK.mink_IK import MinkIKKinematics  # noqa: E402
from utils.teleop_utils import get_action  # noqa: E402

# 与 test_real/test_teleop_robot.py 保持一致
XML_PATH = "assets/arm_0128_mink/nscene.xml"
URDF_PATH = "assets/arm_0128_mink/narm.xml"
IK_PARAMS = {
    "position_cost": 0.5,
    "orientation_cost": 0.1,
    "lm_damping": 0.5,
    "base_link": "base_link",
    "ee_link": "link6",
    "ee_site": "attachment_site",
}


def _init_kinematics() -> MinkIKKinematics:
    return MinkIKKinematics(
        urdf_path=URDF_PATH,
        xml_path=XML_PATH,
        **IK_PARAMS,
    )


def _reset_get_action_statics() -> None:
    """清除 get_action 内跨帧积分状态，便于每次测试独立。"""
    for name in ("_right_gripper_integral", "_left_gripper_integral", "_last_ts"):
        if hasattr(get_action, name):
            delattr(get_action, name)


@pytest.fixture(scope="module")
def kinematics_module():
    return _init_kinematics()


@pytest.fixture(scope="module")
def xrt_session():
    import xrobotoolkit_sdk as xrt

    xrt.init()
    yield xrt


def test_get_action_loop_live(kinematics_module, xrt_session):
    """
    持续调用 get_action，使用真实 XR 与 Mink IK。
    次数由环境变量 TELEOP_GET_ACTION_LOOPS 控制（默认 50）。
    """
    n = int(os.environ.get("TELEOP_GET_ACTION_LOOPS", "50"))
    interval = float(os.environ.get("TELEOP_GET_ACTION_INTERVAL_SEC", "0"))
    _reset_get_action_statics()

    for _ in range(n):
        control, origin = get_action(kinematics_module)
        assert control.shape == (24,)
        assert origin.shape == (24,)
        assert np.isfinite(control).all()
        assert np.isfinite(origin).all()
        assert 0.0 <= control[14] <= 1.0
        assert 0.0 <= control[23] <= 1.0
        if interval > 0:
            time.sleep(interval)


if __name__ == "__main__":
    # 手动跑：python tests/utils/test_teleop_utils_get_action.py
    import xrobotoolkit_sdk as xrt

    xrt.init()
    kin = _init_kinematics()
    _reset_get_action_statics()
    loops = int(os.environ.get("TELEOP_GET_ACTION_LOOPS", "200"))
    interval = float(os.environ.get("TELEOP_GET_ACTION_INTERVAL_SEC", "0.05"))
    for i in range(loops):
        control, origin = get_action(kin)
        print(f"[{i}] control[:8]={np.round(control[:8], 4)}")
        if interval > 0:
            time.sleep(interval)
