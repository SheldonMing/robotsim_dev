"""遥操作公共工具：VR 位姿→控制指令（get_action）、坐标变换、节拍控制。

与 utils/xr_rel.py 的 get_action 同源，差异在夹爪：本版用"油门积分"——
trigger 按住持续闭合、grip 按住持续张开、都不按保持当前开度（积分记忆）。

────────────────────────────────────────────────────────────────────────
数据流（一次 get_action 做的事）
────────────────────────────────────────────────────────────────────────
    xrt.get_body_joints_pose()            # VR 全身骨架，每关节 7 维 [x,y,z,qx,qy,qz,qw]
        │
        ├─ spine3(腰) + right_hand ──► hand_relative_to_waist()   # 手在世界系 → 手在腰局部系
        │                                  │
        │                                  ├─ ×HAND_RELATIVE_POS_SCALE   # 位移放大，让人小动作驱动大幅面
        │                                  ├─ transform_right/left_hand_poses()  # 轴置换 + 左右镜像
        │                                  └─ quat_multiply(q, ±90°绕z)         # 对齐夹爪朝向约定
        │
        ├─ spine2 + 双脚 + 头 ──────► 底盘 x/y/yaw、腰高、腰 roll、头 pitch/roll
        │
        └─ trigger/grip ───────────► 夹爪开度积分（0~1）
                                        │
                                        ▼
                              26 维 action（按 qpos 排布，只填了 0/1/3/6/7/8/9 七个槽位）
                                        │
                                        ▼ 拼接成 24 维笛卡尔指令
                              control_action ──► IK→FK 回投影 ──► 返回
                                                                            │
                                                                            └─ control_origin（回投影前的原始映射，用于算 delta）

────────────────────────────────────────────────────────────────────────
坐标系约定（全文件通用，改之前务必先确认）
────────────────────────────────────────────────────────────────────────
* XR 世界系：**Y 轴向上**（腰高用 spine2[1] 减脚底 [1] 算，能印证这点），
  水平面是 X–Z 平面（底盘 x←spine2[2]，底盘 y←spine2[0]）。
* 四元数一律 **xyzw**（scipy 约定），与 ROS geometry_msgs 一致；
  数学书上的 wxyz 顺序在这里会静默出错、不报错。
* 角度单位：内部计算一律弧度；只有 R.as_euler(..., degrees=True) 出来的
  rpy_* 变量是"度"，所以后面能看到 "/ 180 * np.pi" 这种混用。
"""

from __future__ import annotations

import time
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R
import xrobotoolkit_sdk as xrt

# ===================== 可调参数 =====================
# 夹爪积分速率（每秒开度变化量）与 trigger 指数曲线系数（越大后段越灵敏）
GRIPPER_INTEGRAL_INC_RATE = 0.5  # per second
GRIPPER_INTEGRAL_DEC_RATE = 0.5  # per second
GRIPPER_TRIGGER_EXP_K = 3.0

# 手部相对腰部的平移量缩放（仅 xyz 位移，不影响四元数）
# 1.25 = 手在 VR 里移动 1 米，机器人末端目标移动 1.25 米。
# 调大 → 同样手部动作能覆盖更大工作空间（但精细度下降）；
# 调小 → 精细但容易够不着。只放位移，姿态保持 1:1，避免手转动被放大后失真。
HAND_RELATIVE_POS_SCALE = 1.25


def sleep_to_period(period_sec: float, start_time: float) -> None:
    """
    Sleep so that a control loop with given period keeps its timing.

    period_sec: target period (seconds), e.g. 0.03 for 30 ms.
    start_time: loop start time from time.perf_counter().

    中文说明：把"本圈已花的时间"从"目标周期"里扣掉，只补睡差额，
    这样主循环的实际频率≈设定频率，而不是"算多久就慢多久"。

    坑：如果单圈计算已经超过 period_sec，这里会**完全不睡**（不是负睡眠），
    循环会以机器算力上限跑，频率不再受控。如果观察到掉帧，
    应在外层统计超时次数，而不是靠这里兜。
    """
    elapsed = time.perf_counter() - start_time
    if elapsed < period_sec:
        time.sleep(period_sec - elapsed)


def hand_relative_to_waist(
    p_waist: np.ndarray,
    q_waist: np.ndarray,
    p_hand: np.ndarray,
    q_hand: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute hand pose in waist local frame.

    Args:
        p_waist: waist position (3,)                       # 腰部位置 [x,y,z]，米
        q_waist: waist quaternion (4,) in xyzw              # 腰部姿态 [qx,qy,qz,qw]
        p_hand: hand position (3,)                          # 手部（手腕）位置 [x,y,z]，米
        q_hand: hand quaternion (4,) in xyzw                # 手部姿态 [qx,qy,qz,qw]

    Returns:
        p_hand_rel: hand position in waist frame (3,)        # 手在腰局部系下的位置
        q_hand_rel: hand quaternion in waist frame (4,) in xyzw  # 手在腰局部系下的姿态
        t_b_a: full 4x4 transform from waist to hand        # 腰→手的 4x4 齐次变换

    数学：把两个位姿各自升成 4x4 齐次矩阵 T_waist、T_hand（都是"局部→世界"），
    再左乘逆，得到"腰→手"的相对变换：

        T_b_a = T_waist⁻¹ · T_hand

    这样做的**目的**：人走路/转身时腰整体在动，若直接用手的世界系坐标
    当机器人目标，机器人会被人自身的位移带偏。改用"腰局部系"当参照，
    人的整体平移被自动抵消，只剩"手相对身体的动作"——这才是想映射给机械臂的量。

    注意：
    * 两个输入必须是**同一帧**的。xrt.get_body_joints_pose() 一次返回全身，
      天然同步；若分别在不同时刻取，相对位姿会失真。
    * 输入向量是 7 维 [x,y,z,qx,qy,qz,qw]，调用处用 [:3]/[3:] 拆包。
    * R.from_quat 对全零四元数会抛 ValueError，所以调用处必须先做零兜底。
    """
    # 构造腰部的 4x4 齐次矩阵（旋转 3x3 + 平移 3x1，最后一行保持 [0,0,0,1]）
    p_b = np.eye(4)
    p_b[:3, :3] = R.from_quat(q_waist).as_matrix() 
    p_b[:3, 3] = p_waist

    # 构造手部的 4x4 齐次矩阵
    p_a = np.eye(4)
    p_a[:3, :3] = R.from_quat(q_hand).as_matrix()
    p_a[:3, 3] = p_hand

    # 相对变换：世界→腰 乘 手→世界，等价于把手的位姿"搬到腰部坐标系里描述"
    # 性能提示：刚体变换的逆 = 转置，np.linalg.inv 在这里是杀鸡用牛刀，
    # 但两者结果等价，改动前请先确认没有数值病态输入。
    t_b_a = np.linalg.inv(p_b) @ p_a

    # 从 4x4 里拆回"位置 3 维 + 四元数 4 维"（as_quat 输出 xyzw，与输入格式统一）
    q_hand_rel = R.from_matrix(t_b_a[:3, :3]).as_quat()
    p_hand_rel = t_b_a[:3, 3]

    return p_hand_rel, q_hand_rel, t_b_a


def transform_right_hand_poses(
    right_hand_diff_rot: np.ndarray,
    original_quat: np.ndarray,
    quat_format: str = "xyzw",
) -> np.ndarray:
    """
    Coordinate transform for right hand pose.

    Applies axis permutation (X→Y, Y→Z, Z→X) to both translation and rotation.

    中文说明：把"人手的坐标系"掰到"机器人手腕坐标系"的约定上，
    用相似变换 R_target = P · R_source · Pᵀ 完成。P 是一个置换矩阵，
    左右手各一套（右手纯循环置换，左手在 x 上多一个负号做镜像）。

    Args:
        right_hand_diff_rot: 手相对腰的位移 (3,)，即 [x, y, z]
        original_quat:       手相对腰的姿态四元数 (4,)，格式由 quat_format 指定
        quat_format:         "xyzw"（默认，scipy/ROS）或 "wxyz"（数学教材）

    Returns:
        (7,) = [x', y', z', qx', qy', qz', qw']，位置 3 维 + 四元数 4 维**按通道拼接**
        （注意：不是位姿矩阵，只是"摊平的一维数组"）

    注意：这个函数返回的位置部分 [0:3] 在 get_action 里其实**没被使用**——
    调用处只用 [3:] 的四元数，位置由调用处手写同样的置换算出来。
    改这里的位置逻辑不会影响 get_action 的行为（左手还额外有镜像差异，见下）。
    """
    x1, y1, z1 = right_hand_diff_rot

    # 位置做循环置换 X→Y、Y→Z、Z→X，等价于 P 左乘该列向量：
    #   [x', y', z'] = [y1, z1, x1]
    target_xyz = np.array(
        [
            y1,
            z1,
            x1,
        ],
        dtype=float,
    )

    # 统一转成 xyzw：无论外部传哪种顺序，内部只用一种，避免后面 R.from_quat 静默错
    if quat_format == "xyzw":
        x_q, y_q, z_q, w_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format must be 'xyzw' or 'wxyz'")

    rot_source = R.from_quat(quat_xyzw)
    r_source = rot_source.as_matrix()

    # 右手置换矩阵：绕 (1,1,1) 方向的循环置换，det(P)=+1（是纯旋转，无镜像）
    p = np.array(
        [
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0],
        ]
    )

    # 相似变换：改变"描述的基"，不改变旋转本身的物理效果
    # 两个 det=+1 的矩阵夹乘，结果仍是正交阵，不会出现反射
    r_target = p @ r_source @ p.T

    rot_target = R.from_matrix(r_target)
    quat_target_xyzw = rot_target.as_quat()

    # 按调用方要的格式还回去（xyzw 原样；wxyz 需要重排）
    if quat_format == "xyzw":
        target_quat = np.array(
            [
                quat_target_xyzw[0],
                quat_target_xyzw[1],
                quat_target_xyzw[2],
                quat_target_xyzw[3],
            ]
        )
    else:
        target_quat = quat_target_xyzw

    # 归一化：矩阵↔四元数往返会引入 ~1e-16 量级的误差，
    # 下游 IK 用四元数构造旋转矩阵，非单位四元数会造成尺度漂移
    target_quat = target_quat / np.linalg.norm(target_quat)

    # 拼成 (7,)：前 3 位置、后 4 姿态
    right_hand_poses = np.concatenate([target_xyz, target_quat])
    return right_hand_poses


def transform_left_hand_poses(
    right_hand_diff_rot: np.ndarray,
    original_quat: np.ndarray,
    quat_format: str = "xyzw",
) -> np.ndarray:
    """
    Coordinate transform for left hand pose.

    Applies axis permutation and mirroring to both translation and rotation.

    中文说明：与 transform_right_hand_poses 唯一的差别在置换矩阵 P——
    左手是镜像的，所以 P 的 x 方向取负：[[0,-1,0],[0,0,1],[-1,0,0]]。
    该矩阵 det = +1，仍是**纯旋转**（不是反射），所以 R_target = P·R·Pᵀ
    依旧得到合法旋转矩阵；这一点很关键，若误写成 det=-1 的镜像矩阵，
    得到的 R_target 就不再是旋转，转四元数时数值会乱。

    注意（易踩）：
    1. 形参名 right_hand_diff_rot 是复制粘贴遗留，实际传的是**左手**位移。
    2. 这里算出的 target_xyz = [y1, z1, x1] **没有镜像**，而 get_action 里
       左手实际用的是 [-y1, z1, -x1]。也就是说：左边镜像只发生在调用处，
       本函数返回的位置分量与真实使用值不一致。若要复用本函数的 [0:3]，
       必须先补上镜像，否则左右手位置会错。
    """
    x1, y1, z1 = right_hand_diff_rot

    # 位置部分：与右手相同的循环置换（镜像差异见下方 docstring 的"注意 2"）
    target_xyz = np.array(
        [
            y1,
            z1,
            x1,
        ],
        dtype=float,
    )

    # 格式归一（同右手）
    if quat_format == "xyzw":
        x_q, y_q, z_q, w_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    elif quat_format == "wxyz":
        w_q, x_q, y_q, z_q = original_quat
        quat_xyzw = np.array([x_q, y_q, z_q, w_q])
    else:
        raise ValueError("quat_format must be 'xyzw' or 'wxyz'")

    rot_source = R.from_quat(quat_xyzw)
    r_source = rot_source.as_matrix()

    # 左手置换矩阵：相比右手把 x 列取负，实现"关于矢状面镜像"的等效朝向
    # det(P) = 0*(0*0-1*0) - (-1)*(0*0-1*(-1)) + 0 = +1  → 仍是旋转
    p = np.array(
        [
            [0, -1, 0],
            [0, 0, 1],
            [-1, 0, 0],
        ]
    )

    r_target = p @ r_source @ p.T

    rot_target = R.from_matrix(r_target)
    quat_target_xyzw = rot_target.as_quat()

    if quat_format == "xyzw":
        target_quat = np.array(
            [
                quat_target_xyzw[0],
                quat_target_xyzw[1],
                quat_target_xyzw[2],
                quat_target_xyzw[3],
            ]
        )
    else:
        target_quat = quat_target_xyzw

    target_quat = target_quat / np.linalg.norm(target_quat)

    # 变量名叫 right_hand_poses 是复制粘贴遗留，实际是左手结果
    right_hand_poses = np.concatenate([target_xyz, target_quat])
    return right_hand_poses


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Quaternion multiplication q1 * q2.

    Both quaternions are in [x, y, z, w] format.

    中文说明：Hamilton 乘积，用来**复合两次旋转**。语义是"先做 q2，再做 q1"
    （右乘先作用），与矩阵乘法 A@B 的次序一致。

    在本文件的用途：给手部姿态叠加一个固定的 ±90° 绕 Z 轴偏置，
    把 XR 坐标系下的手朝向掰到机器人手腕坐标系的约定方向。
    代入 [0,0,±0.707,0.707] 可反解出 θ = 2·arccos(0.707) = 90°，轴为 ±Z。

    注意：
    * 返回 dtype=float32，而文件其余部分是 float64。混用会让后续 IK 输入
      悄悄降精度（通常可忽略，但做长链迭代时建议统一成 float64）。
    * 手写乘法比 scipy 的 (R1*R2) 快，但符号容易打错；改动时务必用
      R.from_quat(q1)*R.from_quat(q2) 做交叉验证。
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    # 标量部分：w = w1w2 - v1·v2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    # 矢量部分：v = w1·v2 + w2·v1 + v1×v2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.array([x, y, z, w], dtype=np.float32)


def get_action(kinematics) -> tuple[np.ndarray, np.ndarray]:
    """Compute control action and origin from XR body poses.

    读 VR 全身位姿 → 手相对腰部解算 + 轴置换 → 腰/头角度提取 → 24 维控制向量；
    返回 (IK→FK 回投影后的可达指令, 原始映射指令)。

    Args:
        kinematics: 具备 inverse_kinematics_from_xyz_wxyz / forward_kinematics_xyz_quat
                    两个方法的求解器（见 IK/mink_IK.py 的 MinkIKKinematics）

    Returns:
        control_action (24,): 已做 IK→FK 回投影的指令，可直接下发给机器人
        control_origin (24,): 回投影之前的原始映射值，用于计算 delta / 记录真值

    ── 返回向量 24 维的字段含义（由末尾 np.concatenate 的拼接顺序决定）──
        [0]      底盘 x        ← action[0] = spine2[2]
        [1]      底盘 y        ← action[1] = spine2[0]
        [2]      0（未赋值）    ← action[2]
        [3]      底盘 yaw      ← action[3] = 由脊柱前向轴算出的 pitch
        [4]      腰高增量      ← action[6] = waist_height - 0.6
        [5]      腰横滚 -roll  ← action[7]
        [6]      头部俯仰增量  ← action[8] = rpy_head[1] - rpy_spine3[1]
        [7]      头部横滚增量  ← action[9] = waist_ang - rpy_head[0]
        [8:15]   右手 [x,y,z,qw,qx,qy,qz]
        [15]     右夹爪 0~1
        [16:23]  左手 [x,y,z,qw,qx,qy,qz]
        [23]     左夹爪 0~1
    ⚠ 注意 [4]/[5] 和 [6]/[7] 的顺序：拼接时是 action[6:8] 在前、action[8:10] 在后，
      所以 24 维里"腰在前、头在后"，与 26 维 action 里的下标顺序相反，极易看错。
    （[0]/[1]/[3] 与 tests/draw_xy.py:28-30 的用法一致；
      [8:11]/[11:15]/[15]/[16:19]/[19:23]/[23] 与 test_real/collision.py 的取值一致。
      另注：teleop.py 对 control[6]/control[7] 做了 ±45° 限幅并注释为"腰部两关节"，
      但按本函数的拼接顺序这两槽实际是**头部** pitch/roll，该注释与实现不符，
      改动限幅逻辑前请先在真机上确认。) 

    ── 上游 @staticmethod 的注意点：状态存在"函数属性"上 ──
    get_action 用函数属性（_right_gripper_integral 等）保存跨帧状态，
    等价于 C 里的 static 变量。副作用：
      * 非线程安全（当前 teleop.py 每轮只提交一个 get_action 任务，暂不冲突）；
      * 不会随循环重启而复位，重新开始遥操时会沿用上次的夹爪开度和时间戳
        （dt 被 clip 到 0.2s，所以不会暴跳，但开度会突然"记住"旧值）。
    """
    # ---------- 跨帧积分状态（函数静态变量），只在第一次调用时初始化 ----------
    if not hasattr(get_action, "_right_gripper_integral"):
        get_action._right_gripper_integral = 0.0
        get_action._left_gripper_integral = 0.0
        get_action._last_ts = time.perf_counter()

    # ---------- 1. 拉取 VR 全身数据 ----------
    # 下面 4 个（速度/加速度/时间戳）当前**未被使用**，保留是为后续滤波/风险检测留接口，
    # 每帧都调 SDK 有极小开销，若在意可在不需要时删掉。
    poses = xrt.get_body_joints_pose()
    body_velocities = xrt.get_body_joints_velocity()
    body_accelerations = xrt.get_body_joints_acceleration()
    imu_timestamps = xrt.get_body_joints_timestamp()
    body_timestamp = xrt.get_body_timestamp_ns()

    # 全身关节索引：6/9=脊柱，10/11=双脚，15=头，22/23=左右手
    # 每个元素是 7 维 [x, y, z, qx, qy, qz, qw]；此处 np.array 复制一份，
    # 因为后面要原地改写（修正无效四元数），避免污染 SDK 返回的对象
    spine2 = np.array(poses[6])   # 腰下部：提供底盘位置/朝向、腰高基准
    spine3 = np.array(poses[9])   # 腰上部：作为手部相对位姿的参考系（更贴近手臂根）
    left_foot = np.array(poses[10])
    right_foot = np.array(poses[11])
    head = np.array(poses[15])
    left_hand = np.array(poses[22])  # [x,y,z,qx,qy,qz,qw]
    right_hand = np.array(poses[23])  # [x,y,z,qx,qy,qz,qw]

    # 修正无效四元数：设备掉跟踪时 SDK 常返回全 0，直接喂给 R.from_quat 会抛
    # ValueError("Found zero norm quaternions")。这里用单位四元数 [0,0,0,1]
    # （xyzw，表示"不旋转"）兜底，保证本帧还能出数。
    # 代价：掉跟踪的那一帧姿态会跳变为"零姿态"，若需平滑应在上层做丢帧/保持。
    if np.all(right_hand[3:] == 0):
        right_hand[3:] = [0, 0, 0, 1]
    if np.all(left_hand[3:] == 0):
        left_hand[3:] = [0, 0, 0, 1]
    if np.all(spine3[3:] == 0):
        spine3[3:] = [0, 0, 0, 1]
    if np.all(spine2[3:] == 0):
        spine2[3:] = [0, 0, 0, 1]
    if np.all(head[3:] == 0):
        head[3:] = [0, 0, 0, 1]

    # ---------- 2. 右手：相对腰部位姿 → 位移放大 → 轴置换 → 绕 z 轴 -90° 对齐夹爪朝向 ----------
    # 2.1 手在世界系的位置 → 手在"腰(spine3)局部系"的位置。用 spine3 不用 spine2：
    #     spine3 更靠近肩部，人手绕身体转动时相对量更小，映射更线性。
    right_hand_diff_rot, right_hand_diff_quat, _ = hand_relative_to_waist(
        spine3[:3], spine3[3:], right_hand[:3], right_hand[3:]
    )
    # 2.2 位移放大（只放位置，姿态保持 1:1）
    right_hand_diff_rot = right_hand_diff_rot * HAND_RELATIVE_POS_SCALE
    # 2.3 轴置换：把人手坐标系的轴掰到机器人手腕的约定（只取返回的四元数部分）
    right_hand_transformed_poses = transform_right_hand_poses(
        right_hand_diff_rot, right_hand_diff_quat, quat_format="xyzw"
    )
    # 2.4 叠加固定偏置：绕 Z 轴 -90°。[0,0,-0.707,0.707] 为 xyzw，
    #     w=0.707 → θ=90°，虚部 -z → 轴为 -Z。右乘=在该姿态的局部系里再转。
    right_hand_diff_quat = quat_multiply(
        right_hand_transformed_poses[3:], np.array([0, 0, -0.707, 0.707])
    )

    # 2.5 组装成 [x, y, z, qw, qx, qy, qz]
    #     注意这里位置又做了一次 [1],[2],[0] 腾挪——与 transform_right_hand_poses
    #     内部的 [y1,z1,x1] 完全等价，所以结果一致（那份返回值的位置被丢弃了）。
    #     四元数则从 xyzw 重排成 **wxyz**，这是机器人接口的约定，别改。
    right_hand_poses = np.array(
        [
            right_hand_diff_rot[1],   # x' ← 原 y
            right_hand_diff_rot[2],   # y' ← 原 z
            right_hand_diff_rot[0],   # z' ← 原 x
            right_hand_diff_quat[3],  # w
            right_hand_diff_quat[0],  # x
            right_hand_diff_quat[1],  # y
            right_hand_diff_quat[2],  # z
        ],
        dtype=float,
    )

    # ---------- 3. 左手：同右手，轴置换带镜像，夹爪朝向 +90° ----------
    left_hand_diff_rot, left_hand_diff_quat, _ = hand_relative_to_waist(
        spine3[:3], spine3[3:], left_hand[:3], left_hand[3:]
    )
    left_hand_diff_rot = left_hand_diff_rot * HAND_RELATIVE_POS_SCALE
    # 左手置换矩阵含 x 取负，实现镜像（det 仍为 +1，是旋转不是反射）
    left_hand_transformed_poses = transform_left_hand_poses(
        left_hand_diff_rot, left_hand_diff_quat, quat_format="xyzw"
    )
    # 偏置换成 +90°（[0,0,+0.707,0.707]），与右手镜像对称
    left_hand_diff_quat = quat_multiply(
        left_hand_transformed_poses[3:], np.array([0, 0, 0.707, 0.707])
    )

    # 组装 [x, y, z, qw, qx, qy, qz]
    # 与右手的关键差异：位置和姿态的 x、z 都取负 → 左右镜像。
    # 注意这个镜像发生在**此处**，不在 transform_left_hand_poses 里（那里漏了）。
    left_hand_poses = np.array(
        [
            -left_hand_diff_rot[1],   # x' ← -原 y
            left_hand_diff_rot[2],    # y' ←  原 z
            -left_hand_diff_rot[0],   # z' ← -原 x
            left_hand_diff_quat[3],   # w
            left_hand_diff_quat[0],   # x
            left_hand_diff_quat[1],   # y
            left_hand_diff_quat[2],   # z
        ],
        dtype=float,
    )

    # ---------- 4. 夹爪积分：dt 限幅防卡顿后跳变 ----------
    now_ts = time.perf_counter()
    dt = now_ts - get_action._last_ts
    get_action._last_ts = now_ts
    # 限幅到 [0, 0.2]：若主循环卡了 2 秒，dt=2 会让开度瞬间冲满，
    # 夹爪"啪"一下合上可能夹坏东西；0.2s 是单帧最大允许积分量。
    dt = float(np.clip(dt, 0.0, 0.2))

    # trigger/grip 原始量，clip 到 [0,1] 防止驱动给出越界值
    right_trigger = float(np.clip(xrt.get_right_trigger(), 0.0, 1.0))
    left_trigger = float(np.clip(xrt.get_left_trigger(), 0.0, 1.0))
    right_grip_pressed = float(np.clip(xrt.get_right_grip(), 0.0, 1.0))
    left_grip_pressed = float(np.clip(xrt.get_left_grip(), 0.0, 1.0))

    # trigger 指数曲线：前段迟钝、后段灵敏，便于精细控制闭合速度
    # 归一化形式 f(t) = (e^{k·t} - 1) / (e^k - 1)，保证 f(0)=0、f(1)=1。
    # 因为分母是常数，整体曲线凸（k>0），轻按时变化慢、重按时变化快。
    exp_den = np.exp(GRIPPER_TRIGGER_EXP_K) - 1.0
    right_trigger_nl = float(
        (np.exp(GRIPPER_TRIGGER_EXP_K * right_trigger) - 1.0) / exp_den
    )
    left_trigger_nl = float(
        (np.exp(GRIPPER_TRIGGER_EXP_K * left_trigger) - 1.0) / exp_den
    )

    # 开度积分：trigger 加速闭合、grip 加速张开，限幅 [0,1] 并回写实现保持
    # 增量式（速度型）控制：不按 = 增量为 0 = 保持当前开度，这就是"积分记忆"。
    # 注意此处实际用的是 **原始 trigger**（未过指数曲线），right_trigger_nl /
    # left_trigger_nl 算完却没被使用——若想让曲线生效，把下面两行换成 *_nl 即可。
    get_action._right_gripper_integral += (
        GRIPPER_INTEGRAL_INC_RATE * right_trigger
        - GRIPPER_INTEGRAL_DEC_RATE * right_grip_pressed
    ) * dt
    get_action._left_gripper_integral += (
        GRIPPER_INTEGRAL_INC_RATE * left_trigger
        - GRIPPER_INTEGRAL_DEC_RATE * left_grip_pressed
    ) * dt

    # 先给指令量（限幅后），再把限幅结果**回写**进积分器：
    # 这样开度到 1 之后继续按住也不会在内部无限累加（防饱和/防解锁时的突变）
    right_gripper_cmd = float(
        np.clip(get_action._right_gripper_integral, 0.0, 1.0)
    )
    left_gripper_cmd = float(
        np.clip(get_action._left_gripper_integral, 0.0, 1.0)
    )
    get_action._right_gripper_integral = right_gripper_cmd
    get_action._left_gripper_integral = left_gripper_cmd

    # ---------- 5. 腰部高度与姿态 ----------
    # 5.1 腰高 = 脊柱2高度 - 脚底高度。
    #     用双脚的较小值当"地面"，人抬一只脚时腰高不会突然虚增（保持最贴地那只脚为基准）。
    #     索引 [1] 当高度，印证 XR 世界系是 Y 轴向上。
    floor = np.min([left_foot[1], right_foot[1]])
    waist_height = spine2[1] - floor

    # 5.2 取 spine2 的旋转矩阵，按列理解为"局部三轴在世界系下的朝向"：
    #     r_mat[:,0]=局部X(前向)，[:,1]=局部Y，[:,2]=局部Z
    r_mat = R.from_quat(
        [spine2[3], spine2[4], spine2[5], spine2[6]]
    ).as_matrix()
    right = r_mat[:, 1]
    # 5.3 横滚：取第 2 列(Y 轴)的倾斜程度。atan2(垂直分量, 水平投影长度)，
    #     直立时为 0，向一侧倒为正/负。用 norm([0,1]) 而不是单轴，避免另一轴变化干扰。
    roll = np.arctan2(right[2], np.linalg.norm(right[[0, 1]]))
    # 5.4 同一姿态的欧拉角（xyz 顺序，**单位是度**）
    rpy_spine2 = R.from_quat(
        [spine2[3], spine2[4], spine2[5], spine2[6]]
    ).as_euler("xyz", degrees=True)
    waist_ang = rpy_spine2[0]   # spine2 的横滚角（度），供头部相对量做参考

    # 5.5 前向轴的仰角：elevation = atan2(垂直分量, 水平投影)。
    #     这里垂直分量取的是 -z、水平投影取 norm([x,y])，说明该轴所在的
    #     局部坐标约定与"Y 向上"不同（局部 Z 指向上方）。
    #     ⚠ 这处与 waist_height 用的 Y-up 不是同一套直觉，改动前请先用实测位姿验证，
    #       不要凭公式反推"应该是 y"。
    forward = r_mat[:, 0]
    x, y, z = forward[0], forward[1], forward[2]

    elevation = np.arctan2(-z, np.linalg.norm([x, y]))
    # 5.6 补 180°：atan2 的值域只有 (-180°, 180°]，前向轴指到后方时 elevation
    #     会折返。按 x 的符号切换，把范围补成整圈，实现"朝向连续、可转一整圈"
    if x >= 0:
        pitch = elevation
    else:
        pitch = np.pi - elevation
    # 5.7 归一到 (-π, π]，避免上面切换产生 2π 的整数倍跳变（下游做 delta 时会炸）
    pitch = np.mod(pitch + np.pi, 2 * np.pi) - np.pi

    # ---------- 6. 组装 26 维原始 action ----------
    # 这个 26 维向量的**下标排布与机器人 qpos 一致**：
    #   [0:4]  底盘 x/y/z/yaw      [4:6] 躯干
    #   [6:8]  腰部两关节
    #   [8:10] 头部两关节
    #   [10:16] 左臂 6 关节  [16:18] 左夹爪
    #   [18:24] 右臂 6 关节  [24:26] 右夹爪
    # 本函数只填腰/头这几段；[10:16]、[18:24]（关节角）保持 0 不填，
    # 因为笛卡尔模式下手臂目标走的是下面 24 维向量的 [8:15]/[16:23]。
    # ⚠ 这里的 action[4]、action[16]/[17]/[24]/[25] 虽然赋了值，但**从未被读取**——
    #   末尾拼接只取 [0:4]、[6:8]、[8:10]，夹爪也直接用 cmd 浮点量，
    #   等同于死代码，别指望改它们能生效。
    action = np.zeros(26)
    action[3] = pitch              # 底盘 yaw：人转身 → 底盘转向
    action[0] = spine2[2]          # 底盘 x ← spine2 的 z 分量（水平面是 X–Z）
    action[1] = spine2[0]          # 底盘 y ← spine2 的 x 分量
    # 魔数：0.1 是固定常量，与躯干高度/姿态相关，当前未参与实际控制，
    # 属于遗留硬编码，改动机型时建议连同 teleop.py 里的同类常量一起清理。
    action[4] = 0.1
    # 腰高增量：0.6 是"标称腰高"的硬编码基准（米），减掉它得到相对量，
    # 使机器人从自己的标称姿态出发做增减，而不是直接被拉去绝对高度。
    # ⚠ 0.6 与实际机型人数值强相关，换人/换机器人都要重新标定。
    action[6] = waist_height - 0.6
    action[7] = -roll              # 取负：抵消左右手镜像带来的符号差
    # 夹爪：0.04 是最大行程（米）。开度 1 → 0（完全张开），开度 0 → -0.04（闭合）。
    # 用 -(1 - cmd) 而不是 cmd，是因为该夹爪电机的指令方向约定是"负=闭合"。
    # 下面 4 句写的是 26 维 qpos 布局里的左右夹爪两指；注意它们**不会被使用**，
    # 真正下发的是 24 维向量里的 right_gripper_cmd / left_gripper_cmd（0~1 开度）。
    action[24] = action[25] = -0.04 * (1 - right_gripper_cmd)   # 右夹爪两指（死写）
    action[16] = action[17] = -0.04 * (1 - left_gripper_cmd)    # 左夹爪两指（死写）

    # ---------- 7. 头部两关节：都取"相对躯干"的增量，而不是绝对姿态 ----------
    # 理由：人转头时若给绝对值，机器人头会跟着身体走而"甩"；取相对量则
    # 只在人主动转头时动，更符合遥操直觉。
    rpy_spine3 = R.from_quat(
        [spine3[3], spine3[4], spine3[5], spine3[6]]
    ).as_euler("xyz", degrees=True)
    rpy_head = R.from_quat(
        [head[3], head[4], head[5], head[6]]
    ).as_euler("xyz", degrees=True)
    # head_rx = 腰(spine2)横滚 - 头横滚；用 spine2 而非 spine3，是为了把腰的
    # 倾斜也一起扣掉，只留"头相对地面的绝对横滚"
    head_rx = waist_ang - rpy_head[0]
    # euler("xyz") → [0]=roll(x), [1]=pitch(y), [2]=yaw(z)
    # 所以 [8]=头部俯仰增量（度→弧度），[9]=头部横滚增量（度→弧度）
    action[8] = (rpy_head[1] - rpy_spine3[1]) / 180 * np.pi
    action[9] = head_rx / 180 * np.pi

    # ---------- 8. 从 26 维"qpos 排布"抽成 24 维"笛卡尔指令" ----------
    # 只取需要的段：底盘 4 维 + 腰 2 维 + 头 2 维 + 右臂 7 + 右爪 1 + 左臂 7 + 左爪 1 = 24
    # 这里跳过 action[2]、action[5]（未使用），也不带手臂关节角（那是另一套控制模式）。
    control_action = np.concatenate(
        [
            action[0:4],          # [0:4]   底盘 x / y / (空) / yaw
            action[6:8],          # [4:6]   腰高增量 / -roll
            action[8:10],         # [6:8]   头 pitch / 头 roll
            right_hand_poses,     # [8:15]  右手 位姿
            np.array([right_gripper_cmd]),   # [15]    右夹爪 0~1
            left_hand_poses,      # [16:23] 左手 位姿
            np.array([left_gripper_cmd]),    # [23]    左夹爪 0~1
        ],
        axis=0,
    )

    # 存一份"映射后的原始指令"：回投影会改写 control_action，
    # 而训练/评估需要"人真实给出的目标"，所以先复制留底。
    control_origin = control_action.copy()

    # ---------- 9. IK→FK 回投影：把不可达的手部目标夹到工作空间边界，保证指令可达 ----------
    # 原理：先对目标位姿求 IK 得关节角，再用 FK 把关节角正算回位姿。
    # 若目标在工作空间外，IK 会收敛到"最近的可达解"，FK 回算的位姿就是
    # 离目标最近、且机器人真能到达的那个点 —— 相当于把指令"投影"进可达集。
    # 这样做的好处：下发的永远是可达位姿，控制器不会因为追不到而抖或报错。
    rightcontrol = control_action[8:15]
    leftcontrol = control_action[16:23]
    # init_joints 用全零（而不是上一帧解）：好处是无状态、可复现；
    # 代价是同一目标可能落到不同 IK 分支，连续帧之间可能出现"手臂突然翻个面"。
    # 若观察到跳变，应改成传入上一帧的关节解做热启动。
    #
    # ⚠ 健壮性隐患：inverse_kinematics_from_xyz_wxyz 在不可解/超限时可能返回**空列表**，
    #   这里直接 [0] 会抛 IndexError。要稳的话应先判空再兜底（例如跳过回投影）。
    rightcontrol_angles = kinematics.inverse_kinematics_from_xyz_wxyz(
        rightcontrol[:3],
        rightcontrol[3:],
        init_joints=np.array([0, 0, 0, 0, 0, 0]),
    )[0]
    leftcontrol_angles = kinematics.inverse_kinematics_from_xyz_wxyz(
        leftcontrol[:3],
        leftcontrol[3:],
        init_joints=np.array([0, 0, 0, 0, 0, 0]),
    )[0]
    rightcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(
        rightcontrol_angles
    )
    leftcontrol_ikfk = kinematics.forward_kinematics_xyz_quat(
        leftcontrol_angles
    )
    # 用回投影结果覆盖原目标（位置+姿态一起换，否则位置可达而姿态不可达仍会抖）
    control_action[8:15] = rightcontrol_ikfk.tolist()
    control_action[16:23] = leftcontrol_ikfk.tolist()

    # control_action 已可达；control_origin 保留原始映射，供 delta 计算与数据记录
    return control_action, control_origin
