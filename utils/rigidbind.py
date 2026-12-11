"""抓取刚性绑定：夹爪抓住物体后，用运动学跟随代替真实接触力，简化仿真抓取。"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def quat_mul(q1, q2):
    """四元数乘法（旋转复合），输入输出均为 xyzw 格式"""
    return (R.from_quat(q1) * R.from_quat(q2)).as_quat()


def quat_inv(q):
    """四元数求逆（反向旋转），xyzw 格式"""
    return R.from_quat(q).inv().as_quat()

def invert_pose(pos, quat):
    """返回反变换（旋转逆 + 平移逆）；输入 wxyz，输出 wxyz"""
    r = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
    inv_r = r.inv()
    inv_pos = -inv_r.apply(pos)  # 平移逆 = -R⁻¹·p
    inv_quat = inv_r.as_quat() # [x, y, z, w]
    return inv_pos, [inv_quat[3], inv_quat[0], inv_quat[1], inv_quat[2]] 

def compose_pose(posA, quatA, posB, quatB):
    """位姿复合：世界 = A @ B，即 p = R_A·p_B + p_A，R = R_A·R_B"""
    rA = R.from_quat([quatA[1], quatA[2], quatA[3], quatA[0]])
    rB = R.from_quat([quatB[1], quatB[2], quatB[3], quatB[0]])
    new_r = rA * rB
    new_pos = rA.apply(posB) + posA
    new_quat = new_r.as_quat() # [x,y,z,w]
    return new_pos, [new_quat[3], new_quat[0], new_quat[1], new_quat[2]]


class RigidBind:
    """
    将 B 绑定到 A：
    - 记录 A->B 的相对位姿
    - 每一帧用 A 的 qpos 驱动 B
    """

    def __init__(self, sim, A_addr, B_addr):
        """
        sim     : mujoco sim
        A_addr  : A 在 qpos 中的起始 index (xyzquat)
        B_addr  : B 在 qpos 中的起始 index (xyzquat)
        """
        self.sim = sim
        self.A = A_addr
        self.B = B_addr
        self.bound = False

    def bind(self):
        """在当前帧建立绑定：记录 夹爪(A)→物体(B) 的相对位姿，之后物体随夹爪运动"""
        qpos = self.sim.data.xpos

        # A = 夹爪 body（用 body id 查世界位姿）
        pA = self.sim.data.xpos[self.A].copy()
        qA = self.sim.data.xquat[self.A].copy()

        # pB = self.sim.data.xpos[self.B].copy()
        # qB = self.sim.data.xquat[self.B].copy()

        # B = 被操作物体（自由关节，位姿存在 qpos 前 7 维：xyz + wxyz）
        pB = self.sim.data.qpos[:3].copy()
        qB = self.sim.data.qpos[3:7].copy()

        # A->B 相对位姿 = A⁻¹ @ B
        inv_grip_pos, inv_grip_quat = invert_pose(pA, qA)
        self.rel_obj_pos, self.rel_obj_quat = compose_pose(inv_grip_pos, inv_grip_quat, pB, qB)

        self.bound = True

    def release(self):
        """解除绑定：清零物体速度，防止残留速度导致物体飞走"""
        self.sim.data.qvel[:7] = 0
        self.bound = False

    def step(self):
        """每一帧调用：物体世界位姿 = 夹爪当前位姿 @ 相对位姿，直接写回自由关节"""
        if not self.bound:
            return

        grip_pos = self.sim.data.xpos[self.A]
        grip_quat = self.sim.data.xquat[self.A]

        # 计算 B 的世界位姿
        new_obj_pos, new_obj_quat = compose_pose(grip_pos, grip_quat, self.rel_obj_pos, self.rel_obj_quat)
        # print(self.rel_obj_pos)
        # self.sim.data.qpos[:3] = grip_pos
        # self.sim.data.qpos[3:7] = grip_quat
        self.sim.data.qpos[:3] = new_obj_pos
        self.sim.data.qpos[3:7] = new_obj_quat
