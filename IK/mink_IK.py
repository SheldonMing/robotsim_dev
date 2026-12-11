"""
Mink IK 运动学求解器封装

基于 mink 库实现的运动学求解器，提供与 BaseKinematics 兼容的接口
"""
import os
from pathlib import Path
from typing import List, Optional, Tuple
from enum import Enum
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
from loguru import logger
import time
import csv
from datetime import datetime
import threading


try:
    import mujoco
    import mink
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False
    logger.warning("mujoco 或 mink 未安装，无法使用 MinkIKKinematics")

# 导入基类和注册表
try:
    import sys
    from .base_kinematics import BaseKinematics, KinematicsRegistry
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
    from pymbc.motion_control.kinematics.base_kinematics import BaseKinematics, KinematicsRegistry

logger.remove()

fmt = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{file.name}:{line}</cyan> - <level>{message}</level>"

# 终端
logger.add(sys.stderr, format=fmt, level="INFO")
class MinkIKKinematics(BaseKinematics):
    """
    封装 Mink IK 求解器的类，包含初始化和正逆解功能
    提供与 EAKinematics、TrackIKKinematics 相同的接口
    
    注意：mink 使用 MuJoCo XML 文件，而不是 URDF。
    如果提供 urdf_path，需要同时提供 xml_path 参数（kwargs）。
    """
    
    def __init__(
        self, 
        urdf_path: str = None,
        xml_path: str = None,
        base_link: str = "base_link",
        ee_link: str = "flange_link",
        ee_site: str = "attachment_site",
        solver: str = "daqp",
        pos_threshold: float = 1e-4,
        ori_threshold: float = 1e-4,
        max_iters: int = 5,
        position_cost: float = 0.5,
        orientation_cost: float = 0.1,
        lm_damping: float = 0.3,
        posture_cost: float = 0.01,
        damping: float = 1e-3,
        dt: float = 0.02,
        **kwargs
    ):
        """
        初始化 Mink IK 求解器
        
        Args:
            urdf_path: URDF文件路径（可选，用于加载关节限制）
            xml_path: MuJoCo XML文件路径（必需，mink需要MuJoCo模型）
            base_link: 基座link名称（保留接口兼容性，mink不需要）
            ee_link: 末端执行器link名称（保留接口兼容性）
            ee_site: 末端执行器site名称，默认"attachment_site"
            solver: IK求解器类型，默认"daqp"
            pos_threshold: 位置收敛阈值，默认1e-4
            ori_threshold: 方向收敛阈值，默认1e-4
            max_iters: 最大迭代次数，默认3
            position_cost: 位置代价权重，默认1.0
            orientation_cost: 方向代价权重，默认1.0
            lm_damping: LM阻尼参数，默认0.1
            posture_cost: 姿态代价权重，默认0.01
            damping: IK求解阻尼，默认1e-3
            dt: 积分时间步长，默认0.01
            **kwargs: 其他参数（保留接口兼容性）
        """
        if not MUJOCO_AVAILABLE:
            raise ImportError("mujoco 或 mink 未安装，无法使用 MinkIKKinematics")
        
        # 如果 urdf_path 为 None，传入空字符串（BaseKinematics 需要）
        super().__init__(urdf_path or "", **kwargs)
        
        # XML路径是必需的（可以通过 kwargs 传递）
        if xml_path is None:
            xml_path = kwargs.get("xml_path")
        if xml_path is None:
            raise ValueError("xml_path 参数是必需的，mink 需要 MuJoCo XML 文件。请通过 kwargs 传递 xml_path 参数。")
        
        # 将 Path 对象转换为字符串（MuJoCo 需要字符串路径）
        self.xml_path = str(xml_path)
        self.base_link = base_link
        self.ee_link = ee_link
        self.ee_site = ee_site
        self.solver = solver
        self.pos_threshold = pos_threshold
        self.ori_threshold = ori_threshold
        self.max_iters = max_iters
        self.position_cost =  0.5
        self.orientation_cost = 0.1
        self.lm_damping = 0.3
        self.posture_cost = posture_cost
        self.damping = damping
        self.dt = dt
        
        # 加载 MuJoCo 模型
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.mj_lock = threading.Lock()
        
        # 创建 mink Configuration
        self.configuration = mink.Configuration(self.model)
        
        # 创建 mink 任务
        self.end_effector_task = mink.FrameTask(
            frame_name=self.ee_site,
            frame_type="site",
            position_cost=self.position_cost,    
            orientation_cost=self.orientation_cost,
            lm_damping=self.lm_damping,
        )
        self.posture_task = mink.PostureTask(model=self.model, cost=0.01)
        self.tasks = {"eef": self.end_effector_task, "posture": self.posture_task}
        
        # 加载关节限制
        urdf_path_str = str(urdf_path) if urdf_path else None
        if urdf_path_str and os.path.exists(urdf_path_str):
            self.joint_limits = self._load_urdf(urdf_path_str)
        else:
            # 尝试从 MuJoCo model 获取关节限制
            self.joint_limits = self._load_joint_limits_from_model()
            if urdf_path_str:
                logger.warning(f"URDF文件不存在: {urdf_path_str}，使用模型中的关节限制")
        
        # 验证 site 是否存在
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.ee_site)
        if site_id < 0:
            available_sites = []
            for i in range(self.model.nsite):
                site_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, i)
                if site_name:
                    available_sites.append(site_name)
            raise ValueError(f"Site '{self.ee_site}' not found in model. Available sites: {available_sites}")
        
        logger.info(f"MinkIKKinematics initialized: xml_path={self.xml_path}, ee_site={self.ee_site}")
        logger.info(f"  nq={self.model.nq}, solver={solver}, max_iters={max_iters}")
    
    def _load_urdf(self, urdf_path: str) -> np.ndarray:
        """
        从 URDF 文件加载关节限制
        
        Args:
            urdf_path: URDF文件路径
            
        Returns:
            numpy.ndarray: 关节限制数组，shape=(num_joints, 2)，每行为 [lower, upper]
        """
        try:
            tree = ET.parse(urdf_path)
            root = tree.getroot()
            limit_nodes = root.findall(".//limit")
            joint_limits = []
            for limit_node in limit_nodes:
                lower = float(limit_node.get("lower"))
                upper = float(limit_node.get("upper"))
                joint_limits.append([lower, upper])
            return np.array(joint_limits)
        except Exception as e:
            logger.warning(f"从URDF加载关节限制失败: {e}，尝试从模型加载")
            return self._load_joint_limits_from_model()
    
    def _load_joint_limits_from_model(self) -> np.ndarray:
        """
        从 MuJoCo model 加载关节限制
        
        Returns:
            numpy.ndarray: 关节限制数组，shape=(num_joints, 2)，每行为 [lower, upper]
        """
        joint_limits = []
        # 遍历所有关节
        for i in range(self.model.njnt):
            # 检查关节是否有范围限制
            lower = self.model.jnt_range[i, 0]
            upper = self.model.jnt_range[i, 1]
            
            # 如果范围无效（lower >= upper），使用默认值
            if lower >= upper:
                lower = -np.pi
                upper = np.pi
            
            joint_limits.append([lower, upper])
        
        if len(joint_limits) == 0:
            logger.warning("无法从模型加载关节限制，使用默认值 [-π, π]")
            # 使用配置空间的维度
            nq = self.configuration.q.size
            joint_limits = [[-np.pi, np.pi]] * nq
        
        return np.array(joint_limits)
    
    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """
        正运动学求解
        
        Args:
            joints: 关节角度列表或数组，单位：弧度
            
        Returns:
            numpy.ndarray: 4x4齐次变换矩阵，表示末端执行器位姿
        """
        # 更新配置和data
        joints_array = np.asarray(joints)
        if joints_array.size != self.configuration.q.size:
            raise ValueError(f"关节数不匹配: 期望 {self.configuration.q.size}，得到 {joints_array.size}")

        with self.mj_lock:
            # 更新 configuration
            self.configuration.update(joints_array)

            # 更新 data.qpos 并执行前向运动学
            nq = min(len(joints_array), len(self.data.qpos))
            self.data.qpos[:nq] = joints_array[:nq]
            mujoco.mj_forward(self.model, self.data)

            # 获取末端执行器site的位姿
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.ee_site)
            if site_id < 0:
                raise ValueError(f"Site '{self.ee_site}' not found")

            # 获取site的位置和旋转矩阵
            site_pos = self.data.site_xpos[site_id].copy()
            site_xmat = self.data.site_xmat[site_id].reshape(3, 3).copy()
        
        # 构建齐次变换矩阵
        matrix = np.eye(4)
        matrix[:3, 3] = site_pos
        matrix[:3, :3] = site_xmat
        
        return matrix

    def forward_kinematics_xyz_quat(self, joints: np.ndarray) -> np.ndarray:
        """正运动学便捷版：返回 [x,y,z,qw,qx,qy,qz]（7 维），先 resetData 防状态污染"""
        joints_array = np.asarray(joints, dtype=np.float64)

        if joints_array.size != self.configuration.q.size:
            raise ValueError(
                f"关节数不匹配: 期望 {self.configuration.q.size}，得到 {joints_array.size}"
            )

        with self.mj_lock:

            # 建议防污染
            mujoco.mj_resetData(self.model, self.data)

            self.configuration.update(joints_array)

            nq = min(len(joints_array), len(self.data.qpos))
            self.data.qpos[:nq] = joints_array[:nq]

            mujoco.mj_forward(self.model, self.data)

            site_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SITE,
                self.ee_site
            )

            if site_id < 0:
                raise ValueError(f"Site '{self.ee_site}' not found")

            # 🔒 读取也必须在锁内
            xyz = self.data.site_xpos[site_id].copy()
            site_xmat = self.data.site_xmat[site_id].reshape(3, 3).copy()

        # 🔓 锁外做 scipy 转换（安全）
        quat_xyzw = R.from_matrix(site_xmat).as_quat()
        quat_wxyz = np.array([
            quat_xyzw[3],
            quat_xyzw[0],
            quat_xyzw[1],
            quat_xyzw[2]
        ])

        return np.concatenate([xyz, quat_wxyz])

    def inverse_kinematics(
        self,
        flange_ee_matrix: np.ndarray,
        filter_limits: bool = True,
        filter_ls: bool = True,
        debug: bool = False,
        init_joints: Optional[np.ndarray] = None,
        dt: Optional[float] = None
    ) -> List[np.ndarray]:
        """
        逆运动学求解

        Args:
            flange_ee_matrix: 4x4齐次变换矩阵，表示目标末端执行器位姿
            filter_limits: 是否过滤超出关节限制的解，默认True
            filter_ls: 是否过滤非解析解（mink不支持此参数，保留接口兼容性），默认True
            debug: 是否打印调试信息
            init_joints: 初始关节角度（可选），用于IK求解的初始值
            dt: 积分时间步长（可选），如果为None则使用self.dt（与arm_panda.py对齐）

        Returns:
            list: 逆解列表，每个解是一个关节角度数组（mink通常返回一个解）
        """
        # --- 参数与输入检查 ---
        T = np.asarray(flange_ee_matrix)
        if T.shape != (4, 4):
            raise ValueError(f"flange_ee_matrix 形状必须为 (4,4)，实际为 {T.shape}")

        with self.mj_lock:
            # 如果有初始关节值，更新配置
            if init_joints is not None:
                init_joints_array = np.asarray(init_joints).reshape(-1)
                if init_joints_array.size == self.configuration.q.size:
                    self.configuration.update(init_joints_array)
                else:
                    logger.warning(
                        f"初始关节数不匹配，使用当前配置: 期望 {self.configuration.q.size}，得到 {init_joints_array.size}"
                    )

            # posture task 目标应与当前 configuration 一致（参考正确代码）
            try:
                self.posture_task.set_target_from_configuration(self.configuration)
            except Exception as e:
                # posture 失败不应阻断 IK
                if debug:
                    logger.warning(f"posture_task.set_target_from_configuration failed: {e}")

            # --- 从齐次矩阵提取目标位姿（pos + quat_wxyz）---
            target_pos = T[:3, 3].copy()
            target_rot = T[:3, :3].copy()

            rotation = R.from_matrix(target_rot)
            quat_xyzw = rotation.as_quat()  # [x, y, z, w]
            quat_wxyz = np.array(
                [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64
            )

            # --- 优先使用 mocap 构造 target_se3（与正确代码一致），否则兜底手动构造 ---
            mocap_name = "target"
            mocap_id: Optional[int] = None

            # 检测模型里是否存在名为 mocap_name 的 body 且具备有效 mocapid
            try:
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, mocap_name)
                if body_id >= 0:
                    body = self.model.body(mocap_name)
                    mocapid_raw = body.mocapid

                    # 关键修复：兼容 0-d 标量/数组 两种形态，避免 [0] 触发 “0-dimensional” 报错
                    if isinstance(mocapid_raw, np.ndarray):
                        mocap_id_candidate = (
                            int(mocapid_raw.flat[0]) if mocapid_raw.size > 0 else -1
                        )
                    else:
                        mocap_id_candidate = int(mocapid_raw)

                    if mocap_id_candidate >= 0:
                        mocap_id = mocap_id_candidate
            except Exception as e:
                if debug:
                    logger.debug(f"mocap detect failed: {e}")

            if mocap_id is not None:
                # 设置 mocap 目标并 forward，再用 from_mocap_name 得到 SE3
                try:
                    self.data.mocap_pos[mocap_id] = target_pos
                    self.data.mocap_quat[mocap_id] = quat_wxyz
                    mujoco.mj_forward(self.model, self.data)

                    target_se3 = mink.SE3.from_mocap_name(self.model, self.data, mocap_name)
                except Exception as e:
                    # mocap 流程失败则兜底手动构造
                    if debug:
                        logger.warning(f"mocap path failed, fallback to direct SE3: {e}")
                    # SE3构造函数需要 wxyz_xyz 格式的数组（7个元素：4个四元数 + 3个位置）
                    wxyz_xyz = np.concatenate([quat_wxyz, target_pos]).astype(np.float64)
                    target_se3 = mink.SE3(wxyz_xyz)
            else:
                # 没有 mocap body 则直接构造 SE3
                # SE3构造函数需要 wxyz_xyz 格式的数组（7个元素：4个四元数 + 3个位置）
                wxyz_xyz = np.concatenate([quat_wxyz, target_pos]).astype(np.float64)
                target_se3 = mink.SE3(wxyz_xyz)

            # 设置任务目标
            self.end_effector_task.set_target(target_se3)

            # 执行 IK 收敛（使用self.dt作为默认时间步长，与arm_panda.py对齐）
            converged, elapsed_time, iterations, joint_values = self._converge_ik(dt=self.dt)

        if debug:
            logger.info(f"IK求解: converged={converged}, time={elapsed_time*1000:.2f}ms, iterations={iterations}")
            if not converged:
                err = self.end_effector_task.compute_error(self.configuration)
                pos_err = float(np.linalg.norm(err[:3]))
                ori_err = float(np.linalg.norm(err[3:]))
                logger.warning(f"IK未收敛: pos_error={pos_err:.6f}, ori_error={ori_err:.6f}")

        # 验证关节限制
        if filter_limits and self.joint_limits is not None:
            if not self._check_joint_limits(joint_values):
                if debug:
                    logger.warning(f"IK解超出关节限制: {joint_values}")
                return []

        # mink 通常只返回一个解
        return [joint_values.copy()]
    
    def inverse_kinematics_from_xyz_wxyz(self, xyz, wxyz, filter_limits=True, filter_ls=True, 
                          debug=False, init_joints: Optional[np.ndarray] = None, dt: Optional[float] = None):
        """
        逆运动学求解
        
        Args:
            xyz: 位置 [x, y, z]
            wxyz: 四元数 [w, x, y, z]
            filter_limits: 是否过滤超出关节限制的解，默认True
            filter_ls: 是否过滤非解析解（least squares解），默认True
            debug: 是否打印调试信息
            init_joints: 初始关节角度（可选，mink IK不支持此参数，保留接口兼容性）
            
        Returns:
            list: 所有满足条件的逆解列表，每个解是一个关节角度数组
        """
        # 将四元数转换为齐次变换矩阵

        # --- 优先使用 mocap 构造 target_se3（与正确代码一致），否则兜底手动构造 ---
        with self.mj_lock:
            if init_joints is not None:
                init_joints_array = np.asarray(init_joints).reshape(-1)
                if init_joints_array.size == self.configuration.q.size:
                    self.configuration.update(init_joints_array)
                else:
                    logger.warning(
                        f"初始关节数不匹配，使用当前配置: 期望 {self.configuration.q.size}，得到 {init_joints_array.size}"
                    )

            # posture task 目标应与当前 configuration 一致（参考正确代码）
            try:
                self.posture_task.set_target_from_configuration(self.configuration)
            except Exception as e:
                # posture 失败不应阻断 IK
                if debug:
                    logger.warning(f"posture_task.set_target_from_configuration failed: {e}")

            # --- 从齐次矩阵提取目标位姿（pos + quat_wxyz）---
            # 确保输入数组形状正确，并转换为连续数组
            target_pos = np.ascontiguousarray(np.asarray(xyz, dtype=np.float64).reshape(3))
            quat_wxyz = np.ascontiguousarray(np.asarray(wxyz, dtype=np.float64).reshape(4))

            # 确保四元数已归一化（mink库可能需要）
            quat_norm = np.linalg.norm(quat_wxyz)
            if quat_norm > 1e-10:
                quat_wxyz = quat_wxyz / quat_norm

            mocap_name = "target"
            mocap_id: Optional[int] = None

            # 检测模型里是否存在名为 mocap_name 的 body 且具备有效 mocapid
            try:
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, mocap_name)
                if body_id >= 0:
                    body = self.model.body(mocap_name)
                    mocapid_raw = body.mocapid

                    # 关键修复：兼容 0-d 标量/数组 两种形态，避免 [0] 触发 "0-dimensional" 报错
                    if isinstance(mocapid_raw, np.ndarray):
                        mocap_id_candidate = (
                            int(mocapid_raw.flat[0]) if mocapid_raw.size > 0 else -1
                        )
                    else:
                        mocap_id_candidate = int(mocapid_raw)

                    if mocap_id_candidate >= 0:
                        mocap_id = mocap_id_candidate
            except Exception as e:
                if debug:
                    logger.debug(f"mocap detect failed: {e}")

            if mocap_id is not None:
                # 设置 mocap 目标并 forward，再用 from_mocap_name 得到 SE3
                try:
                    self.data.mocap_pos[mocap_id] = target_pos
                    self.data.mocap_quat[mocap_id] = quat_wxyz
                    mujoco.mj_forward(self.model, self.data)

                    target_se3 = mink.SE3.from_mocap_name(self.model, self.data, mocap_name)
                except Exception as e:
                    # mocap 流程失败则兜底手动构造
                    if debug:
                        logger.warning(f"mocap path failed, fallback to direct SE3: {e}")
                    # SE3构造函数需要 wxyz_xyz 格式的数组（7个元素：4个四元数 + 3个位置）
                    wxyz_xyz = np.concatenate([quat_wxyz, target_pos]).astype(np.float64)
                    target_se3 = mink.SE3(wxyz_xyz)
            else:
                # 没有 mocap body 则直接构造 SE3
                # SE3构造函数需要 wxyz_xyz 格式的数组（7个元素：4个四元数 + 3个位置）
                wxyz_xyz = np.concatenate([quat_wxyz, target_pos]).astype(np.float64)
                target_se3 = mink.SE3(wxyz_xyz)

            # 设置任务目标
            self.end_effector_task.set_target(target_se3)

            # 执行 IK 收敛（使用传入的dt参数，如果未提供则使用self.dt，与arm_panda.py对齐）
            ik_dt = dt if dt is not None else self.dt
            converged, elapsed_time, iterations, joint_values = self._converge_ik(dt=ik_dt)

        if debug:
            logger.info(f"IK求解: converged={converged}, time={elapsed_time*1000:.2f}ms, iterations={iterations}")
            if not converged:
                err = self.end_effector_task.compute_error(self.configuration)
                pos_err = float(np.linalg.norm(err[:3]))
                ori_err = float(np.linalg.norm(err[3:]))
                logger.warning(f"IK未收敛: pos_error={pos_err:.6f}, ori_error={ori_err:.6f}")

        # 验证关节限制
        if filter_limits and self.joint_limits is not None:
            if not self._check_joint_limits(joint_values):
                if debug:
                    logger.warning(f"IK解超出关节限制: {joint_values}")
                return []

        # mink 通常只返回一个解
        return [joint_values.copy()]
    
    def _converge_ik(self, dt: Optional[float] = None) -> Tuple[bool, float, int, np.ndarray]:
        """
        执行 IK 收敛迭代
        
        Args:
            dt: 积分时间步长，如果为None则使用self.dt（默认0.01）
        
        Returns:
            tuple: (converged: bool, elapsed_time: float, iterations_used: int, joint_values: np.ndarray)
        """
        # 使用传入的dt参数，如果没有则使用self.dt（与arm_panda.py对齐）
        if dt is None:
            dt = self.dt
        
        start_time = time.perf_counter()
        iterations_used = 0
        pos_achieved = False
        ori_achieved = False
        
        for i in range(self.max_iters):
            # 数值 IK 核心：QP 解出关节速度 → 按 dt 积分更新构型 → 检查位姿误差是否达标
            # （与 eaik 解析法不同：迭代逼近、依赖初值、通常只得一解）
            vel = mink.solve_ik(self.configuration, self.tasks.values(), dt, self.solver, damping=1e-3)
            self.configuration.integrate_inplace(vel, dt)
            
            # 计算误差（与arm_panda.py对齐：只检查第一个FrameTask，即end_effector_task）
            err = self.end_effector_task.compute_error(self.configuration)
            pos_achieved = np.linalg.norm(err[:3]) <= self.pos_threshold
            ori_achieved = np.linalg.norm(err[3:]) <= self.ori_threshold
            
            if pos_achieved and ori_achieved:
                iterations_used = i + 1
                break
            iterations_used = i + 1
        
        elapsed_time = time.perf_counter() - start_time
        converged = pos_achieved and ori_achieved
        # 取出 IK 求解后的关节值（与arm_panda.py对齐）
        joint_values = self.configuration.q.copy()
        
        return converged, elapsed_time, iterations_used, joint_values
    
    def _check_joint_limits(self, joints: np.ndarray) -> bool:
        """
        检查关节值是否在限制范围内
        
        Args:
            joints: 关节角度数组
            
        Returns:
            bool: True表示在限制范围内，False表示超出限制
        """
        if self.joint_limits is None:
            return True
        
        joints_array = np.asarray(joints)
        n_joints = min(len(joints_array), len(self.joint_limits))
        
        for i in range(n_joints):
            lower, upper = self.joint_limits[i]
            if joints_array[i] < lower or joints_array[i] > upper:
                return False
        
        return True


 
# 自动注册到注册表
if MUJOCO_AVAILABLE:
    KinematicsRegistry.register("minkik", MinkIKKinematics, is_default=False)

def test_ik_from_csv_same_as_arm_panda(
    csv_path: str,
    xyz_cols: Optional[List[str]] = None,
    quat_cols: Optional[List[str]] = None,
    xml_path: Optional[str] = None,
    urdf_path: Optional[str] = None,
    sample_interval: int = 1,
    max_points: Optional[int] = None,
    solver: str = "daqp",
    pos_threshold: float = 1e-4,
    ori_threshold: float = 1e-4,
    max_iters: int = 3,
    dt: float = 0.02,  # 与 arm_panda.py 的 frequency=50.0 对应，dt = 1/50 = 0.02
    output_dir: Optional[Path] = None,

) -> Path:
    """
    测试函数：与 arm_panda.py 完全相同的IK求解流程
    
    读取相同的CSV文件，使用相同的参数，进行IK求解，并保存结果到CSV
    
    Args:
        csv_path: CSV文件路径
        xml_path: MuJoCo XML文件路径
        urdf_path: URDF文件路径（可选）
        sample_interval: CSV采样间隔
        max_points: 最大点数限制
        solver: IK求解器类型
        pos_threshold: 位置收敛阈值
        ori_threshold: 方向收敛阈值
        max_iters: 最大迭代次数
        dt: 积分时间步长（与arm_panda.py的frequency=50.0对应，dt=0.02）
        output_dir: 输出目录
    Returns:
        结果 CSV 文件路径
    """
    if not MUJOCO_AVAILABLE:
        logger.error("mujoco 或 mink 未安装，无法运行测试")
        raise RuntimeError("mujoco 或 mink 未安装，无法运行测试")

    try:
        from .IK_test import load_cartesian_trajectory_from_csv, run_ik_from_cartesian_trajectory,run_cartesian_roundtrip_consistency
    except ImportError:
        from pymbc.motion_control.kinematics.IK_test import load_cartesian_trajectory_from_csv, run_ik_from_cartesian_trajectory,run_cartesian_roundtrip_consistency

    kinematics = MinkIKKinematics(
        urdf_path=urdf_path or "",
        xml_path=xml_path,
        base_link="base_link",
        ee_link="flange_link",
        ee_site="attachment_site",
        solver=solver,
        pos_threshold=pos_threshold,
        ori_threshold=ori_threshold,
        max_iters=max_iters,
        dt=dt,  # 使用与 arm_panda.py 相同的 dt
    )
    
    logger.info("MinkIKKinematics 初始化完成，求解器: %s, max_iters=%s, dt=%s", solver, max_iters, dt)

    csv_file_path = Path(csv_path)
    if not csv_file_path.exists():
        logger.error("CSV 文件不存在: %s", csv_file_path)
        raise FileNotFoundError(f"CSV 文件不存在: {csv_file_path}")

    xyz_list, quat_list = load_cartesian_trajectory_from_csv(
        str(csv_file_path),
        sample_interval=sample_interval,
        max_points=max_points,
        xyz_cols = xyz_cols,
        quat_cols = quat_cols,
    )
    logger.info("成功加载 %d 个轨迹点", len(xyz_list))

    if len(xyz_list) == 0:
        logger.error("没有加载到轨迹点")
        raise ValueError("没有加载到轨迹点")

    nq = kinematics.configuration.q.size
    filepath = run_cartesian_roundtrip_consistency(
        kinematics=kinematics,
        xyz_list=xyz_list,
        quat_list=quat_list,
        filter_limits=False,
        filter_ls=False,
        output_dir=output_dir,
        output_filename=f"mink_ik_test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        sort_by_error=True,
        ik_kwargs={
            "dt": dt,
            "default_init_joints": np.zeros(nq),
        },
    )
    return filepath


def test_fk_ik_roundtrip_anomaly(
    xml_path: str,
    urdf_path: Optional[str] = None,
    num_samples: int = 1000,
    joint_diff_threshold: float = 0.1,
    pose_pos_threshold: float = 1e-3,
    pose_ori_threshold: float = 1e-3,
    output_csv: Optional[str] = None,
    filter_limits: bool = False,
) -> str:
    """
    测试正逆解往返一致性，将异常数据写入CSV（Mink IK 版本）。

    调用 IK_test.run_fk_ik_roundtrip_anomaly 抽象接口。
    """
    if not MUJOCO_AVAILABLE:
        logger.error("mujoco 或 mink 未安装，无法运行测试")
        raise RuntimeError("mujoco 或 mink 未安装，无法运行测试")

    try:
        from .IK_test import run_fk_ik_roundtrip_anomaly as _run
    except ImportError:
        from pymbc.motion_control.kinematics.IK_test import run_fk_ik_roundtrip_anomaly as _run

    kinematics = MinkIKKinematics(
        urdf_path=urdf_path or "",
        xml_path=xml_path,
        base_link="base_link",
        ee_link="flange_link",
        ee_site="attachment_site",
    )
    limits = kinematics.joint_limits
    if limits is None or len(limits) < kinematics.configuration.q.size:
        limits = np.array([[-np.pi, np.pi]] * kinematics.configuration.q.size)

    result = _run(
        kinematics=kinematics,
        joint_limits=limits,
        num_samples=num_samples,
        joint_diff_threshold=joint_diff_threshold,
        pose_pos_threshold=pose_pos_threshold,
        pose_ori_threshold=pose_ori_threshold,
        output_csv=output_csv,
        filter_limits=filter_limits,
        filter_ls=False,
        ik_kwargs={"init_joints_fn": lambda j1: j1},
    )
    logger.info("Mink IK FK-IK 往返测试完成: %s", result)
    return result


def test_fk_ik_roundtrip_anomaly_with_perturbation(
    xml_path: str,
    urdf_path: Optional[str] = None,
    num_samples: int = 1000,
    joint_diff_threshold: float = 0.1,
    pose_pos_threshold: float = 1e-3,
    pose_ori_threshold: float = 1e-3,
    output_csv: Optional[str] = None,
    filter_limits: bool = True,
    filter_ls: bool = False,
    sampling_mode: str = "uniform",
    fixed_joints: Optional[dict] = None,
    xyz_perturbation_m: float = 0.001,
    xyz_random_perturbation_m: float = 0.001,
    joint123_diff_threshold: float = 0.1,
) -> str:
    """
    与 test_fk_ik_roundtrip_anomaly 类似，但逆解无解时对 xyz 各加扰动后再求逆解（Mink IK 版本）。

    调用 IK_test.run_fk_ik_roundtrip_anomaly_with_perturbation 抽象接口。
    """
    if not MUJOCO_AVAILABLE:
        raise RuntimeError("mujoco 或 mink 未安装，无法运行测试")

    try:
        from .IK_test import run_fk_ik_roundtrip_anomaly_with_perturbation as _run
    except ImportError:
        from pymbc.motion_control.kinematics.IK_test import run_fk_ik_roundtrip_anomaly_with_perturbation as _run

    kinematics = MinkIKKinematics(
        urdf_path=urdf_path or "",
        xml_path=xml_path,
        base_link="base_link",
        ee_link="flange_link",
        ee_site="attachment_site",
    )
    limits = kinematics.joint_limits
    if limits is None or len(limits) < kinematics.configuration.q.size:
        limits = np.array([[-np.pi, np.pi]] * kinematics.configuration.q.size)

    result = _run(
        kinematics=kinematics,
        joint_limits=limits,
        num_samples=num_samples,
        joint_diff_threshold=joint_diff_threshold,
        pose_pos_threshold=pose_pos_threshold,
        pose_ori_threshold=pose_ori_threshold,
        output_csv=output_csv,
        filter_limits=filter_limits,
        filter_ls=filter_ls,
        sampling_mode=sampling_mode,
        fixed_joints=fixed_joints,
        xyz_perturbation_m=xyz_perturbation_m,
        xyz_random_perturbation_m=xyz_random_perturbation_m,
        joint123_diff_threshold=joint123_diff_threshold,
        ik_kwargs={"init_joints_fn": lambda j1: j1},
    )
    # logger.info(f"Mink IK FK-IK 往返测试(扰动)完成: {result}")
    return result


def FK(kinematics: MinkIKKinematics, joints: np.ndarray) -> np.ndarray:
    return kinematics.forward_kinematics(joints)

def FK_xyz_quat(kinematics: MinkIKKinematics, joints: np.ndarray) -> np.ndarray:
    return kinematics.forward_kinematics_xyz_quat(joints)

def IK(kinematics: MinkIKKinematics, target_pos: np.ndarray, target_quat: np.ndarray, init_joints: Optional[np.ndarray] = None) -> np.ndarray:
    return kinematics.inverse_kinematics_from_xyz_wxyz(target_pos, target_quat, init_joints=init_joints)

if __name__ == "__main__":
    import sys
    from datetime import datetime
    import csv
    res = np.load(r"/home/nvidia/project/pymbc/pymbc/motion_control/kinematics/1.npy")
    # print(f"res = {res}")
    # xyz = res[:,8:11]
    # qxyz = res[:,11:15]
    # 测试函数：与 arm_panda.py 相同的流程/home/flm/project/pymbc/tests/dm_motor/ik_test/170543.csv
    test_csv_path = Path(r"/home/nvidia/project/pymbc/tests/teleop_data/left_rot.csv")
    test_xml_path = Path(__file__).parent.parent.parent / "simulation" / "asset" / "arm_0128_mink" / "nscene.xml"
    test_urdf_path = Path(__file__).parent.parent.parent / "simulation" / "asset" / "arm_0128_mink" / "arm.urdf"
    # test_fk_ik_roundtrip_anomaly_with_perturbation(str(test_xml_path),str(test_urdf_path),10000,output_csv = "./mink_IK_FK_single_test.csv",sampling_mode = "singularity")
    xyz_cols = ['l_x', 'l_y', 'l_z']
    quat_cols = ['l_qw', 'l_qx', 'l_qy', 'l_qz']
    # test_ik_from_csv_same_as_arm_panda(str(test_csv_path),xyz_cols,quat_cols,str(test_xml_path),str(test_urdf_path),sample_interval=1,max_points=None,output_dir=None)
    # exit(0)
    logger.info("=" * 80)
    logger.info("MinkIK 测试：与 arm_panda.py 相同的IK求解流程")
    logger.info("=" * 80)
    # 导入 data_read 模块（需要添加路径）
    import sys
    ik_test_dir = Path(__file__).parent.parent.parent.parent / "tests" / "dm_motor" / "ik_test"
    if str(ik_test_dir) not in sys.path:
        sys.path.insert(0, str(ik_test_dir))
    solver: str = "daqp"
    pos_threshold: float = 1e-4
    ori_threshold: float = 1e-4
    max_iters: int = 3
    dt: float = 0.1  # 与 arm_panda.py 的 frequency=50.0 对应，dt = 1/50 = 0.02

    # 初始化 MinkIKKinematics（使用与 arm_panda.py 相同的参数）
    kinematics = MinkIKKinematics(
        urdf_path=str(test_urdf_path) if test_urdf_path else "",
        xml_path=str(test_xml_path),
        base_link="base_link",
        ee_link="flange_link",
        ee_site="attachment_site",
        solver=solver,
        pos_threshold=pos_threshold,
        ori_threshold=ori_threshold,
        max_iters=max_iters,
        dt=dt,  # 使用与 arm_panda.py 相同的 dt
    )
    # xyz = res[:,8:11]
    # qxyz = res[:,11:15]
    # for i in range(len(xyz)):
    #     IK_res = IK(kinematics, xyz[i], qxyz[i])
    #     logger.info(f"IK: \n {IK_res}")
    #     FK_res = FK(kinematics, IK_res[0])
    #     logger.info(f"FK: \n {FK_res}")
    #     res1,res2 = BaseKinematics.matrix_to_quaternion(FK_res)
    #     logger.info(f"xyz: \n {xyz[i]}-{res1.tolist()},{qxyz[i]}-{res2.tolist()}")
        # res1,res2 = BaseKinematics.matrix_to_quaternion(res)
        # ik_res = IK(kinematics, res1, res2)
        # logger.info(f"IK结果: \n {ik_res}")
        # logger.info(f"FK结果: \n {res1.tolist()}, {res2.tolist()}")
    #0.3915233329029576, -0.3837963606897196, 0.44735136477073933
    res1 = [-0.0006,     -0.5076,      0.2684,      0.7845,      0.6195,      0.0171,     -0.0227]

    ik_res = IK(kinematics, res1[:3], res1[3:7], init_joints=np.array([-0.0015,     -1.3284,      1.5708,      1.4721,     -0.0070,     -1.5552]))
    logger.info(f"IK结果: \n {ik_res}")
    fk_res = FK(kinematics, ik_res[0])
    fk_res1,fk_res2 = BaseKinematics.matrix_to_quaternion(fk_res)
    fk_res1 = fk_res1.tolist()
    fk_res2 = fk_res2.tolist()
    fk_res1 = [round(fk_res1[0], 4), round(fk_res1[1], 4), round(fk_res1[2], 4),
               round(fk_res2[0], 4), round(fk_res2[1], 4), round(fk_res2[2], 4), round(fk_res2[3], 4)]
    logger.info(f"FK结果: \n {fk_res1}")
    exit(0)
     