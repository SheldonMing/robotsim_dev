"""
运动学求解器基类和注册机制
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Type, Tuple, Any
import numpy as np
from scipy.spatial.transform import Rotation as R
from loguru import logger


class BaseKinematics(ABC):
    """
    运动学求解器基类
    
    所有运动学求解器（EAKinematics, TrackIKKinematics等）都应该继承此类
    并实现所有抽象方法
    """
    
    def __init__(self, urdf_path: str, **kwargs):
        """
        初始化运动学求解器
        
        Args:
            urdf_path: URDF文件路径
            **kwargs: 其他求解器特定的参数
        """
        self.urdf_path = urdf_path
        self.joint_limits = None  # 子类应该在初始化时设置
    
    @abstractmethod
    def forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        """
        正运动学求解
        
        Args:
            joints: 关节角度列表或数组，单位：弧度
            
        Returns:
            numpy.ndarray: 4x4齐次变换矩阵，表示末端执行器位姿
        """
        pass
    
    @abstractmethod
    def inverse_kinematics(
        self, 
        flange_ee_matrix: np.ndarray, 
        filter_limits: bool = True, 
        filter_ls: bool = True,
        debug: bool = False,
        init_joints: Optional[np.ndarray] = None
    ) -> List[np.ndarray]:
        """
        逆运动学求解
        
        Args:
            flange_ee_matrix: 4x4齐次变换矩阵，表示目标末端执行器位姿
            filter_limits: 是否过滤超出关节限制的解，默认True
            filter_ls: 是否过滤非解析解，默认True
            debug: 是否打印调试信息
            init_joints: 初始关节角度（可选），用于IK求解的初始值
            
        Returns:
            list: 逆解列表，每个解是一个关节角度数组
        """
        pass

    @abstractmethod
    def inverse_kinematics_from_xyz_wxyz(
        self, 
        xyz: np.ndarray, 
        wxyz: np.ndarray, 
        filter_limits: bool = True, 
        filter_ls: bool = True,
        debug: bool = False,
        init_joints: Optional[np.ndarray] = None
    ) -> List[np.ndarray]:
        """
        逆运动学求解
        
        Args:
            flange_ee_matrix: 4x4齐次变换矩阵，表示目标末端执行器位姿
            filter_limits: 是否过滤超出关节限制的解，默认True
            filter_ls: 是否过滤非解析解，默认True
            debug: 是否打印调试信息
            init_joints: 初始关节角度（可选），用于IK求解的初始值
            
        Returns:
            list: 逆解列表，每个解是一个关节角度数组
        """
        pass
    @staticmethod
    def quaternion_to_matrix(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
        """
        将位置和四元数转换为4x4齐次变换矩阵
        
        Args:
            position: 位置向量 [x, y, z]
            quaternion: 四元数 [w, x, y, z] 
            
        Returns:
            numpy.ndarray: 4x4齐次变换矩阵
        """
        matrix = np.eye(4)
        matrix[:3, 3] = position
        # 假设输入四元数格式为 [w, x, y, z]，转换为scipy格式 [x, y, z, w]
        quat_scipy = [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
        rotation = R.from_quat(quat_scipy)
        matrix[:3, :3] = rotation.as_matrix()
        return matrix
    
    @staticmethod
    def matrix_to_quaternion(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        从4x4齐次变换矩阵中提取位置和四元数
        
        Args:
            matrix: 4x4齐次变换矩阵
            
        Returns:
            tuple: (position, quaternion)
            - position: 位置向量 [x, y, z]
            - quaternion: 四元数 [w, x, y, z]
        """
        # 提取位置
        position = matrix[:3, 3].copy()
        
        # 提取旋转矩阵
        rotation_matrix = matrix[:3, :3]
        
        # 从旋转矩阵转换为四元数（scipy格式：[x, y, z, w]）
        rotation = R.from_matrix(rotation_matrix)
        quat_scipy = rotation.as_quat()  # [x, y, z, w]
        
        # 转换为 [w, x, y, z] 格式
        quaternion = np.array([quat_scipy[3], quat_scipy[0], quat_scipy[1], quat_scipy[2]])
        
        return position, quaternion


class KinematicsRegistry:
    """
    运动学求解器注册表
    
    支持动态注册和创建运动学求解器实例
    """
    
    _registry: Dict[str, Type[BaseKinematics]] = {}
    _default_name: Optional[str] = None
    
    @classmethod
    def register(cls, name: str, kinematics_class: Type[BaseKinematics], is_default: bool = False):
        """
        注册运动学求解器类
        
        Args:
            name: 求解器名称（如 "eaik", "tracik"）
            kinematics_class: 运动学求解器类（必须继承自 BaseKinematics）
            is_default: 是否设置为默认求解器
        """
        if not issubclass(kinematics_class, BaseKinematics):
            raise TypeError(f"{kinematics_class.__name__} 必须继承自 BaseKinematics")
        
        cls._registry[name] = kinematics_class
        logger.info(f"注册运动学求解器: {name} -> {kinematics_class.__name__}")
        
        if is_default or cls._default_name is None:
            cls._default_name = name
            logger.info(f"设置默认求解器: {name}")
    
    @classmethod
    def unregister(cls, name: str):
        """
        取消注册运动学求解器
        
        Args:
            name: 求解器名称
        """
        if name in cls._registry:
            del cls._registry[name]
            logger.info(f"取消注册运动学求解器: {name}")
            
            # 如果删除的是默认求解器，重新设置默认值
            if cls._default_name == name:
                cls._default_name = list(cls._registry.keys())[0] if cls._registry else None
    
    @classmethod
    def create(cls, name: Optional[str] = None, urdf_path: str = None, **kwargs) -> BaseKinematics:
        """
        创建运动学求解器实例
        
        Args:
            name: 求解器名称，如果为 None 则使用默认求解器
            urdf_path: URDF文件路径（必需）
            **kwargs: 传递给求解器构造函数的其他参数
            
        Returns:
            BaseKinematics: 运动学求解器实例
            
        Raises:
            ValueError: 如果求解器未注册或 urdf_path 未提供
        """
        if urdf_path is None:
            raise ValueError("urdf_path 参数是必需的")
        
        # 使用默认求解器或指定的求解器
        solver_name = name or cls._default_name
        
        if solver_name is None:
            raise ValueError("没有可用的求解器，请先注册一个求解器")
        
        if solver_name not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(f"求解器 '{solver_name}' 未注册。可用的求解器: {available}")
        
        kinematics_class = cls._registry[solver_name]
        logger.info(f"创建运动学求解器实例: {solver_name} (URDF: {urdf_path})")
        
        return kinematics_class(urdf_path, **kwargs)
    
    @classmethod
    def list_available(cls) -> List[str]:
        """
        列出所有已注册的求解器名称
        
        Returns:
            list: 求解器名称列表
        """
        return list(cls._registry.keys())
    
    @classmethod
    def get_default(cls) -> Optional[str]:
        """
        获取默认求解器名称
        
        Returns:
            str or None: 默认求解器名称
        """
        return cls._default_name
    
    @classmethod
    def set_default(cls, name: str):
        """
        设置默认求解器
        
        Args:
            name: 求解器名称
            
        Raises:
            ValueError: 如果求解器未注册
        """
        if name not in cls._registry:
            raise ValueError(f"求解器 '{name}' 未注册")
        cls._default_name = name
        logger.info(f"设置默认求解器: {name}")
