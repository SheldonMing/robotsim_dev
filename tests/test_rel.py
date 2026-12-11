import mujoco
import glfw
import numpy as np
import csv
import sys
import os
from scipy.spatial.transform import Rotation as R


def hand_relative_to_waist_v2(p_waist, q_waist, p_hand, q_hand):
    p_b = np.eye(4)
    p_b[:3, :3] = R.from_quat(q_waist).as_matrix()
    p_b[:3, 3] = p_waist

    p_a = np.eye(4)
    p_a[:3, :3] = R.from_quat(q_hand).as_matrix()
    p_a[:3, 3] = p_hand

    t_b_a = np.linalg.inv(p_b) @ p_a 
    q_hand_rel = R.from_matrix(t_b_a[:3, :3]).as_quat()
    p_hand_rel = t_b_a[:3, 3]

    return p_hand_rel, q_hand_rel, t_b_a

def hand_relative_to_waist(p_waist, q_waist, p_hand, q_hand):
    """
    计算手部在腹部局部坐标系下的位姿
    :param p_waist: 腹部位置 (3,)
    :param q_waist: 腹部四元数 (4,)
    :param p_hand: 手部位置 (3,)
    :param q_hand: 手部四元数 (4,)
    :return: 手部在腹部坐标系下的 xyz + quat
    """
    # 腹部旋转 
    R_waist = R.from_quat(q_waist) 
    # # 相对位置 
    p_hand_rel = R_waist.inv().apply(p_hand - p_waist)

    p_b = np.eye(4)
    p_b[:3, :3] = R.from_quat(q_waist).as_matrix()
    p_b[:3, 3] = p_waist

    p_a = np.eye(4)
    p_a[:3, :3] = R.from_quat(q_hand).as_matrix()
    p_a[:3, 3] = p_hand

    t_b_a = p_a @ np.linalg.inv(p_b)
    q_hand_rel = R.from_matrix(t_b_a[:3, :3]).as_quat()
    # p_hand_rel = t_b_a[:3, 3]

    return p_hand_rel, q_hand_rel, t_b_a


if __name__ == "__main__":
    p_waist = np.array([0.0, 1.0, 0.0])  # 腹部位置
    q_waist = np.array([0.70710678, 0, 0, 0.70710678])  # 腹部四元数
    p_hand = np.array([1.0, 0.0, 0.0])  # 手部位置
    q_hand = np.array([1.0, 0.0, 0.0, 0.0])  # 手部四元数
    p_hand_rel, q_hand_rel, t_b_a = hand_relative_to_waist(p_waist, q_waist, p_hand, q_hand)
    print(p_hand_rel, q_hand_rel)
    
    p_hand_rel, q_hand_rel, t_b_a = hand_relative_to_waist_v2(p_waist, q_waist, p_hand, q_hand)
    print(p_hand_rel, q_hand_rel)
