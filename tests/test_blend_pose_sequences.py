"""
blend_pose_sequences 方法单元测试

测试内容：
1. xyz 位置线性融合
2. 四元数 SLERP 插值
3. 夹爪值多数投票
4. 不同权重下的融合效果
"""

import numpy as np
import unittest
from scipy.spatial.transform import Rotation as R, Slerp


def majority_gripper_value(values):
    """
    夹爪值多数投票
    values: 1D array
    return: 0 or 1
    """
    values = np.asarray(values)
    pos_cnt = np.sum(values > 0.5)
    neg_cnt = np.sum(values < 0.5)
    total = values.size

    if pos_cnt >= total / 2:
        return 1
    elif neg_cnt >= total / 2:
        return 0
    else:
        return 0.0


def blend_pose_sequences(seq1, seq2, weight, pos):
    """
    融合两个位姿序列
    
    seq1, seq2: (N, 24) 格式:
        [0:8]   - base, waist, head (未处理)
        [8:11]  - 右臂 xyz
        [11:15] - 右臂四元数 [x, y, z, w]
        [15]    - 右夹爪
        [16:19] - 左臂 xyz
        [19:23] - 左臂四元数 [x, y, z, w]
        [23]    - 左夹爪
    
    weight: 0~1, 融合权重 (1=全用seq2, 0=全用seq1)
    pos: seq1 开始融合的位置索引
    
    return: 融合后的序列 (max_len, 24)
    """
    out = seq1.copy()
    res = seq2.copy()

    len1 = len(seq1)
    len2 = len(seq2)
    max_len = min(len1 - pos, len2)
    print(f"blend_pose_sequences: pos={pos}, max_len={max_len}, weight={weight}")

    # 夹爪值多数投票
    right_grip_vals = np.concatenate([
        seq1[pos:pos + max_len, 15],
        seq2[:max_len, 15]
    ])
    right_grip_value = majority_gripper_value(right_grip_vals)

    left_grip_vals = np.concatenate([
        seq1[pos:pos + max_len, 23],
        seq2[:max_len, 23]
    ])
    left_grip_value = majority_gripper_value(left_grip_vals)

    for i in range(max_len):
        idx1 = pos + i

        # ---- 右臂 xyz 线性融合 ----
        p1 = seq1[idx1, 8:11]
        p2 = seq2[i, 8:11]
        out[idx1, 8:11] = (1 - weight) * p1 + weight * p2
        res[i, 8:11] = (1 - weight) * p1 + weight * p2

        # ---- 左臂 xyz 线性融合 ----
        p1 = seq1[idx1, 16:19]
        p2 = seq2[i, 16:19]
        out[idx1, 16:19] = (1 - weight) * p1 + weight * p2
        res[i, 16:19] = (1 - weight) * p1 + weight * p2

        # ---- 右臂四元数 SLERP ----
        q1_right = seq1[idx1, 11:15]  # xyzw
        q2_right = seq2[i, 11:15]
        key_rots_right = R.from_quat([q1_right, q2_right], scalar_first=False)
        slerp_right = Slerp([0, 1], key_rots_right)
        q_blend_right = slerp_right([weight])[0].as_quat()

        # ---- 左臂四元数 SLERP ----
        q1_left = seq1[idx1, 19:23]  # xyzw
        q2_left = seq2[i, 19:23]
        key_rots_left = R.from_quat([q1_left, q2_left], scalar_first=False)
        slerp_left = Slerp([0, 1], key_rots_left)
        q_blend_left = slerp_left([weight])[0].as_quat()

        out[idx1, 11:15] = q_blend_right
        res[i, 11:15] = q_blend_right
        out[idx1, 19:23] = q_blend_left
        res[i, 19:23] = q_blend_left

        # ---- 夹爪值 ----
        out[idx1, 15] = right_grip_value
        res[i, 15] = right_grip_value
        out[idx1, 23] = left_grip_value
        res[i, 23] = left_grip_value

    return res


class TestBlendPoseSequences(unittest.TestCase):
    """blend_pose_sequences 单元测试"""

    def setUp(self):
        """测试前准备：创建 seq1 和 seq2"""
        np.random.seed(42)
        self.seq_len = 32
        
        # 创建 seq1: 沿 X 轴移动，无旋转
        self.seq1 = np.zeros((self.seq_len, 24))
        for i in range(self.seq_len):
            # 右臂：沿 X 轴移动
            self.seq1[i, 8] = 0.1 + 0.01 * i   # x
            self.seq1[i, 9] = 0.0              # y
            self.seq1[i, 10] = 0.3             # z
            # 右臂四元数：单位四元数 [x,y,z,w] = [0,0,0,1]
            self.seq1[i, 11:15] = [0, 0, 0, 1]
            # 右夹爪：闭合
            self.seq1[i, 15] = 0.0
            
            # 左臂：沿 X 轴负方向移动
            self.seq1[i, 16] = -0.1 - 0.01 * i  # x
            self.seq1[i, 17] = 0.0              # y
            self.seq1[i, 18] = 0.3              # z
            # 左臂四元数
            self.seq1[i, 19:23] = [0, 0, 0, 1]
            # 左夹爪：闭合
            self.seq1[i, 23] = 0.0

        # 创建 seq2: 沿 Z 轴移动，绕 Z 轴旋转 90 度
        self.seq2 = np.zeros((self.seq_len, 24))
        rot_90_z = R.from_euler('z', 90, degrees=True).as_quat()  # xyzw
        for i in range(self.seq_len):
            # 右臂：沿 Z 轴移动
            self.seq2[i, 8] = 0.2              # x
            self.seq2[i, 9] = 0.0              # y
            self.seq2[i, 10] = 0.3 + 0.01 * i  # z
            # 右臂四元数：绕 Z 轴旋转 90 度
            self.seq2[i, 11:15] = rot_90_z
            # 右夹爪：张开
            self.seq2[i, 15] = 1.0
            
            # 左臂：沿 Z 轴移动
            self.seq2[i, 16] = -0.2             # x
            self.seq2[i, 17] = 0.0              # y
            self.seq2[i, 18] = 0.3 + 0.01 * i   # z
            # 左臂四元数
            self.seq2[i, 19:23] = rot_90_z
            # 左夹爪：张开
            self.seq2[i, 23] = 1.0

    def test_weight_zero(self):
        """测试 weight=0: 结果应该等于 seq1"""
        pos = 16
        result = blend_pose_sequences(self.seq1, self.seq2, weight=0.0, pos=pos)
        
        max_len = min(self.seq_len - pos, self.seq_len)
        
        # xyz 应该等于 seq1
        for i in range(max_len):
            np.testing.assert_array_almost_equal(
                result[i, 8:11], 
                self.seq1[pos + i, 8:11],
                decimal=5,
                err_msg=f"右臂 xyz 在 i={i} 处不匹配"
            )
            np.testing.assert_array_almost_equal(
                result[i, 16:19], 
                self.seq1[pos + i, 16:19],
                decimal=5,
                err_msg=f"左臂 xyz 在 i={i} 处不匹配"
            )
        
        print("✓ weight=0 测试通过")

    def test_weight_one(self):
        """测试 weight=1: 结果应该等于 seq2"""
        pos = 16
        result = blend_pose_sequences(self.seq1, self.seq2, weight=1.0, pos=pos)
        
        max_len = min(self.seq_len - pos, self.seq_len)
        
        # xyz 应该等于 seq2
        for i in range(max_len):
            np.testing.assert_array_almost_equal(
                result[i, 8:11], 
                self.seq2[i, 8:11],
                decimal=5,
                err_msg=f"右臂 xyz 在 i={i} 处不匹配"
            )
            np.testing.assert_array_almost_equal(
                result[i, 16:19], 
                self.seq2[i, 16:19],
                decimal=5,
                err_msg=f"左臂 xyz 在 i={i} 处不匹配"
            )
        
        print("✓ weight=1 测试通过")

    def test_weight_half(self):
        """测试 weight=0.5: xyz 应该是两者的平均值"""
        pos = 16
        result = blend_pose_sequences(self.seq1, self.seq2, weight=0.5, pos=pos)
        
        max_len = min(self.seq_len - pos, self.seq_len)
        
        for i in range(max_len):
            expected_xyz_right = 0.5 * self.seq1[pos + i, 8:11] + 0.5 * self.seq2[i, 8:11]
            expected_xyz_left = 0.5 * self.seq1[pos + i, 16:19] + 0.5 * self.seq2[i, 16:19]
            
            np.testing.assert_array_almost_equal(
                result[i, 8:11], 
                expected_xyz_right,
                decimal=5,
                err_msg=f"右臂 xyz 在 i={i} 处不匹配"
            )
            np.testing.assert_array_almost_equal(
                result[i, 16:19], 
                expected_xyz_left,
                decimal=5,
                err_msg=f"左臂 xyz 在 i={i} 处不匹配"
            )
        
        print("✓ weight=0.5 测试通过")

    def test_quaternion_slerp(self):
        """测试四元数 SLERP 插值"""
        pos = 16
        result = blend_pose_sequences(self.seq1, self.seq2, weight=0.5, pos=pos)
        
        # 验证四元数是单位四元数
        for i in range(min(self.seq_len - pos, self.seq_len)):
            quat_right = result[i, 11:15]
            quat_left = result[i, 19:23]
            
            # 检查是否为单位四元数
            norm_right = np.linalg.norm(quat_right)
            norm_left = np.linalg.norm(quat_left)
            
            self.assertAlmostEqual(norm_right, 1.0, places=5,
                                   msg=f"右臂四元数在 i={i} 处不是单位四元数")
            self.assertAlmostEqual(norm_left, 1.0, places=5,
                                   msg=f"左臂四元数在 i={i} 处不是单位四元数")
        
        # 验证 SLERP 结果应该在两个旋转之间
        # weight=0.5 时，应该是绕 Z 轴旋转 45 度
        expected_rot = R.from_euler('z', 45, degrees=True)
        actual_rot = R.from_quat(result[0, 11:15])
        
        # 计算角度差
        diff_rot = expected_rot.inv() * actual_rot
        angle_diff = diff_rot.magnitude() * 180 / np.pi
        
        self.assertLess(angle_diff, 1.0,
                        msg=f"SLERP 结果偏差过大: {angle_diff:.2f} 度")
        
        print("✓ 四元数 SLERP 测试通过")

    def test_gripper_majority_vote(self):
        """测试夹爪值多数投票"""
        pos = 16
        
        # seq1 夹爪全为 0，seq2 夹爪全为 1
        # 融合长度 = 16，总共 32 个值，各占一半
        result = blend_pose_sequences(self.seq1, self.seq2, weight=0.5, pos=pos)
        
        # 检查夹爪值（应该是多数投票结果）
        # seq1[16:32, 15] = 0 (16个)
        # seq2[0:16, 15] = 1 (16个)
        # 各占一半，结果取决于 majority_gripper_value 的实现
        
        max_len = min(self.seq_len - pos, self.seq_len)
        right_grip = result[0, 15]
        left_grip = result[0, 23]
        
        print(f"  右夹爪投票结果: {right_grip}")
        print(f"  左夹爪投票结果: {left_grip}")
        
        # 验证所有帧的夹爪值一致
        for i in range(max_len):
            self.assertEqual(result[i, 15], right_grip,
                             msg=f"右夹爪在 i={i} 处不一致")
            self.assertEqual(result[i, 23], left_grip,
                             msg=f"左夹爪在 i={i} 处不一致")
        
        print("✓ 夹爪多数投票测试通过")

    def test_output_shape(self):
        """测试输出形状"""
        pos = 16
        result = blend_pose_sequences(self.seq1, self.seq2, weight=0.5, pos=pos)
        
        expected_len = min(self.seq_len - pos, self.seq_len)
        self.assertEqual(result.shape, (self.seq_len, 24),
                         msg=f"输出形状不正确: {result.shape}")
        
        print(f"✓ 输出形状测试通过: {result.shape}")

    def test_different_pos_values(self):
        """测试不同的 pos 值"""
        for pos in [0, 8, 16, 24]:
            result = blend_pose_sequences(self.seq1, self.seq2, weight=0.5, pos=pos)
            
            expected_max_len = min(self.seq_len - pos, self.seq_len)
            print(f"  pos={pos}, max_len={expected_max_len}")
            
            # 验证结果不为 None
            self.assertIsNotNone(result)
        
        print("✓ 不同 pos 值测试通过")


def run_visual_test():
    """可视化测试：绘制融合前后的轨迹"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # 创建测试数据
    seq_len = 32
    
    # seq1: 沿 X 轴直线
    seq1 = np.zeros((seq_len, 24))
    for i in range(seq_len):
        seq1[i, 8:11] = [0.1 + 0.01 * i, 0, 0.3]
        seq1[i, 11:15] = [0, 0, 0, 1]
        seq1[i, 16:19] = [-0.1 - 0.01 * i, 0, 0.3]
        seq1[i, 19:23] = [0, 0, 0, 1]
    
    # seq2: 沿 Z 轴直线
    seq2 = np.zeros((seq_len, 24))
    rot_90 = R.from_euler('z', 90, degrees=True).as_quat()
    for i in range(seq_len):
        seq2[i, 8:11] = [0.2, 0, 0.3 + 0.01 * i]
        seq2[i, 11:15] = rot_90
        seq2[i, 16:19] = [-0.2, 0, 0.3 + 0.01 * i]
        seq2[i, 19:23] = rot_90
    
    # 融合
    pos = 16
    result = blend_pose_sequences(seq1, seq2, weight=0.5, pos=pos)
    
    # 绘图
    fig = plt.figure(figsize=(15, 5))
    
    # 右臂轨迹
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot(seq1[:, 8], seq1[:, 9], seq1[:, 10], 'b-', label='seq1', linewidth=2)
    ax1.plot(seq2[:, 8], seq2[:, 9], seq2[:, 10], 'r-', label='seq2', linewidth=2)
    ax1.plot(result[:, 8], result[:, 9], result[:, 10], 'g--', label='blended', linewidth=2)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Right Arm XYZ')
    ax1.legend()
    
    # 左臂轨迹
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.plot(seq1[:, 16], seq1[:, 17], seq1[:, 18], 'b-', label='seq1', linewidth=2)
    ax2.plot(seq2[:, 16], seq2[:, 17], seq2[:, 18], 'r-', label='seq2', linewidth=2)
    ax2.plot(result[:, 16], result[:, 17], result[:, 18], 'g--', label='blended', linewidth=2)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Left Arm XYZ')
    ax2.legend()
    
    # 四元数角度变化
    ax3 = fig.add_subplot(133)
    angles_seq1 = [R.from_quat(seq1[i, 11:15]).as_euler('xyz', degrees=True)[2] for i in range(seq_len)]
    angles_seq2 = [R.from_quat(seq2[i, 11:15]).as_euler('xyz', degrees=True)[2] for i in range(seq_len)]
    angles_result = [R.from_quat(result[i, 11:15]).as_euler('xyz', degrees=True)[2] for i in range(seq_len)]
    
    ax3.plot(angles_seq1, 'b-', label='seq1', linewidth=2)
    ax3.plot(angles_seq2, 'r-', label='seq2', linewidth=2)
    ax3.plot(angles_result, 'g--', label='blended', linewidth=2)
    ax3.set_xlabel('Frame')
    ax3.set_ylabel('Yaw (degrees)')
    ax3.set_title('Right Arm Rotation (Yaw)')
    ax3.legend()
    ax3.grid(True)
    
    plt.tight_layout()
    plt.savefig('/tmp/blend_pose_sequences_test.png', dpi=150)
    print(f"\n可视化图片已保存到: /tmp/blend_pose_sequences_test.png")
    plt.show()


if __name__ == "__main__":
    print("=" * 60)
    print(" blend_pose_sequences 单元测试")
    print("=" * 60)
    
    # 运行单元测试
    unittest.main(verbosity=2, exit=False)
    
    print("\n" + "=" * 60)
    print(" 运行可视化测试")
    print("=" * 60)
    
    # 运行可视化测试
    run_visual_test()
