// ============================================================
// 坐标变换 / 雅可比奇异性 / SVD 分析 —— Eigen 实践
// 模型：平面二连杆机械臂（l1 = l2 = 0.5 m）
//   正运动学: x = l1*cos(q1) + l2*cos(q1+q2)
//             y = l1*sin(q1) + l2*sin(q1+q2)
//   雅可比:   J = [ -l1*s1 - l2*s12 , -l2*s12 ]
//                 [  l1*c1 + l2*c12 ,  l2*c12 ]
//   行列式:   det(J) = l1*l2*sin(q2)  → q2 = 0 或 π 时奇异
//
// 编译（WSL Ubuntu）:
//   g++ -O2 -I/usr/include/eigen3 svd_singularity_demo.cpp -o svd_demo
// 运行:
//   ./svd_demo
// ============================================================
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <iostream>
#include <iomanip>
#include <cmath>

using namespace Eigen;

int main() {
    std::cout << std::fixed << std::setprecision(6);
    const double l1 = 0.5, l2 = 0.5;

    // ---------- Part 1: 齐次变换矩阵的链式相乘 ----------
    // 坐标系 {B} 相对 {A}: 绕 z 转 30°，原点平移 (1, 0, 0)
    // 坐标系 {C} 相对 {B}: 绕 z 转 45°，原点平移 (0.5, 0, 0)
    double a1 = 30.0 * M_PI / 180.0, a2 = 45.0 * M_PI / 180.0;

    Matrix4d T_AB = Matrix4d::Identity();
    T_AB.block<3,3>(0,0) = AngleAxisd(a1, Vector3d::UnitZ()).toRotationMatrix();
    T_AB.block<3,1>(0,3) = Vector3d(1.0, 0.0, 0.0);

    Matrix4d T_BC = Matrix4d::Identity();
    T_BC.block<3,1>(0,3) = Vector3d(0.5, 0.0, 0.0);
    T_BC.block<3,3>(0,0) = AngleAxisd(a2, Vector3d::UnitZ()).toRotationMatrix();

    // 链式法则: A_T_C = A_T_B * B_T_C（矩阵乘法 = 变换的复合）
    Matrix4d T_AC = T_AB * T_BC;

    Vector4d p_C(0.2, 0.0, 0.0, 1.0);   // C 系下的点，末位补 1（齐次坐标）
    Vector4d p_A = T_AC * p_C;          // 一步变换到 A 系

    std::cout << "== Part 1: 坐标变换（齐次变换矩阵链乘） ==\n";
    std::cout << "T_AC =\n" << T_AC << "\n";
    std::cout << "p_C = (0.2, 0, 0)  ->  p_A = "
              << p_A.head<3>().transpose() << "\n";
    // 手工验证: 角度 30+45=75°, 位置 = R(30)*(1,0,0)... 逐项算
    Vector3d p_A_manual =
        T_AB.block<3,3>(0,0) * (T_BC.block<3,3>(0,0) * p_C.head<3>()
                               + T_BC.block<3,1>(0,3))
        + T_AB.block<3,1>(0,3);
    std::cout << "分步计算结果一致? "
              << (p_A.head<3>() - p_A_manual).norm() << " (应≈0)\n\n";

    // ---------- Part 2: 雅可比随位形变化，q2→0 时趋于奇异 ----------
    std::cout << "== Part 2: 不同肘关节角 q2 下的奇异性指标 ==\n";
    std::cout << "q2(deg)   sigma_max   sigma_min   条件数      可操作度 w\n";
    const double q1 = 0.3;  // 肩关节固定，只动肘
    double q2_list[] = {90.0, 30.0, 5.0, 1.0, 0.1, 0.0};
    for (double q2d : q2_list) {
        double q2 = q2d * M_PI / 180.0;
        double s1 = std::sin(q1), c1 = std::cos(q1);
        double s12 = std::sin(q1 + q2), c12 = std::cos(q1 + q2);
        Matrix2d J;
        J << -l1*s1 - l2*s12, -l2*s12,
              l1*c1 + l2*c12,  l2*c12;

        // SVD: J = U * Σ * V^T
        JacobiSVD<Matrix2d> svd(J, ComputeFullU | ComputeFullV);
        double s_max = svd.singularValues()(0);
        double s_min = svd.singularValues()(1);
        double cond  = s_min > 1e-12 ? s_max / s_min : std::numeric_limits<double>::infinity();
        double w     = s_max * s_min;   // 可操作度 w = σ1*σ2 = |det J|
        std::cout << std::setw(6) << q2d << "   "
                  << std::setw(10) << s_max << "  "
                  << std::setw(10) << s_min << "  "
                  << std::setw(10) << cond << "  "
                  << std::setw(10) << w << "\n";
    }

    // ---------- Part 3: 近奇异位形下，伪逆 vs 阻尼最小二乘 ----------
    // 任务: 期望末端速度 v = (0, 0.05) m/s（主要是径向，正是快失去的方向）
    std::cout << "\n== Part 3: q2 = 0.1° 时求关节速度，目标 v=(0, 0.05) ==\n";
    double q2 = 0.1 * M_PI / 180.0;
    double s1 = std::sin(q1), c1 = std::cos(q1);
    double s12 = std::sin(q1 + q2), c12 = std::cos(q1 + q2);
    Matrix2d J;
    J << -l1*s1 - l2*s12, -l2*s12,
          l1*c1 + l2*c12,  l2*c12;
    Vector2d v(0.0, 0.05);

    // 伪逆（无阻尼）: q̇ = J⁺ v —— 奇异方向上增益 1/σ_min，速度爆炸
    JacobiSVD<Matrix2d> svd(J, ComputeFullU | ComputeFullV);
    Vector2d qd_pinv = svd.solve(v);
    // 阻尼最小二乘 (DLS): q̇ = (JᵀJ + λ²I)⁻¹ Jᵀ v
    double lambda = 0.1;
    Matrix2d JJt_damped = J.transpose() * J + lambda*lambda * Matrix2d::Identity();
    Vector2d qd_dls = JJt_damped.ldlt().solve(J.transpose() * v);

    std::cout << "伪逆解   q̇ = " << qd_pinv.transpose()
              << "   |q̇| = " << qd_pinv.norm() << " rad/s\n";
    std::cout << "DLS(λ=0.1) q̇ = " << qd_dls.transpose()
              << "   |q̇| = " << qd_dls.norm() << " rad/s\n";

    // 奇异方向解读: U 的最后一列 = 末端"失去"的任务方向
    //               V 的最后一列 = 产生不了末端运动的关节组合（零空间方向）
    std::cout << "失去的任务方向 (U 末列) = " << svd.matrixU().col(1).transpose() << "\n";
    std::cout << "零空间关节组合 (V 末列) = " << svd.matrixV().col(1).transpose() << "\n";
    return 0;
}