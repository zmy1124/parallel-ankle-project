#include "CustomParallelAnkle.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include "AnkleGeometry.hpp"

// ================= 方向映射定义 =================
// 内部算法默认约定：
// - 电机转角(+) 导致曲柄上抬
// - Pitch(+)   导致脚尖下压
// - Roll(+)    导致左侧上抬
// 根据实际机械安装方向，通过映射系数(1.0或-1.0)进行坐标系适配

const double DIR_L_UPPER = ankle_geometry::direction[0]; // 左上电机方向映射：向上为负
const double DIR_L_LOWER = ankle_geometry::direction[1]; // 左下电机方向映射：向上为正
const double DIR_R_UPPER = ankle_geometry::direction[2]; // 右上电机方向映射：向上为正
const double DIR_R_LOWER = ankle_geometry::direction[3]; // 右下电机方向映射：向上为负

const double DIR_PITCH =  1.0;   // Pitch方向映射：脚尖向下为正
const double DIR_ROLL  = 1.0;   // Roll方向映射：向左倾为正
// ===============================================

/**
 * @brief 构造函数：初始化并联踝关节的几何参数
 *
 * 并联机构几何定义（每条腿包含2个分支）：
 * - ra: 电机旋转中心（固定于机架）
 * - rb_0: 曲柄末端点（初始位置，绕ra旋转）
 * - rc_0: 足部连接点（初始位置，随足部运动）
 * - rod_len: 推杆长度（恒定不变）
 *
 * 右腿参数通过Y轴镜像从左腿生成，实现左右对称
 */
CustomParallelAnkle::CustomParallelAnkle() {
    // ============ 左腿基准坐标 (单位: m) ============
    // 左腿上分支
    L_ra1 = Eigen::Vector3d(ankle_geometry::left[0]);     // 左踝上电机旋转中心
    L_rb1_0 = Eigen::Vector3d(ankle_geometry::left[1]); // 左踝上连杆与曲柄末端初始位置
    L_rc1_0 = Eigen::Vector3d(ankle_geometry::left[2]);   // 左踝上连杆与足部连接点初始位置

    // 左腿下分支
    L_ra2 = Eigen::Vector3d(ankle_geometry::left[3]);       // 左踝下电机旋转中心
    L_rb2_0 = Eigen::Vector3d(ankle_geometry::left[4]);  // 左踝下连杆与曲柄末端初始位置
    L_rc2_0 = Eigen::Vector3d(ankle_geometry::left[5]);    // 左踝下连杆与足部连接点初始位置

    // ============ 右腿镜像生成 ============
    // Y坐标取反实现左右对称，定义与左腿参数的镜像关系
    Eigen::Vector3d mirror(ankle_geometry::mirror);
    R_ra1 = L_ra1.cwiseProduct(mirror);
    R_rb1_0 = L_rb1_0.cwiseProduct(mirror);
    R_rc1_0 = L_rc1_0.cwiseProduct(mirror);

    R_ra2 = L_ra2.cwiseProduct(mirror);
    R_rb2_0 = L_rb2_0.cwiseProduct(mirror);
    R_rc2_0 = L_rc2_0.cwiseProduct(mirror);

    // ============ 计算恒定推杆长度 ============
    L_rod1_len = (L_rb1_0 - L_rc1_0).norm();
    L_rod2_len = (L_rb2_0 - L_rc2_0).norm();
    R_rod1_len = (R_rb1_0 - R_rc1_0).norm();
    R_rod2_len = (R_rb2_0 - R_rc2_0).norm();
}

/**
 * @brief 绕Y轴旋转的旋转矩阵
 * @param theta 旋转角度（弧度）
 * @return 3x3旋转矩阵
 *
 * 用于计算足部绕Y轴（Pitch轴）的旋转
 */
Eigen::Matrix3d CustomParallelAnkle::_Ry(double theta) const {
    Eigen::Matrix3d R;
    R << std::cos(theta), 0, std::sin(theta),
         0, 1, 0,
         -std::sin(theta), 0, std::cos(theta);
    return R;
}

/**
 * @brief 绕X轴旋转的旋转矩阵
 * @param theta 旋转角度（弧度）
 * @return 3x3旋转矩阵
 *
 * 用于计算足部绕X轴（Roll轴）的旋转
 */
Eigen::Matrix3d CustomParallelAnkle::_Rx(double theta) const {
    Eigen::Matrix3d R;
    R << 1, 0, 0,
         0, std::cos(theta), -std::sin(theta),
         0, std::sin(theta), std::cos(theta);
    return R;
}

/**
 * @brief 计算足部的复合旋转矩阵
 * @param pitch 俯仰角（绕Y轴）
 * @param roll 横滚角（绕X轴）
 * @return 3x3复合旋转矩阵
 *
 * 旋转顺序：先绕X轴旋转roll，再绕Y轴旋转pitch
 */
Eigen::Matrix3d CustomParallelAnkle::_foot_rot(double pitch, double roll) const {
    return _Ry(pitch) * _Rx(roll);
}

/**
 * @brief 单分支逆运动学求解：已知足部姿态求电机转角
 * @param pitch 足部俯仰角（弧度）
 * @param roll 足部横滚角（弧度）
 * @param ra 电机旋转中心坐标
 * @param rb_0 曲柄末端初始位置
 * @param rc_0 足部连接点初始位置
 * @param rod_len 推杆长度
 * @return 电机转角（弧度）
 *
 * 算法原理：几何法，将3D问题投影到XZ平面，利用余弦定理求解
 * 选择较小角度解作为结果（避免曲柄旋转超过180度）
 */
double CustomParallelAnkle::_solve_leg_ik(double pitch, double roll,
                                          const Eigen::Vector3d& ra,
                                          const Eigen::Vector3d& rb_0,
                                          const Eigen::Vector3d& rc_0,
                                          double rod_len) const {
    // 计算足部旋转后的连接点位置
    Eigen::Vector3d rc = _foot_rot(pitch, roll) * rc_0;

    // 向量定义：p = rc - ra, v = rb_0 - ra
    Eigen::Vector3d p = rc - ra;
    Eigen::Vector3d v = rb_0 - ra;

    // 投影到XZ平面进行求解
    double A = p.x() * v.x() + p.z() * v.z();  // 投影点积
    double B = p.x() * v.z() - p.z() * v.x();  // 叉积的Y分量
    double C = 0.5 * (p.squaredNorm() + v.squaredNorm() - rod_len * rod_len) - p.y() * v.y();
    double D = std::sqrt(A * A + B * B);

    // 检测是否可达（余弦定理约束）
    if (!std::isfinite(C) || !std::isfinite(D) || D < 1e-14)
        throw std::runtime_error("Degenerate/nonfinite IK input");
    if (std::abs(C / D) > 1.0 + 1e-12)
        throw std::runtime_error("Unreachable rod-length constraint");

    // 求解两个可能的角度解
    double alpha = std::atan2(B, A);
    double beta = std::acos(std::max(-1.0, std::min(1.0, C / D)));
    double th1 = std::remainder(alpha + beta, 2.0 * M_PI);
    double th2 = std::remainder(alpha - beta, 2.0 * M_PI);

    // 选择较小角度解
    return (std::abs(th1) < std::abs(th2)) ? th1 : th2;
}

/**
 * @brief 计算腿部雅可比矩阵（电机角度对关节角度的偏导数）
 * @param pitch 当前足部俯仰角
 * @param roll 当前足部横滚角
 * @param th1 上分支电机转角
 * @param th2 下分支电机转角
 * @param ra1, rb1_0, rc1_0 上分支几何参数
 * @param ra2, rb2_0, rc2_0 下分支几何参数
 * @return 2x2雅可比矩阵 Jc[2x2]，Jc(i,j) = d(th_i)/d(joint_j)
 *
 * 算法原理：基于虚功原理，利用几何约束计算偏导数
 * Jc(i,0) = d(th_i)/d(pitch), Jc(i,1) = d(th_i)/d(roll)
 */
Eigen::Matrix2d CustomParallelAnkle::_calc_leg_jac(double pitch, double roll, double th1, double th2,
                              const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0,
                              const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0) const {
    Eigen::Matrix2d Jc;
    Eigen::Matrix3d foot_rot = _foot_rot(pitch, roll);

    // 参数数组化便于循环处理
    const Eigen::Vector3d* ra_arr[2] = {&ra1, &ra2};
    const Eigen::Vector3d* rb0_arr[2] = {&rb1_0, &rb2_0};
    const Eigen::Vector3d* rc0_arr[2] = {&rc1_0, &rc2_0};
    double th_arr[2] = {th1, th2};

    for (int i = 0; i < 2; ++i) {
        // 计算曲柄末端当前位置
        Eigen::Vector3d rb = *ra_arr[i] + _Ry(th_arr[i]) * (*rb0_arr[i] - *ra_arr[i]);
        // 计算足部连接点当前位置
        Eigen::Vector3d rc = foot_rot * (*rc0_arr[i]);

        // 几何约束项：D = (rb-ra) x (rc-rb) · (0,1,0)
        double D = Eigen::Vector3d(0, 1, 0).dot((rb - *ra_arr[i]).cross(rc - rb));
        // 力臂向量
        Eigen::Vector3d K = rc.cross(rc - rb);

        // 避免除零
        if (std::abs(D) < 1e-12) throw std::runtime_error("Serial singularity");

        // 计算雅可比元素
        Jc(i, 0) = K.y() / D;  // 对pitch的偏导
        Jc(i, 1) = (K.x() * std::cos(pitch) - K.z() * std::sin(pitch)) / D;  // 对roll的偏导
    }
    return Jc;
}

/**
 * @brief 腿部正运动学求解：已知电机转角求足部姿态（牛顿-拉夫逊迭代）
 * @param th1 上分支电机转角
 * @param th2 下分支电机转角
 * @param ra1, rb1_0, rc1_0, rod1_len 上分支几何参数
 * @param ra2, rb2_0, rc2_0, rod2_len 下分支几何参数
 * @param pitch [in/out] 俯仰角（输入初始猜测，输出求解结果）
 * @param roll [in/out] 横滚角（输入初始猜测，输出求解结果）
 *
 * 算法原理：牛顿-拉夫逊迭代法，通过逆运动学预测和雅可比矩阵修正
 * 最多迭代60次，带回溯与步长限制，收敛阈值1e-11弧度
 */
void CustomParallelAnkle::_solve_leg_fk(double th1, double th2,
                   const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0, double rod1_len,
                   const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0, double rod2_len,
                   double& pitch, double& roll) const {
    if (!std::isfinite(th1) || !std::isfinite(th2) || std::abs(th1)>M_PI || std::abs(th2)>M_PI)
        throw std::runtime_error("Invalid home-assembly motor angles");
    auto residual = [&](double p, double r) {
        return Eigen::Vector2d(
            std::remainder(_solve_leg_ik(p,r,ra1,rb1_0,rc1_0,rod1_len)-th1,2*M_PI),
            std::remainder(_solve_leg_ik(p,r,ra2,rb2_0,rc2_0,rod2_len)-th2,2*M_PI));
    };
    for (int i=0;i<=60;++i) {
        Eigen::Vector2d err=residual(pitch,roll);
        if(err.norm()<1e-11) return;
        double t1=_solve_leg_ik(pitch,roll,ra1,rb1_0,rc1_0,rod1_len);
        double t2=_solve_leg_ik(pitch,roll,ra2,rb2_0,rc2_0,rod2_len);
        Eigen::Matrix2d J=_calc_leg_jac(pitch,roll,t1,t2,ra1,rb1_0,rc1_0,ra2,rb2_0,rc2_0);
        Eigen::FullPivLU<Eigen::Matrix2d> lu(J);
        if(!lu.isInvertible()) throw std::runtime_error("Parallel singularity");
        Eigen::Vector2d delta=lu.solve(err);
        if(delta.norm()>0.3) delta*=0.3/delta.norm();
        bool accepted=false;
        for(int line=0;line<14;++line) {
            double scale=std::pow(0.5,line),p=pitch-scale*delta[0],r=roll-scale*delta[1];
            try {
                if(residual(p,r).norm()<err.norm()) {pitch=p;roll=r;accepted=true;break;}
            } catch(const std::runtime_error&) { }
        }
        if(!accepted) throw std::runtime_error("FK line search failed");
    }
    throw std::runtime_error("FK did not converge");
}

/**
 * @brief 关节空间到电机空间的逆转换
 * @param s_in 关节空间输入（包含角度、角速度、力矩）
 * @return p_out 电机空间输出（包含角度、角速度、力矩）
 *
 * 输入输出对应关系：
 * s_in.q_a_s[0] → 左踝Pitch → p_out.q_a_p[0-1] 左右踝电机角度
 * s_in.q_a_s[1] → 左踝Roll  → p_out.q_a_p[0-1] 左右踝电机角度
 * s_in.q_a_s[2] → 右踝Pitch → p_out.q_a_p[2-3] 右踝电机角度
 * s_in.q_a_s[3] → 右踝Roll  → p_out.q_a_p[2-3] 右踝电机角度
 *
 * 转换流程：
 * 1. 方向映射转换到内部坐标系
 * 2. 调用逆运动学求解电机角度
 * 3. 通过雅可比矩阵计算速度映射
 * 4. 通过雅可比转置求逆计算力矩映射
 */
MotorSpace CustomParallelAnkle::s_to_p(const JointSpace& s_in) const {
    MotorSpace p_out;

    // ============ 步骤1：方向映射转换到内部坐标系 ============
    double L_p_int = s_in.q_a_s[0] * DIR_PITCH;  // 左踝Pitch
    double L_r_int = s_in.q_a_s[1] * DIR_ROLL;   // 左踝Roll
    double R_p_int = s_in.q_a_s[2] * DIR_PITCH;  // 右踝Pitch
    double R_r_int = s_in.q_a_s[3] * DIR_ROLL;   // 右踝Roll

    // ============ 步骤2：逆运动学求解电机角度 ============
    double L_th1 = _solve_leg_ik(L_p_int, L_r_int, L_ra1, L_rb1_0, L_rc1_0, L_rod1_len);
    double L_th2 = _solve_leg_ik(L_p_int, L_r_int, L_ra2, L_rb2_0, L_rc2_0, L_rod2_len);
    double R_th1 = _solve_leg_ik(R_p_int, R_r_int, R_ra1, R_rb1_0, R_rc1_0, R_rod1_len);
    double R_th2 = _solve_leg_ik(R_p_int, R_r_int, R_ra2, R_rb2_0, R_rc2_0, R_rod2_len);

    // 方向映射回外部坐标系
    p_out.q_a_p[0] = L_th1 * DIR_L_UPPER;
    p_out.q_a_p[1] = L_th2 * DIR_L_LOWER;
    p_out.q_a_p[2] = R_th1 * DIR_R_UPPER;
    p_out.q_a_p[3] = R_th2 * DIR_R_LOWER;

    // ============ 步骤3：雅可比矩阵计算速度映射 ============
    Eigen::Matrix2d Jc_L = _calc_leg_jac(L_p_int, L_r_int, L_th1, L_th2,
                                         L_ra1, L_rb1_0, L_rc1_0, L_ra2, L_rb2_0, L_rc2_0);
    Eigen::Matrix2d Jc_R = _calc_leg_jac(R_p_int, R_r_int, R_th1, R_th2,
                                         R_ra1, R_rb1_0, R_rc1_0, R_ra2, R_rb2_0, R_rc2_0);

    // 速度转换：v_p = Jc * v_s
    Eigen::Vector2d v_p_L = Jc_L * Eigen::Vector2d(s_in.qdot_a_s[0]*DIR_PITCH, s_in.qdot_a_s[1]*DIR_ROLL);
    Eigen::Vector2d v_p_R = Jc_R * Eigen::Vector2d(s_in.qdot_a_s[2]*DIR_PITCH, s_in.qdot_a_s[3]*DIR_ROLL);

    p_out.qdot_a_p[0] = v_p_L(0) * DIR_L_UPPER;
    p_out.qdot_a_p[1] = v_p_L(1) * DIR_L_LOWER;
    p_out.qdot_a_p[2] = v_p_R(0) * DIR_R_UPPER;
    p_out.qdot_a_p[3] = v_p_R(1) * DIR_R_LOWER;

    // ============ 步骤4：力矩映射（力对偶原理） ============
    Eigen::Vector2d tau_s_L(s_in.tor_a_s[0]*DIR_PITCH, s_in.tor_a_s[1]*DIR_ROLL);
    Eigen::Vector2d tau_s_R(s_in.tor_a_s[2]*DIR_PITCH, s_in.tor_a_s[3]*DIR_ROLL);
    Eigen::Vector2d tau_p_L, tau_p_R;

    // 力矩转换：tau_p = Jc^(-T) * tau_s（考虑奇异点处理）
    if (std::abs(Jc_L.determinant()) > 1e-6)
        tau_p_L = Jc_L.transpose().inverse() * tau_s_L;
    else
        throw std::runtime_error("Singular velocity/torque mapping");

    if (std::abs(Jc_R.determinant()) > 1e-6)
        tau_p_R = Jc_R.transpose().inverse() * tau_s_R;
    else
        throw std::runtime_error("Singular velocity/torque mapping");

    p_out.tor_a_p[0] = tau_p_L(0) * DIR_L_UPPER;
    p_out.tor_a_p[1] = tau_p_L(1) * DIR_L_LOWER;
    p_out.tor_a_p[2] = tau_p_R(0) * DIR_R_UPPER;
    p_out.tor_a_p[3] = tau_p_R(1) * DIR_R_LOWER;

    return p_out;
}

/**
 * @brief 电机空间到关节空间的正转换
 * @param p_in 电机空间输入（包含角度、角速度、力矩）
 * @return s_out 关节空间输出（包含角度、角速度、力矩）
 *
 * 输入输出对应关系：
 * p_in.q_a_p[0-1] → 左踝电机角度 → s_out.q_a_s[0-1] 左踝Pitch/Roll
 * p_in.q_a_p[2-3] → 右踝电机角度 → s_out.q_a_s[2-3] 右踝Pitch/Roll
 *
 * 转换流程：
 * 1. 方向映射转换到内部坐标系
 * 2. 调用正运动学（牛顿-拉夫逊迭代）求解关节角度
 * 3. 通过雅可比矩阵逆计算速度映射
 * 4. 通过雅可比转置计算力矩映射
 */
JointSpace CustomParallelAnkle::p_to_s(const MotorSpace& p_in) const {
    JointSpace s_out;

    // ============ 步骤1：方向映射转换到内部坐标系 ============
    double L_th1_int = p_in.q_a_p[0] * DIR_L_UPPER;
    double L_th2_int = p_in.q_a_p[1] * DIR_L_LOWER;
    double R_th1_int = p_in.q_a_p[2] * DIR_R_UPPER;
    double R_th2_int = p_in.q_a_p[3] * DIR_R_LOWER;

    // ============ 步骤2：正运动学求解关节角度（牛顿-拉夫逊迭代） ============
    double L_p_int = 0.0, L_r_int = 0.0, R_p_int = 0.0, R_r_int = 0.0;
    _solve_leg_fk(L_th1_int, L_th2_int, L_ra1, L_rb1_0, L_rc1_0, L_rod1_len,
                  L_ra2, L_rb2_0, L_rc2_0, L_rod2_len, L_p_int, L_r_int);
    _solve_leg_fk(R_th1_int, R_th2_int, R_ra1, R_rb1_0, R_rc1_0, R_rod1_len,
                  R_ra2, R_rb2_0, R_rc2_0, R_rod2_len, R_p_int, R_r_int);

    // 方向映射回外部坐标系
    s_out.q_a_s[0] = L_p_int * DIR_PITCH;
    s_out.q_a_s[1] = L_r_int * DIR_ROLL;
    s_out.q_a_s[2] = R_p_int * DIR_PITCH;
    s_out.q_a_s[3] = R_r_int * DIR_ROLL;

    // ============ 步骤3：雅可比矩阵逆计算速度映射 ============
    Eigen::Matrix2d Jc_L = _calc_leg_jac(L_p_int, L_r_int, L_th1_int, L_th2_int,
                                         L_ra1, L_rb1_0, L_rc1_0, L_ra2, L_rb2_0, L_rc2_0);
    Eigen::Matrix2d Jc_R = _calc_leg_jac(R_p_int, R_r_int, R_th1_int, R_th2_int,
                                         R_ra1, R_rb1_0, R_rc1_0, R_ra2, R_rb2_0, R_rc2_0);

    Eigen::Vector2d v_p_L(p_in.qdot_a_p[0]*DIR_L_UPPER, p_in.qdot_a_p[1]*DIR_L_LOWER);
    Eigen::Vector2d v_p_R(p_in.qdot_a_p[2]*DIR_R_UPPER, p_in.qdot_a_p[3]*DIR_R_LOWER);
    Eigen::Vector2d v_s_L, v_s_R;

    // 速度转换：v_s = Jc^(-1) * v_p（考虑奇异点处理）
    if (std::abs(Jc_L.determinant()) > 1e-6)
        v_s_L = Jc_L.inverse() * v_p_L;
    else
        throw std::runtime_error("Singular velocity/torque mapping");

    if (std::abs(Jc_R.determinant()) > 1e-6)
        v_s_R = Jc_R.inverse() * v_p_R;
    else
        throw std::runtime_error("Singular velocity/torque mapping");

    s_out.qdot_a_s[0] = v_s_L(0) * DIR_PITCH;
    s_out.qdot_a_s[1] = v_s_L(1) * DIR_ROLL;
    s_out.qdot_a_s[2] = v_s_R(0) * DIR_PITCH;
    s_out.qdot_a_s[3] = v_s_R(1) * DIR_ROLL;

    // ============ 步骤4：力矩映射（力对偶原理） ============
    // 力矩转换：tau_s = Jc^T * tau_p
    Eigen::Vector2d tau_p_L(p_in.tor_a_p[0]*DIR_L_UPPER, p_in.tor_a_p[1]*DIR_L_LOWER);
    Eigen::Vector2d tau_p_R(p_in.tor_a_p[2]*DIR_R_UPPER, p_in.tor_a_p[3]*DIR_R_LOWER);
    Eigen::Vector2d tau_s_L = Jc_L.transpose() * tau_p_L;
    Eigen::Vector2d tau_s_R = Jc_R.transpose() * tau_p_R;

    s_out.tor_a_s[0] = tau_s_L(0) * DIR_PITCH;
    s_out.tor_a_s[1] = tau_s_L(1) * DIR_ROLL;
    s_out.tor_a_s[2] = tau_s_R(0) * DIR_PITCH;
    s_out.tor_a_s[3] = tau_s_R(1) * DIR_ROLL;

    return s_out;
}
