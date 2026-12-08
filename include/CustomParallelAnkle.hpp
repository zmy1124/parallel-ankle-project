/**
 * @file CustomParallelAnkle.hpp
 * @brief 并联踝关节机器人运动学求解器头文件
 *
 * 本文件定义了并联踝关节的核心数据结构和类接口，实现关节空间与电机空间的双向转换。
 * 每个脚踝采用2自由度并联机构设计，包含2个电机驱动分支。
 *
 * 坐标系约定：
 * - X轴：向前（行走方向）
 * - Y轴：向左（人体左侧）
 * - Z轴：向上（垂直地面）
 *
 * 方向约定：
 * - Pitch(+)：脚尖向下（跖屈）
 * - Roll(+)：+Y 一侧上抬
 * - 电机转角(+)：曲柄上抬
 */

#ifndef CUSTOM_PARALLEL_ANKLE_HPP
#define CUSTOM_PARALLEL_ANKLE_HPP

#include <Eigen/Dense>
#include <array>

// =========================================================
// 电机空间 (Motor Space - p)
// 描述4个电机的状态，索引对应物理安装位置
// =========================================================
struct MotorSpace {
    std::array<double, 4> q_a_p;    // 电机角度 (rad)
    std::array<double, 4> qdot_a_p; // 电机角速度 (rad/s)
    std::array<double, 4> tor_a_p;  // 电机输出力矩 (Nm)

    /**
     * 索引映射表：
     * [0]: 左踝上电机 (Left Upper)  - 向上为负，向下为正
     * [1]: 左踝下电机 (Left Lower)  - 向上为正，向下为负
     * [2]: 右踝上电机 (Right Upper) - 向上为正，向下为负
     * [3]: 右踝下电机 (Right Lower) - 向上为负，向下为正
     */
};

// =========================================================
// 关节空间 (Joint Space - s)
// 描述左右脚踝的运动学状态（角度、速度、力矩）
// =========================================================
struct JointSpace {
    std::array<double, 4> q_a_s;    // 关节角度 (rad)
    std::array<double, 4> qdot_a_s; // 关节角速度 (rad/s)
    std::array<double, 4> tor_a_s;  // 关节期望力矩 (Nm)

    /**
     * 索引映射表：
     * [0]: 左踝 Pitch - 脚尖向下为正（跖屈）
     * [1]: 左踝 Roll  - +Y 一侧上抬为正
     * [2]: 右踝 Pitch - 脚尖向下为正（跖屈）
     * [3]: 右踝 Roll  - +Y 一侧上抬为正
     */
};

/**
 * @class CustomParallelAnkle
 * @brief 并联踝关节运动学求解器类
 *
 * 实现并联踝关节的正逆运动学求解、雅可比矩阵计算和力/力矩转换。
 * 支持关节空间与电机空间的双向坐标转换。
 */
class CustomParallelAnkle {
public:
    /**
     * @brief 构造函数
     *
     * 初始化并联踝关节的几何参数，包括：
     * - 左右腿各2个分支的运动学参数（ra, rb_0, rc_0）
     * - 恒定推杆长度计算
     * - 右腿参数通过Y轴镜像从左腿生成
     */
    CustomParallelAnkle();
    // Invalid/unreachable/singular/nonconvergent input throws std::runtime_error.

    /**
     * @brief 关节空间到电机空间的逆转换（逆运动学）
     * @param s_in 关节空间输入（包含角度、角速度、力矩）
     * @return 电机空间输出（包含角度、角速度、力矩）
     *
     * 转换流程：
     * 1. 方向映射转换到内部坐标系
     * 2. 调用逆运动学求解电机角度
     * 3. 通过雅可比矩阵计算速度映射
     * 4. 通过雅可比转置求逆计算力矩映射
     */
    MotorSpace s_to_p(const JointSpace& s_in) const;

    /**
     * @brief 电机空间到关节空间的正转换（正运动学）
     * @param p_in 电机空间输入（包含角度、角速度、力矩）
     * @return 关节空间输出（包含角度、角速度、力矩）
     *
     * 转换流程：
     * 1. 方向映射转换到内部坐标系
     * 2. 调用正运动学（牛顿-拉夫逊迭代）求解关节角度
     * 3. 通过雅可比矩阵逆计算速度映射
     * 4. 通过雅可比转置计算力矩映射
     */
    JointSpace p_to_s(const MotorSpace& p_in) const;

private:
    // ==================== 真实机械参数 ====================
    // 腿部并联机构几何参数：每条腿包含2个分支（上/下）
    // 几何定义：
    // - ra: 电机旋转中心（固定于机架）
    // - rb_0: 曲柄末端点（初始位置，绕ra旋转）
    // - rc_0: 足部连接点（初始位置，随足部运动）
    // - rod_len: 推杆长度（恒定不变）
    // ======================================================

    // 左腿参数
    Eigen::Vector3d L_ra1, L_rb1_0, L_rc1_0; // 左腿上分支
    Eigen::Vector3d L_ra2, L_rb2_0, L_rc2_0; // 左腿下分支
    double L_rod1_len, L_rod2_len;           // 左腿推杆长度

    // 右腿参数（通过Y轴镜像从左腿生成）
    Eigen::Vector3d R_ra1, R_rb1_0, R_rc1_0; // 右腿上分支
    Eigen::Vector3d R_ra2, R_rb2_0, R_rc2_0; // 右腿下分支
    double R_rod1_len, R_rod2_len;           // 右腿推杆长度

    // ==================== 内部数学函数 ====================

    /**
     * @brief 绕Y轴旋转的旋转矩阵
     * @param theta 旋转角度（弧度）
     * @return 3x3旋转矩阵
     */
    Eigen::Matrix3d _Ry(double theta) const;

    /**
     * @brief 绕X轴旋转的旋转矩阵
     * @param theta 旋转角度（弧度）
     * @return 3x3旋转矩阵
     */
    Eigen::Matrix3d _Rx(double theta) const;

    /**
     * @brief 计算足部的复合旋转矩阵
     * @param pitch 俯仰角（绕Y轴）
     * @param roll 横滚角（绕X轴）
     * @return 3x3复合旋转矩阵
     */
    Eigen::Matrix3d _foot_rot(double pitch, double roll) const;

    /**
     * @brief 单分支逆运动学求解
     * @param pitch 足部俯仰角
     * @param roll 足部横滚角
     * @param ra 电机旋转中心
     * @param rb_0 曲柄末端初始位置
     * @param rc_0 足部连接点初始位置
     * @param rod_len 推杆长度
     * @return 电机转角（弧度）
     */
    double _solve_leg_ik(double pitch, double roll,
                         const Eigen::Vector3d& ra,
                         const Eigen::Vector3d& rb_0,
                         const Eigen::Vector3d& rc_0,
                         double rod_len) const;

    /**
     * @brief 计算腿部雅可比矩阵
     * @param pitch 当前足部俯仰角
     * @param roll 当前足部横滚角
     * @param th1 上分支电机转角
     * @param th2 下分支电机转角
     * @param ra1, rb1_0, rc1_0 上分支几何参数
     * @param ra2, rb2_0, rc2_0 下分支几何参数
     * @return 2x2雅可比矩阵 Jc[i,j] = d(th_i)/d(joint_j)
     */
    Eigen::Matrix2d _calc_leg_jac(double pitch, double roll, double th1, double th2,
                                  const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0,
                                  const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0) const;

    /**
     * @brief 腿部正运动学求解（牛顿-拉夫逊迭代）
     * @param th1 上分支电机转角
     * @param th2 下分支电机转角
     * @param ra1, rb1_0, rc1_0, rod1_len 上分支几何参数
     * @param ra2, rb2_0, rc2_0, rod2_len 下分支几何参数
     * @param pitch [in/out] 俯仰角（输入初始猜测，输出求解结果）
     * @param roll [in/out] 横滚角（输入初始猜测，输出求解结果）
     */
    void _solve_leg_fk(double th1, double th2,
                       const Eigen::Vector3d& ra1, const Eigen::Vector3d& rb1_0, const Eigen::Vector3d& rc1_0, double rod1_len,
                       const Eigen::Vector3d& ra2, const Eigen::Vector3d& rb2_0, const Eigen::Vector3d& rc2_0, double rod2_len,
                       double& pitch, double& roll) const;
};

#endif // CUSTOM_PARALLEL_ANKLE_HPP
