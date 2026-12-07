#include "CustomParallelAnkle.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>

void print_test(double pitch_deg, double roll_deg) {
    CustomParallelAnkle ankle;
    JointSpace s_in;

    // 将角度转换为弧度
    double pitch_rad = pitch_deg * M_PI / 180.0;
    double roll_rad  = roll_deg * M_PI / 180.0;

    // 赋值给左右脚同样的测试角度
    s_in.q_a_s = {pitch_rad, roll_rad, pitch_rad, roll_rad};
    // 赋一个基准速度和力矩作为测试
    s_in.qdot_a_s = {0.5, 0.2, 0.5, 0.2};
    s_in.tor_a_s = {10.0, 5.0, 10.0, 5.0};

    // 1. 逆向解算 (s -> p)
    MotorSpace p_out = ankle.s_to_p(s_in);

    // 2. 正向验证 (p -> s)
    JointSpace s_recover = ankle.p_to_s(p_out);

    // 把恢复出的弧度转换回角度
    double recv_pitch_L = s_recover.q_a_s[0] * 180.0 / M_PI;
    double recv_roll_L  = s_recover.q_a_s[1] * 180.0 / M_PI;

    // 打印格式化输出
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "========================================================\n";
    std::cout << "[输入目标] Pitch: " << std::setw(7) << pitch_deg << "°, Roll: " << std::setw(7) << roll_deg << "°\n";
    std::cout << "--------------------------------------------------------\n";
    std::cout << "[逆解 Motor (rad)] 左踝上: " << std::setw(8) << p_out.q_a_p[0]
              << " | 左踝下: " << std::setw(8) << p_out.q_a_p[1] << "\n"
              << "                   右踝上: " << std::setw(8) << p_out.q_a_p[2]
              << " | 右踝下: " << std::setw(8) << p_out.q_a_p[3] << "\n";
    std::cout << "--------------------------------------------------------\n";
    std::cout << "[闭环验证] 恢复 Pitch: " << std::setw(7) << recv_pitch_L << "° (误差: "
              << std::scientific << std::abs(recv_pitch_L - pitch_deg) << ")\n"
              << "           恢复 Roll:  " << std::fixed << std::setw(7) << recv_roll_L << "° (误差: "
              << std::scientific << std::abs(recv_roll_L - roll_deg) << ")\n";
}

int main() {
    std::cout << "开始进行机器人脚踝 并联解算 多角度测试\n";
    std::cout << "说明：左右腿电机方向已按照用户规则独立映射。\n\n";

    // 测试用的角度序列 (度)
    std::vector<double> test_angles = {0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0, 20.0, -20.0};

    // 遍历 Pitch 和 Roll 的组合
    for (double pitch : test_angles) {
        for (double roll : {0.0, 10.0, -10.0, 20.0, -20.0}) { // 挑选几个代表性的 Roll 搭配测试
            print_test(pitch, roll);
        }
    }

    std::cout << "\n所有穷举测试完毕！此输出仅为冒烟检查；完整量化结果请运行 scripts/run_validation.py。" << std::endl;
    return 0;
}
