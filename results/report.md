# 自研并联脚踝：可复现实验报告

生成时间（UTC）：2026-12-08T09:39:33.969477+00:00

## 参数与适用范围
几何坐标沿用项目原始 C++，右脚按 Y 镜像。旋转为 Ry(pitch)Rx(roll)。长度单位 m，角度 rad。
质量、惯量、限位、阻尼、控制增益均为仿真假设。固定小腿、无接触/碰撞；数值误差不是实机精度。

## 数学验证
- 位姿 2050，成功 2050，失败 0。
- fk_error_rad: {'max': 1.027983254076048e-11, 'rms': 1.4520150167740257e-12, 'median': 1.1505637413248347e-15}
- closure_error_m: {'max': 1.1102230246251565e-16, 'rms': 3.5369604657561785e-17, 'median': 2.7755575615628914e-17}
- jacobian_fd_error: {'max': 1.2474028476816557e-09, 'rms': 4.134831089297784e-10, 'median': 3.5485892002640185e-10}
- condition: {'max': 2.132922277602883, 'rms': 1.6287405420862715, 'median': 1.6103058623885453}
- iterations: {'max': 6.0, 'rms': 4.2952043592598566, 'median': 4.0}
- power_error_W: {'max': 1.7763568394002505e-15, 'rms': 4.851882505006484e-16, 'median': 2.220446049250313e-16}

C++/Python 最大差异（位置 rad，速度 rad/s，力矩 N·m）：[1.5543122344752192e-15, 1.7763568394002505e-15, 1.7763568394002505e-14]

## xcbot 关节限位对照
xcbot v14 URDF 中左右脚 Pitch/Roll 均为 [-0.8, 0.8] rad；原项目演示框为 Pitch ±0.8、Roll ±0.4 rad，电机 ±1.5 rad 也是仿真假设。详见 [映射区间](paper/xcbot_joint_to_motor.md)。

## 物理仿真
角度由电机 PD 驱动闭链获得，不直接写入足部关节位置。1 kHz 积分，200 Hz CSV，首 1 s 不计入指标。

| 轨迹 | 左 Pitch RMSE (°) | 左 Roll RMSE (°) | 最大端点误差 (m) | 最大电机力矩 (N·m) |
|---|---:|---:|---:|---:|
| pitch | 0.108496 | 0.011815 | 1.865e-07 | 0.731387 |
| roll | 0.031568 | 0.089613 | 1.782e-07 | 0.471150 |
| coupled | 0.142864 | 0.166896 | 4.640e-07 | 1.568433 |
| boundary | 0.140911 | 0.129226 | 4.084e-07 | 1.463836 |

完整的左右脚、编码器 FK 对照、饱和率及 warning 见 [metrics.json](metrics.json)。

## 重要修复
- 原 XML connect anchor 使用了全局坐标；MuJoCo 实际按 body1 局部坐标解释。改成实际端点 site1/site2。
- 原 Python 交互调用了不存在的 s_to_p；已补齐 FK/Jacobian/QVT。
- 将外部电机方向写进 MuJoCo 电机轴；不会将外部编码器角度误当内部 +Y 角度。
- 不可达输入和未收敛 FK 显式报错，不再回退为零角度。
- 配置 JSON 是 Python/C++/MJCF 共同参数来源；C++ 头文件由 CMake 生成。

## 复现
在项目根目录运行 `./run_validation.sh`；桌面交互 `./run_interactive.sh`。

## 参考
- https://doi.org/10.1115/1.4040886
- https://github.com/RRGGZZ/parallel-ankle-sim
- https://github.com/Roboparty/roboparty_inference/blob/master/src/utils/decouple_rpo.cpp
- https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-connect
