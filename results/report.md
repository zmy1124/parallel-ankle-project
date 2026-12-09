# 自研并联脚踝：可复现实验报告

生成时间（UTC）：2026-12-09T03:43:22.797009+00:00

## 参数与适用范围
几何坐标沿用项目原始 C++，右脚按 Y 镜像。旋转为 Ry(pitch)Rx(roll)。长度单位 m，角度 rad。
质量、惯量、限位、阻尼、控制增益均为仿真假设。固定小腿、无接触/碰撞；数值误差不是实机精度。

## 数学验证
- 位姿 2050，成功 2050，失败 0。
- fk_error_rad: {'max': 1.198730004148274e-11, 'rms': 1.3109220424015837e-12, 'median': 1.0547118733938987e-15}
- closure_error_m: {'max': 1.1102230246251565e-16, 'rms': 3.5723758825360165e-17, 'median': 2.7755575615628914e-17}
- jacobian_fd_error: {'max': 6.633182891846445e-09, 'rms': 4.772955791466586e-10, 'median': 3.4544300753225343e-10}
- condition: {'max': 6.573256526625184, 'rms': 1.7024953544615464, 'median': 1.6466445005089525}
- iterations: {'max': 9.0, 'rms': 4.580872214317099, 'median': 4.0}
- power_error_W: {'max': 1.7763568394002505e-15, 'rms': 4.841958415039394e-16, 'median': 4.440892098500626e-16}

C++/Python 最大差异（位置 rad，速度 rad/s，力矩 N·m）：[1.6653345369377348e-15, 5.329070518200751e-15, 1.7763568394002505e-14]

## xcbot 关节限位对照
xcbot v14 URDF 中左右脚 Pitch/Roll 均为 [-0.8, 0.8] rad；当前暂定仿真框为 Pitch [-0.8, 0.8]、Roll [-0.56, 0.56] rad，电机 [-1.5, 1.5] rad。原界面 Roll ±0.4 rad 已保留在 Git 历史中。详见 [映射区间](paper/xcbot_joint_to_motor.md)与[电机反推关节区域](paper/motor_to_joint.md)。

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
