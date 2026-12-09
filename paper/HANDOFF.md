# 小论文图表与代码交接

## 建议使用的范围

这份材料适合论文中的“并联脚踝运动学建模与仿真验证”部分。方法基础是 Zhou 与 Tsagarakis（2018）的解析逆解、雅可比和 Newton 正解；本项目把原有自研连接点几何接入统一的 Python/C++ 解算器和双脚闭链 MuJoCo 模型。**替换几何参数及绘制曲线不是新的解算理论。**

建议选择 `results/paper/` 的图表和量化表。图1解释非线性电机映射，图2展示当前暂定仿真工作空间，图3展示动态仿真跟踪，图4补充初始化和假设参数误差的影响，图5对照 xcbot URDF 的关节限位与映射后的四个电机角范围，图6按电机 ±1.5 rad 反向展示二维关节可行域与中心矩形。每张图都提供 PDF 和 PNG。前四张的数值与图注见[自动生成的小论文摘要](../results/paper/paper_summary.md)，图5见[xcbot 限位说明](../results/paper/xcbot_joint_to_motor.md)，图6见[电机反推关节限位说明](../results/paper/motor_to_joint.md)。

## 最短复现流程

在 Ubuntu 安装 `cmake`、C++ 编译器、Eigen3 和 Python venv 后：

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements-validation.txt
./run_validation.sh
```

这一命令重新生成几何头、C++ 共享库、数学检查、MuJoCo 动态轨迹、常规报告、论文图和表。运行成功时 `results/metrics.json` 中 `all_checks_passed` 为 `true`。无显示器可使用 EGL；不需要交互窗口。前四张图单独重绘可运行 `venv/bin/python scripts/make_paper_figures.py`；图5、图6分别运行 `scripts/analyze_xcbot_limits.py` 与 `scripts/derive_joint_limits.py`。

几何唯一来源是 [ankle_geometry.json](../config/ankle_geometry.json)。改动后请重新执行完整验证，再取新的图和表。不要只替换论文中的数字而留着旧图。

当前暂定参数在该 JSON 的 `assumed_limits_rad`：Pitch ±0.8、Roll ±0.56、电机 ±1.5 rad。后续取得 CAD、编码器零位、真实电机止挡或球铰/碰撞约束后，先修改配置与相应约束模型，再运行 `./run_validation.sh`；图5、图6及指标 JSON 会随之重算。**不要把单轴 Pitch/Roll 极值直接拼成可达方框。**

## 结果的含义

- 2050 个位姿的 IK→FK 误差是**数学回环**；C++/Python 比较是同一方法的实现一致性。二者都不代表实机精度。
- 图3是固定小腿、四个主动电机的 MuJoCo 闭链动力学积分。质量、惯量、控制增益、角度和力矩限位均为仿真假设，足部无接触载荷。
- 图4左侧只比较同一个 Newton 求解器的冷启动和上一帧初始化，不能写成“新算法优于某论文”。
- 图4右侧的高斯扰动幅度是为了演示模型参数误差的影响；它不是样机加工公差、标定结果或可靠性区间。
- 右脚完全由左脚 Y 镜像生成。左右脚结果一致不能描述为两套独立实物实验。
- 图2的绿色区域是几何与**假设角度限位**共同得到的区域。尚未纳入机械止挡、球铰摆角、自碰撞、电机真实约束。
- xcbot v14 URDF 中 Pitch/Roll 均为 ±0.8 rad；URDF 使用串联关节表述，其四角不全满足当前并联几何。图5的电机区间是 IK 在可达姿态上的逐轴投影，来自约 0.066° 步长的扫描，**不是电机机械止挡**。原项目界面使用的 Roll ±0.4 rad 已改为当前仿真 Roll ±0.56 rad。
- 图6使用当前电机 ±1.5 rad 仿真/控制范围，并与候选 URDF 方框求交。Pitch、Roll 的单轴投影均为 ±0.8 rad，但不能组成全可达方框；保留 Pitch ±0.8 rad 时，双脚共同中心矩形的 Roll 半宽约 0.570 rad。配置取 ±0.56 rad 留出网格余量；双脚各 2001×2001 个网格点已验证。单独的电机限位仍允许足部翻转姿态，因此不能由此得到全局机械止挡。
- 项目负责人提出的曲柄设计约束是：Pitch=Roll=0 时电机角为零、曲柄向后近水平；电机转角不超过 ±90°，曲柄端点保持在电机轴后方。±1.5 rad 即 ±85.94°，更保守。现有 B0-A 向量零位偏离水平约 0.325°、0.231°；两种条件的对照指标见图6的 JSON。未取得实测电机限位、球铰摆角和碰撞数据前，不应把仿真数值写作实机机械限位。

如果后续取得 CAD 装配与编码器零位，应先核对模型几何、旋转方向和装配模式。如果取得台架日志，使用独立测量的足部 Pitch/Roll 比较 FK，注明采样频率、同步方法、测试姿态和载荷，再把图3的“仿真跟踪”与实机曲线分开陈述。

## 参考来源

- [Zhou and Tsagarakis, *On the Comprehensive Kinematics Analysis of a Humanoid Parallel Ankle Mechanism*, 2018](https://doi.org/10.1115/1.4040886)：本项目运动学方法基础。
- [RRGGZZ/parallel-ankle-sim](https://github.com/RRGGZZ/parallel-ankle-sim)：共享解算与仿真验证流程的参考。
- [RoboParty/roboparty_inference](https://github.com/Roboparty/roboparty_inference/blob/master/src/utils/decouple_rpo.cpp)：关节/电机位置、速度、力矩接口的参考。
- [IHMC joint-pair kinematics](https://github.com/ihmcrobotics/ihmc-robotics-tools/tree/develop/ihmc-robotics-tools/src/joint-kinematics/java/us/ihmc/robotics/kinematics/jointPair)：收敛控制、运行状态和传动映射的扩展参考。
- [Gepetto/toolbox-parallel-robots](https://github.com/Gepetto/toolbox-parallel-robots)：通用闭链对照方法的扩展参考。
- [MuJoCo equality/connect 文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-connect)：仿真闭链端点定义。

本仓库没有直接复制上面第三方项目的源文件。原始 STL 留在本机，未纳入 Git。项目尚未确定对外发布许可；若计划公开 GitHub 仓库，请项目负责人先核对几何与结果的公开范围，并选择许可方式。
