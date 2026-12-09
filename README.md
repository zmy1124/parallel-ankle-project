# 自研人形机器人并联脚踝：解算与仿真验证

本项目沿用已有自研机构的连接点坐标，将 Zhou / Tsagarakis（2018）的解析逆解、几何雅可比和 Newton–Raphson 正解接入双脚 MuJoCo 闭链模型，并导出可复现的数值与动力学结果。

- **查看结果**：[可视化报告](results/report.html)、[中文实验报告](results/report.md)、[真实仿真动画](results/simulation.gif)。
- **小论文素材**：[论文图（PDF/PNG）和可引用数据](results/paper/paper_summary.md)、[xcbot 关节限位到电机范围](results/paper/xcbot_joint_to_motor.md)、[电机范围反推关节可行域](results/paper/motor_to_joint.md)、[交接说明](paper/HANDOFF.md)。图表由 `scripts/make_paper_figures.py`、`scripts/analyze_xcbot_limits.py` 与 `scripts/derive_joint_limits.py` 生成。
- **重新生成全部结果**：在本目录运行 `./run_validation.sh`。
- **桌面交互**：运行 `./run_interactive.sh`。会打开 MuJoCo 视窗和滑块面板。
- **无窗口演示**：`./run_interactive.sh --headless --duration 2`。

本机原始源码和 XML 的备份在 `backup/before_validation/`（不入库）；仓库保留可复现的源码和模型。新版本使用 `build_validation/`，不依赖旧 `build/`。

## 1. 几何来源与统一配置

唯一参数来源为 [config/ankle_geometry.json](config/ankle_geometry.json)。当前几何逐项沿用原始 `src/CustomParallelAnkle.cpp`，未重新测量或假造 CAD 参数。右脚将所有点的 Y 坐标取反。

下表单位 **mm**；实际 JSON 和计算使用 **m**。

| 左脚分支 | A：电机中心 | B0：零位曲柄端 | C0：零位足部连接点 |
|---|---|---|---|
| 上分支 | (-3, -43, 276.68) | (-57.64, -53, 276.37) | (-54.64, -37.48, 0) |
| 下分支 | (6, 43, 163.68) | (-60.89, 53, 163.41) | (-54.64, 37.48, 0) |

由上述点计算：

| 参数 | 上分支 | 下分支 |
|---|---:|---:|
| 推杆长度 `norm(B0-C0)` | 276.82168864 mm | 164.26430227 mm |
| 曲柄三维端点距离 `norm(B0-A)` | 55.54840862 mm | 67.63390422 mm |
| 曲柄绕 Y 轴的有效旋转半径 | 54.64087939 mm | 66.89054492 mm |

三维端点距离与旋转半径不同，因为曲柄端存在 Y 偏置。不能将所有机构尺寸简化成两个杆长。

修改几何后运行 `./run_validation.sh`，CMake 自动重新生成 C++ 几何头文件，Python 直接读取 JSON，MJCF 由同一配置生成。请保留米和弧度单位。

## 2. 坐标、解分支和速度/力矩

- 固定坐标：X 向前，Y 向左，Z 向上；原点为足部两转轴交点。
- 关节数组始终是 `[pitch, roll]`，旋转矩阵 `R = Ry(pitch) @ Rx(roll)`。
- Pitch 正方向脚尖下压；Roll 正方向使 +Y 一侧抬起。左右脚均使用同一右手坐标定义，不混用左右脚“内翻”名称。
- `theta` 为数学内部绕 +Y 的曲柄角；`m` 为物理编码器坐标。
- `m = S theta`，左脚 `S = diag(-1,+1)`，右脚 `S = diag(+1,-1)`。MuJoCo 电机轴也使用对应符号，因此执行器直接接收物理电机空间量。

每个分支满足：

```text
B_i(theta_i) = A_i + Ry(theta_i) (B_i0 - A_i)
C_i(q)       = Ry(pitch) Rx(roll) C_i0
|C_i(q) - B_i(theta_i)|² = L_i²
```

展开后是 `a cos(theta) + b sin(theta) = c`，给出两组解析候选解。当前选择包络到 `[-pi,pi]` 后离零位较近的曲柄分支，针对零位装配模式；不是枚举所有正解装配模式的通用求解器。报告中的工作区域经过独立的冷启动 FK 验证。

```text
m = IK(q)
J = d(m)/d(q)
dm = J dq
τ_joint = Jᵀ τ_motor
τ_motor = solve(Jᵀ, τ_joint)
```

FK 按论文思路迭代 `q <- q - solve(J, IK(q)-m)`，并增加步长限制与回溯。Python 可传入上一帧的 `initial`；C++ 兼容旧接口，以零位冷启动。FK 收敛阈值为电机角残差范数 `<1e-11 rad`，最多 60 次更新。

不可达、非有限输入、奇异和不收敛现在显式报错。C++ 抛出 `std::runtime_error`；C 接口返回非零状态；Python 抛出 `KinematicsError`。调用方应处理错误，不能将失败结果当作有效零角度。

## 3. 仿真含义与假设

模型是**双脚独立固定小腿台架**，每脚两条 RSS 分支与一个 Pitch/Roll 万向节；四个电机产生力矩，足部关节没有直接执行器。运动通过 `mj_step` 积分，不在运行中将目标姿态写进 `qpos`。

| 参数 | 当前值 | 来源/说明 |
|---|---|---|
| 足部质量 | 0.3 kg | 沿用原模型，未标定 |
| 足部惯量 | diag(0.001, 0.001, 0.001) kg·m² | 沿用原模型，未标定 |
| 曲柄 / 推杆质量 | 0.2 / 0.05 kg | 沿用原模型，未标定 |
| 足部重心 | (-0.02, 0, -0.01) m | 沿用原模型，未标定 |
| 曲柄/推杆重心 | 相应两端点中点 | 明示的均匀杆近似 |
| Pitch / Roll 暂定仿真限位 | ±0.8 / ±0.56 rad | Pitch 沿用 xcbot URDF；Roll 是按电机 ±1.5 rad 映射得到的保守矩形，不是已确认机械止挡 |
| 电机角度范围 | ±1.5 rad | 沿用原 control range，即 ±85.94°；未测得真实机械止挡 |
| 电机力矩限制 | ±20 N·m | 新增的示例仿真假设 |
| 电机 PD | Kp=250 N·m/rad，Kd=5 N·m·s/rad | 仿真控制设置，包含期望速度前馈 |
| 积分 / 日志 | 1 kHz / 200 Hz | `implicitfast` + Newton 约束求解 |
| 约束参数 | solref=(0.002,1)，solimp=(0.999,0.9999,0.001) | 有限刚度的数值闭链约束 |

当前不包含接触、自碰撞、关节止挡、齿隙、结构弹性、编码器噪声或制造误差。固定小腿也不是全身承重工况。因此，不应把约 `1e-11 rad` 的数学一致性误差或亚微米的数值闭链残差当作实机精度。电机力矩结果是该假设台架的需求，不是机器人承载能力。

**与 xcbot 的关节限位对照：**`xcbot_ws/src/xcbot_kinematics/urdf/xcbot_v14.urdf` 中左右脚 Pitch、Roll 均为 `[-0.8,0.8] rad`，轴方向分别为 +Y、+X。当前自动测试、交互滑块和仿真分析采用 Pitch ±0.8、Roll ±0.56 rad；旧界面 Roll ±0.4 rad 保留在 Git 历史中。电机 ±1.5 rad 仍是原项目控制范围。xcbot 的整个关节角矩形包含解析 IK 不可达点和超出假设电机角度范围的点。[图5与四电机区间](results/paper/xcbot_joint_to_motor.md)给出正向映射。仓库保存了 URDF 限位值及来源哈希，克隆后无需依赖 xcbot 工作区即可重算。

按电机 ±1.5 rad 与当前几何反推到 URDF 方框后，两个关节的**逐轴投影**仍为 ±0.8 rad，但边角并非全部可行；见[图6与双脚共同的可行矩形](results/paper/motor_to_joint.md)。保持 Pitch ±0.8 rad 时，Roll 的中心矩形边界约为 ±0.570 rad，当前配置取 ±0.56 rad 留出网格余量。项目负责人提出的“电机零位对应曲柄向后水平、转角不超过 ±90° 且曲柄始终在后半平面”是更宽的机构设计条件，单独列作对照；±1.5 rad = ±85.94°。现有 B0-A 坐标使上、下曲柄零位偏离水平约 0.325°、0.231°。没有改写 xcbot URDF，也没有将这些数值称为实机机械止挡。

现有 `model/meshes/*.STL` 未提供可靠的装配变换和质量属性，未将其强行配准；可视化采用与连接点严格一致的杆件和足板示意模型。

## 4. 四组轨迹与量化检查

初始 1 s 使用平滑幅值启动，每组默认 8 s；统计排除启动阶段。右脚 Pitch 与左脚相同，Roll 取反形成镜像。

| 轨迹 | Pitch 幅值/频率 | Roll 幅值/频率 |
|---|---|---|
| pitch | 15° / 0.3 Hz | 0° |
| roll | 0° | 10° / 0.3 Hz |
| coupled | 20° / 0.3 Hz | 12° / 0.45 Hz |
| boundary | 40° / 0.15 Hz | 20° / 0.225 Hz |

`boundary` 仅表示接近**假设的操作角度框**，不表示触碰真实机械边界。

验证覆盖：

1. 左右脚各 41×25 个位姿：IK→FK 冷启动误差、真实杆长闭合误差、雅可比中心差分误差、条件数、迭代次数。
2. 300 个固定随机种子的左右脚样本：C++/Python 位置、速度、力矩对照；C++ 正逆转换回环。
3. 虚功一致性：`τ_joint·dq = τ_motor·dm`。
4. 6,390 个扩大范围的网格节点：几何可达、假设限位、雅可比条件数；不含碰撞判定。
5. 非零足部姿态下，MuJoCo 的曲柄/推杆端点与几何计算对照，防止只在零位看起来闭合。
6. 四组实际动力学：参考→实际角度的 RMSE/峰值、电机编码器 FK→实际足部角度误差、闭链端点间距、施加电机力矩、饱和率和 MuJoCo warning。

运行时间是当前主机普通 Python/C++ 调用耗时分布，包含相应语言与 ctypes 开销；不构成硬实时保证。

## 5. 交互操作

`./run_interactive.sh` 打开两个窗口：

- **Joint**：分别设置左 Pitch、左 Roll、右 Pitch、右 Roll；内部 IK 生成电机目标。
- **Motor**：分别设置左上、左下、右上、右下物理电机目标；FK 验证目标是否在假设操作区域。
- **Demo**：自动运行复合轨迹。
- **Zero target**：将当前手动模式的四个目标设为零；模式切换是显式按钮，零值不再触发隐藏切换。

滑块单位为度，源码计算单位为弧度。非法目标被拒绝并保持上一有效电机目标；下方显示实际测量角度。关闭任一窗口结束。

## 6. 文件与复现

```text
config/ankle_geometry.json       唯一几何和仿真假设来源
src/CustomParallelAnkle.cpp      原 C++ 算法（增加显式失败和稳定 FK）
src/ankle_c_api.cpp              C 接口，用于跨语言数值对照
python/CustomParallelAnkle.py    Python IK/FK/Jacobian/QVT
python/ankle_simulation.py       MJCF 生成器、参考轨迹、物理推进
python/interactive_sim.py        显式模式切换与滑块
scripts/run_validation.py       扫描、轨迹、图表、报告
scripts/analyze_xcbot_limits.py  URDF 关节范围映射到电机角度（图5）
scripts/derive_joint_limits.py   电机角度范围反推二维关节可行域（图6）
scripts/generate_geometry_header.py  CMake 的几何头文件生成步骤
tests/test_ankle.py              独立几何、差分、功率与动力学检查
results/                        PNG/GIF/CSV/JSON/HTML/Markdown
```

依赖：CMake、C++ 编译器、Eigen3、Python、NumPy、Matplotlib、Pillow、MuJoCo。首次克隆后可在 Ubuntu 上运行：

```bash
sudo apt install cmake g++ libeigen3-dev python3-venv
python3 -m venv venv
venv/bin/python -m pip install -r requirements-validation.txt
./run_validation.sh
```

若已经有满足依赖的 Python 环境，可设置 `ANKLE_PYTHON=/path/to/python`。脚本优先使用 `venv/bin/python`，否则使用 `python3`。版本见 `requirements-validation.txt` 和每次报告的 `environment` 字段。

```bash
# 在克隆后的仓库根目录：
./run_validation.sh
./run_interactive.sh

# 指定自己的 Python 环境：
ANKLE_PYTHON=/path/to/python ./run_validation.sh

# 更长的物理轨迹：
./run_validation.sh --duration 12
```

`run_validation.sh` 还会更新 `results/paper/` 中的六张论文用 PDF/PNG、映射 CSV、误差敏感性 CSV、xcbot 电机角范围和反推关节区域的中文图注。仅想从已有 CSV 重绘前四张图时运行 `venv/bin/python scripts/make_paper_figures.py`；图5、图6分别运行 `venv/bin/python scripts/analyze_xcbot_limits.py` 与 `venv/bin/python scripts/derive_joint_limits.py`。图5脚本可用 `--urdf /path/to/xcbot_v14.urdf` 额外核对源 URDF。`--output` 可传自定义结果目录。

本目录已整理为本地 Git 仓库，默认分支 `main`，已配置 `origin`。推送时运行 `git push -u origin main`，再把仓库链接交给师兄。虚拟环境、构建目录及原始备份不入库。原始 `model/meshes/` STL 没有用于此仿真，留在本机并由 `.gitignore` 排除。

无显示器验证默认 `MUJOCO_GL=egl`。不支持 EGL 的机器可安装 OSMesa 并设置 `MUJOCO_GL=osmesa`；桌面交互需要可用显示器及 Matplotlib GUI 后端。静态 HTML 可直接在浏览器打开，不依赖 CDN 或服务端。

## 7. 修复的原项目问题

- 原 XML 的 `connect anchor` 填了全局 B0，而 MuJoCo 要求 body1 局部坐标。在零位其残差仍为零，因编译器自动生成了另一端错误锚点，不能用“初始残差为零”证明连接正确。现改用明确的两个端点 site。
- 原交互脚本调用尚不存在的 `s_to_p`；补齐该接口及正解/雅可比/力矩映射。
- 原模型两个电机轴都为 +Y，外部左上电机角度却按 -Y 编码器定义；统一到物理电机坐标。
- 原 IK 遇不可达直接返回 0，FK 迭代到上限无失败通知；改为显式错误。
- 原滑块以关节值是否为零推测模式，导致回零含义不明确；改为 Joint/Motor/Demo 显式模式。

## 参考与方法边界

- [Zhou, C.; Tsagarakis, N. (2018), On the Comprehensive Kinematics Analysis of a Humanoid Parallel Ankle Mechanism](https://doi.org/10.1115/1.4040886)：解析 IK、几何雅可比、Newton FK。
- [RRGGZZ/parallel-ankle-sim](https://github.com/RRGGZZ/parallel-ankle-sim)：参考其共享运动学模块、工作空间和 MuJoCo 对照工作流。
- [Roboparty/roboparty_inference](https://github.com/Roboparty/roboparty_inference/blob/master/src/utils/decouple_rpo.cpp)：参考关节/电机 Q/V/τ 双向映射的接口组织。
- [MuJoCo connect 官方文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-connect)：端点定义和局部坐标语义。

本次保留并改进项目自身算法，没有复制这些第三方仓库的源代码。
