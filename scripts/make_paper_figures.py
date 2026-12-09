#!/usr/bin/env python3
"""Export compact paper figures and a reproducible numerical comparison.

All figures are simulated/model-based. Geometry perturbations are synthetic,
not estimates of this ankle's manufacturing or measurement tolerances.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from CustomParallelAnkle import CustomParallelAnkle, KinematicsError

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.2,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.dpi': 200,
})
COLORS = ('#147d77', '#b85639')


def export(fig, path):
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), bbox_inches='tight')
    plt.close(fig)


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def mapping_figure(ankle, paper):
    limits = ankle.config['assumed_limits_rad']
    pitch = np.linspace(*limits['pitch'], 161)
    roll = np.linspace(*limits['roll'], 161)
    curves = ((pitch, 0, 'Pitch [deg]'), (roll, 1, 'Roll [deg]'))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), constrained_layout=True)
    data = []
    for ax, (sweep, axis, xlabel) in zip(axes, curves):
        motors = np.array([ankle.ik([x, 0] if axis == 0 else [0, x]) for x in sweep])
        data.extend({'sweep': 'pitch' if axis == 0 else 'roll',
                     'joint_deg': float(np.rad2deg(joint)),
                     'upper_motor_deg': float(np.rad2deg(motor[0])),
                     'lower_motor_deg': float(np.rad2deg(motor[1]))}
                    for joint, motor in zip(sweep, motors))
        for i, label in enumerate(('upper motor', 'lower motor')):
            ax.plot(np.rad2deg(sweep), np.rad2deg(motors[:, i]),
                    color=COLORS[i], label=label)
        ax.set(xlabel=xlabel, ylabel='Motor angle [deg]')
        ax.legend(frameon=False, loc='best')
    export(fig, paper / 'fig1_motor_mapping')
    with (paper/'motor_mapping.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def workspace_figure(rows, ankle, paper):
    left = [r for r in rows if r['side'] == 'L']
    pitches = sorted({int(r['pitch_deg']) for r in left})
    rolls = sorted({int(r['roll_deg']) for r in left})
    pos = {(int(r['pitch_deg']), int(r['roll_deg'])): r for r in left}
    state = np.zeros((len(rolls), len(pitches)))
    cond = np.full_like(state, np.nan)
    for j, roll in enumerate(rolls):
        for i, pitch in enumerate(pitches):
            row = pos[pitch, roll]
            state[j, i] = (2 if row['within_assumed_limits'] == 'True' else
                           1 if row['geometric_reachable'] == 'True' else 0)
            if state[j, i]:
                cond[j, i] = float(row['condition'])
    extent = [pitches[0]-1, pitches[-1]+1, rolls[0]-1, rolls[-1]+1]
    from matplotlib.colors import ListedColormap, BoundaryNorm
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), constrained_layout=True)
    axes[0].imshow(state, origin='lower', extent=extent, aspect='auto',
                   cmap=ListedColormap(['#e7ebee', '#85b4ce', '#159c91']),
                   norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3))
    axes[0].set_title('Geometry and assumed angle limits')
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor='#e7ebee', label='unreachable'),
                            Patch(facecolor='#85b4ce', label='geometry only'),
                            Patch(facecolor='#159c91', label='assumed limits')],
                   loc='upper center', frameon=False, fontsize=7)
    visible = np.ma.masked_where(state != 2, cond)
    im = axes[1].imshow(visible, origin='lower', extent=extent, aspect='auto', cmap='viridis')
    axes[1].set_title('Jacobian condition number')
    fig.colorbar(im, ax=axes[1], label='cond(J)', shrink=.85)
    for ax in axes:
        ax.set(xlabel='Pitch [deg]', ylabel='Roll [deg]')
        ax.grid(False)
    export(fig, paper / 'fig2_workspace')


def tracking_figure(rows, metrics, paper):
    t = np.array([float(r['time_s']) for r in rows])
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 5.7), sharex=True,
                             constrained_layout=True)
    for i, joint in enumerate(('pitch', 'roll')):
        name = 'L_' + joint
        ref = np.array([float(r[f'{name}_target_deg']) for r in rows])
        actual = np.array([float(r[f'{name}_actual_deg']) for r in rows])
        axes[i].plot(t, ref, '--', color='#666666', linewidth=1, label='reference')
        axes[i].plot(t, actual, color=COLORS[i], linewidth=1, label='simulated')
        axes[i].set(ylabel=joint.capitalize() + ' [deg]')
        axes[i].legend(frameon=False, ncol=2, loc='upper right')
        axes[2].plot(t, actual-ref, color=COLORS[i], linewidth=1,
                     label=f'{joint}: RMSE {metrics[name]["tracking_rmse_deg"]:.3f} deg')
    axes[2].set(xlabel='Time [s]', ylabel='Error [deg]')
    axes[2].legend(frameon=False, loc='upper right')
    for ax in axes:
        ax.axvspan(0, 1, color='#dddddd', alpha=.3)
    export(fig, paper / 'fig3_tracking')


def solver_comparison(ankle, rows):
    # Same Newton solver with and without the previous solution as the initial
    # guess. This measures a practical implementation choice, not a new method.
    sampled = [r for r in rows if float(r['time_s']) >= 1][::4]
    results = {'cold_iterations': [], 'warm_iterations': [],
               'cold_failures': 0, 'warm_failures': 0,
               'max_fk_error_rad': 0.0, 'samples': len(sampled)}
    previous = None
    for row in sampled:
        q = np.deg2rad([float(row['L_pitch_target_deg']),
                       float(row['L_roll_target_deg'])])
        motor = ankle.ik(q)
        try:
            cold, info = ankle.fk(motor, return_info=True)
            results['cold_iterations'].append(info.iterations)
            results['max_fk_error_rad'] = max(results['max_fk_error_rad'],
                                              float(max(abs(cold-q))))
        except KinematicsError:
            results['cold_failures'] += 1
        try:
            warm, info = ankle.fk(motor, initial=previous, return_info=True)
            results['warm_iterations'].append(info.iterations)
            results['max_fk_error_rad'] = max(results['max_fk_error_rad'],
                                              float(max(abs(warm-q))))
            previous = warm
        except KinematicsError:
            results['warm_failures'] += 1
            previous = None
    return results


def sensitivity(ankle):
    # A, B0, C0 and each rod length independently receive zero-mean Gaussian
    # perturbations. The unknown real tolerances are NOT claimed to be these.
    rng = np.random.default_rng(20261207)
    poses = np.array([[p, r] for p in np.linspace(-.65, .65, 5)
                            for r in np.linspace(-.3, .3, 5)])
    A0, B0, C0, L0 = ankle.geometry['L']
    true_ankle = CustomParallelAnkle()
    output = []
    for sigma_mm in (0.0, 0.1, 0.2, 0.5):
        rms_by_draw, pooled, failures = [], [], 0
        for _ in range(80):
            sigma = sigma_mm * 1e-3
            A = A0 + rng.normal(0, sigma, A0.shape)
            B = B0 + rng.normal(0, sigma, B0.shape)
            C = C0 + rng.normal(0, sigma, C0.shape)
            L = L0 + rng.normal(0, sigma, L0.shape)
            true_ankle.geometry['L'] = (A, B, C, L)
            draw_errors = []
            for q in poses:
                try:
                    motor = true_ankle.ik(q)
                    estimated = ankle.fk(motor)
                    draw_errors.append(float(np.rad2deg(np.linalg.norm(estimated-q))))
                except KinematicsError:
                    failures += 1
            if draw_errors:
                rms_by_draw.append(float(np.sqrt(np.mean(np.square(draw_errors)))))
                pooled.extend(draw_errors)
        output.append({
            'sigma_mm': sigma_mm, 'draws': 80, 'poses_per_draw': len(poses),
            'failed_poses': failures,
            'rms_deg': float(np.sqrt(np.mean(np.square(pooled)))) if pooled else None,
            'p95_abs_error_deg': float(np.percentile(pooled, 95)) if pooled else None,
            'p95_draw_rms_deg': float(np.percentile(rms_by_draw, 95)) if rms_by_draw else None,
        })
    return output


def comparison_figure(comparison, robustness, paper):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), constrained_layout=True)
    axes[0].boxplot([comparison['cold_iterations'], comparison['warm_iterations']],
                    tick_labels=['cold start', 'previous pose'], showfliers=False)
    axes[0].set(ylabel='Newton iterations', title='Same solver, two initializations')
    x = [r['sigma_mm'] for r in robustness]
    axes[1].plot(x, [r['rms_deg'] for r in robustness], 'o-', color=COLORS[0],
                 label='RMS')
    axes[1].plot(x, [r['p95_abs_error_deg'] for r in robustness], 's--',
                 color=COLORS[1], label='P95 absolute error')
    axes[1].set(xlabel='Assumed parameter noise sigma [mm]',
                ylabel='Foot angle error [deg]', title='Synthetic geometry perturbation')
    axes[1].legend(frameon=False)
    export(fig, paper / 'fig4_solver_robustness')


def write_paper_summary(paper, metrics, comparison, robustness):
    k = metrics['kinematics']
    c = metrics['dynamics']['coupled']
    cold = np.array(comparison['cold_iterations'])
    warm = np.array(comparison['warm_iterations'])
    lines = [
        '# 小论文图表与量化结果', '',
        '以下是**仿真/数学验证**，几何取自原项目；质量、惯量、限位和电机控制参数均未标定。',
        '左右脚采用严格镜像，因此左右脚相同的数值不是两套独立实物验证。', '',
        '## 可直接引用的量化表', '',
        '| 轨迹 | Pitch RMSE (°) | Roll RMSE (°) | 最大 Pitch 误差 (°) | 最大 Roll 误差 (°) | 最大电机力矩 (N·m) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, d in metrics['dynamics'].items():
        lines.append(f'| {name} | {d["L_pitch"]["tracking_rmse_deg"]:.4f} | '
                     f'{d["L_roll"]["tracking_rmse_deg"]:.4f} | '
                     f'{d["L_pitch"]["tracking_max_deg"]:.4f} | '
                     f'{d["L_roll"]["tracking_max_deg"]:.4f} | '
                     f'{d["max_applied_torque_Nm"]:.4f} |')
    lines += [
        '', f'统计取每组轨迹的 1–{c["duration_s"]:g} s，角度误差为仿真足部角度减参考角度；'
        '力矩由假设的电机 PD 控制器产生。', '',
        f'- 工作区数学检查：{k["successful"]}/{k["samples"]} 成功；'
        f'最大 IK→FK 回环误差 {k["fk_error_rad"]["max"]:.3e} rad。',
        f'- 假设操作角度框内的最大雅可比条件数：{k["condition"]["max"]:.3f}。',
        f'- 复合轨迹的最大 MuJoCo 闭链端点残差：{c["max_closure_error_m"]*1e6:.3f} µm；'
        '这是数值约束残差，不是实物装配精度。',
        f'- 相同 Newton 正解的冷启动/上一帧初始化：各 {comparison["samples"]} 帧，'
        f'迭代次数中位数 {np.median(cold):g}/{np.median(warm):g}，'
        f'P95 {np.percentile(cold,95):g}/{np.percentile(warm,95):g}；'
        f'失败 {comparison["cold_failures"]}/{comparison["warm_failures"]}。', '',
        '## 图注建议', '',
        '1. **图1：电机与踝关节角度映射。** 左脚分别进行纯 Pitch 和纯 Roll 扫描，'
        '显示两电机的编码器角度；输入范围来自当前仿真假设。'
        '数据见 `motor_mapping.csv`。',
        '2. **图2：几何工作空间与雅可比条件数。** 灰色为解析 IK 不可达，'
        '蓝色为几何可达但超出假设角度限位，绿色同时满足几何和假设限位。'
        '右图仅显示绿色区域；尚未加入碰撞、球铰摆角或真实电机限位。'
        '源数据见 `../workspace.csv`。',
        '3. **图3：固定小腿闭链仿真的复合轨迹跟踪。** 上两幅为参考与仿真实际角度，'
        '下幅为动态跟踪误差。灰色 0–1 s 是启动段，不计入 RMSE。'
        '源数据见 `../trajectory_coupled.csv`。',
        '4. **图4：正解初始化与合成参数扰动。** 左侧比较同一 Newton 求解器的两种初值；'
        '右侧将 A/B0/C0 坐标及两根杆长分别加入零均值独立高斯扰动，'
        '80 次抽样 × 每次 25 个位姿；横轴 σ 是**假设值**，并非制造公差或标定结果。', '',
        '## 合成参数扰动的数值', '',
        '| 假设 σ (mm) | 足部角度向量误差 RMS (°) | 单位姿误差 P95 (°) | 失败数 / 2000 |',
        '|---:|---:|---:|---:|',
    ]
    for row in robustness:
        lines.append(f'| {row["sigma_mm"]:.1f} | {row["rms_deg"]:.4f} | '
                     f'{row["p95_abs_error_deg"]:.4f} | {row["failed_poses"]} |')
    lines += ['', '扰动实验先用带扰动的“真实几何”生成电机角，再用名义几何做 FK；'
              '误差是估计姿态与生成姿态之间的二维角度向量范数。'
              '它说明模型参数误差的影响，不预测当前样机精度。', '',
        '图5：xcbot URDF 关节限位映射到电机角度的图和表，见 `xcbot_joint_to_motor.md`；'
        '它由 `scripts/analyze_xcbot_limits.py` 单独生成。',
        '图6：以当前电机 ±1.5 rad 范围反推关节可行域和安全矩形，见 `motor_to_joint.md`；'
        '它由 `scripts/derive_joint_limits.py` 单独生成。', '',
        '图中的 PDF 是可缩放的矢量文件；PNG 用于预览。'
              '修改几何或仿真设置后运行 `./run_validation.sh` 重新生成全部结果。', '']
    (paper/'paper_summary.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results',
                        help='validation result directory containing metrics.json and CSVs')
    args, _ = parser.parse_known_args()  # run_validation.sh also forwards core options
    results = args.output.resolve()
    paper = results/'paper'
    paper.mkdir(parents=True, exist_ok=True)
    ankle = CustomParallelAnkle()
    metrics = json.loads((results/'metrics.json').read_text())
    if metrics['config_sha256'] != hashlib.sha256(ankle.config_path.read_bytes()).hexdigest():
        raise RuntimeError('Validation results were made with a different geometry config')
    workspace = read_csv(results/'workspace.csv')
    trajectory = read_csv(results/'trajectory_coupled.csv')
    mapping_figure(ankle, paper)
    workspace_figure(workspace, ankle, paper)
    tracking_figure(trajectory, metrics['dynamics']['coupled'], paper)
    comparison = solver_comparison(ankle, trajectory)
    robustness = sensitivity(ankle)
    if any(row['failed_poses'] for row in robustness):
        raise RuntimeError('A synthetic parameter draw left the chosen test grid')
    comparison_figure(comparison, robustness, paper)
    write_paper_summary(paper, metrics, comparison, robustness)
    summary = {
        'source_config_sha256': metrics['config_sha256'],
        'source_validation_generated_utc': metrics['generated_utc'],
        'scope': 'left ankle; right ankle is a perfect Y-mirror in the current model',
        'solver_comparison': comparison,
        'synthetic_parameter_perturbation': {
            'seed': 20261207, 'distribution': 'independent zero-mean Gaussian',
            'perturbed_quantities': 'A, B0, C0 coordinates and each rod length',
            'pose_grid_rad': {'pitch': [-.65, .65, 5], 'roll': [-.3, .3, 5]},
            'results': robustness,
        },
    }
    (paper/'paper_metrics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    with (paper/'sensitivity.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(robustness[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(robustness)
    cold = np.array(comparison['cold_iterations'])
    warm = np.array(comparison['warm_iterations'])
    print(f'Paper figures: {paper}; cold/warm median iterations '
          f'{np.median(cold):g}/{np.median(warm):g}; '
          f'0.2 mm synthetic RMS {robustness[2]["rms_deg"]:.4f} deg')


if __name__ == '__main__':
    main()
