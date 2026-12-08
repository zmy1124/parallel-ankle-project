#!/usr/bin/env python3
"""Derive joint-space feasible sets from rearward ±90° crank travel and IK.

The result is a sampled kinematic preimage, not certified physical joint stops.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'python'))
from CustomParallelAnkle import CustomParallelAnkle, KinematicsError
from analyze_xcbot_limits import motor_grid, verify_grid

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 200})


def rear_motor_bounds(ankle, side):
    """Intersect ±90° from q=0 with crank endpoint X<=motor-axis X."""
    A, B0, _, _ = ankle.geometry[side]
    vectors = B0-A
    bounds, tilts = [], []
    for i, vector in enumerate(vectors):
        if vector[0] >= 0:
            raise ValueError('Home crank does not point rearward')
        tilt = np.arctan2(-vector[2], -vector[0])
        theta_rear = np.array([tilt-np.pi/2, tilt+np.pi/2])
        motor_rear = np.sort(theta_rear*ankle.directions[side][i])
        bounds.append([float(max(-np.pi/2, motor_rear[0])),
                       float(min(np.pi/2, motor_rear[1]))])
        tilts.append(float(np.rad2deg(tilt)))
    return bounds, tilts


def rear_distance_mm(ankle, side, motor_index, motor_angle):
    A, B0, _, _ = ankle.geometry[side]
    vx, vz = (B0[motor_index]-A[motor_index])[[0, 2]]
    theta = motor_angle/ankle.directions[side][motor_index]
    return float(-1000*(vx*np.cos(theta)+vz*np.sin(theta)))


def centered_boxes(feasible, axis):
    """Largest sampled symmetric boxes about home; no independent-axis claim."""
    n = len(axis)
    if n % 2 != 1 or feasible.shape != (n, n):
        raise ValueError('Use an odd square grid')
    center = n//2
    bad = (~feasible).astype(np.int32).cumsum(axis=0).cumsum(axis=1)

    def count_invalid(i, j):
        top, bottom, left, right = center-j, center+j, center-i, center+i
        return int(bad[bottom, right]
                   - (bad[top-1, right] if top else 0)
                   - (bad[bottom, left-1] if left else 0)
                   + (bad[top-1, left-1] if top and left else 0))

    choices = []
    for i in range(center+1):
        lo, hi = 0, center
        while lo < hi:
            mid = (lo+hi+1)//2
            if count_invalid(i, mid) == 0:
                lo = mid
            else:
                hi = mid-1
        choices.append((i, lo))

    picks = {'maximum_area': max(choices, key=lambda pair: pair[0]*pair[1]),
             'preserve_urdf_pitch': choices[-1],
             'preserve_urdf_roll': max((pair for pair in choices if pair[1] == center),
                                       key=lambda pair: pair[0])}
    return {name: {'pitch_abs_rad': float(axis[center+i]),
                   'roll_abs_rad': float(axis[center+j]),
                   'pitch_abs_deg': float(np.rad2deg(axis[center+i])),
                   'roll_abs_deg': float(np.rad2deg(axis[center+j])),
                   'grid_points_in_box': int((2*i+1)*(2*j+1))}
            for name, (i, j) in picks.items()}


def analyze(ankle, side, axis, motor_bounds, old_control):
    pitch, roll, motors, ik_ok = motor_grid(ankle, side, axis, axis)
    verify_grid(ankle, side, pitch, roll, motors, ik_ok)
    bounds = np.asarray(motor_bounds)
    motor_ok = np.all((motors >= bounds[:, 0, None, None]) &
                      (motors <= bounds[:, 1, None, None]), axis=0)
    old_ok = np.all((motors >= old_control[0]) &
                    (motors <= old_control[1]), axis=0)
    feasible = ik_ok & motor_ok
    summary = {
        'sample_count': int(feasible.size),
        'grid_step_rad': float(axis[1]-axis[0]),
        'ik_unreachable': int(np.count_nonzero(~ik_ok)),
        'ik_reachable_but_motor_exceeded': int(np.count_nonzero(ik_ok & ~motor_ok)),
        'feasible_with_previous_1p5rad_control_range': int(np.count_nonzero(ik_ok & old_ok)),
        'feasible_count': int(np.count_nonzero(feasible)),
        'feasible_fraction': float(np.mean(feasible)),
        'joint_axis_projections_rad': {
            'pitch': [float(pitch[feasible].min()), float(pitch[feasible].max())],
            'roll': [float(roll[feasible].min()), float(roll[feasible].max())]
        },
        'centered_boxes': centered_boxes(feasible, axis)
    }
    corners = []
    for q_pitch in (axis[0], axis[-1]):
        for q_roll in (axis[0], axis[-1]):
            item = {'pitch_rad': float(q_pitch), 'roll_rad': float(q_roll)}
            try:
                m = ankle.ik([q_pitch, q_roll], side)
                item.update({'status': 'within_motor' if np.all((m >= bounds[:, 0]) &
                                                                 (m <= bounds[:, 1]))
                             else 'motor_exceeded', 'motor_rad': m.tolist()})
            except KinematicsError:
                item.update({'status': 'ik_unreachable', 'motor_rad': None})
            corners.append(item)
    summary['urdf_corners'] = corners
    return summary, np.where(~ik_ok, 0, np.where(feasible, 2, 1))


def check_recommended_box(ankle, motor_bounds, pitch_abs, roll_abs, n=2001):
    pitch_axis = np.linspace(-pitch_abs, pitch_abs, n)
    roll_axis = np.linspace(-roll_abs, roll_abs, n)
    checks = {}
    for side in ('L', 'R'):
        bounds = np.asarray(motor_bounds[side])
        _, _, motor, ik_ok = motor_grid(ankle, side, pitch_axis, roll_axis)
        feasible = ik_ok & np.all((motor >= bounds[:, 0, None, None]) &
                                  (motor <= bounds[:, 1, None, None]), axis=0)
        checks[side] = {'samples': int(feasible.size),
                        'passing': int(np.count_nonzero(feasible)),
                        'max_abs_motor_rad': float(np.max(np.abs(motor[:, ik_ok])))}
        if not np.all(feasible):
            raise RuntimeError(f'Recommended box has invalid sampled poses for {side}')
    return {'pitch_abs_rad': float(pitch_abs), 'roll_abs_rad': float(roll_abs),
            'grid_size_per_axis': n, 'sides': checks}


def plot(states, axis, boxes, old, output):
    cmap = ListedColormap(['#e3e8ef', '#e79a65', '#279a89'])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5], 3)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8))
    fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.25, wspace=.18)
    extent = np.rad2deg([axis[0], axis[-1], axis[0], axis[-1]])
    for ax, side in zip(axes, ('L', 'R')):
        ax.imshow(states[side], origin='lower', extent=extent, cmap=cmap,
                  norm=norm, interpolation='nearest', aspect='equal')
        for key, color, linestyle, width in (
                ('preserve_urdf_pitch', '#173d78', '-', 1.6),
                ('maximum_area', '#713899', '--', 1.5)):
            item = boxes[key]
            p, r = np.rad2deg([item['pitch_abs_rad'], item['roll_abs_rad']])
            ax.add_patch(Rectangle((-p, -r), 2*p, 2*r, fill=False,
                                   edgecolor=color, linewidth=width, linestyle=linestyle))
        p, r = np.rad2deg([old['pitch'][1], old['roll'][1]])
        ax.add_patch(Rectangle((-p, -r), 2*p, 2*r, fill=False,
                               edgecolor='#222222', linewidth=1.1, linestyle=':'))
        ax.set(xlabel='Pitch [deg]', ylabel='Roll [deg]',
               title=f'{side} ankle: rearward ±90° → joint domain')
        ax.grid(False)
    fig.legend(handles=[Patch(facecolor='#e3e8ef', label='IK unreachable'),
                        Patch(facecolor='#e79a65', label='crank travel exceeded'),
                        Patch(facecolor='#279a89', label='IK + crank feasible'),
                        Patch(facecolor='none', edgecolor='#173d78', label='full-pitch box'),
                        Patch(facecolor='none', edgecolor='#713899', linestyle='--',
                              label='max-area centered box'),
                        Patch(facecolor='none', edgecolor='#222222', linestyle=':',
                              label='previous demo box')],
               loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(.5, .015))
    fig.savefig(output/'fig6_motor_to_joint.pdf', bbox_inches='tight')
    fig.savefig(output/'fig6_motor_to_joint.png', bbox_inches='tight')
    plt.close(fig)


def write_report(output, snapshot, motor_bounds, summaries, common_boxes, recommended,
                 motor_only_example, home_tilt_deg, old_control_rear_mm, old):
    data = {'source': snapshot['source'], 'source_sha256': snapshot['source_sha256'],
            'project_config_sha256': hashlib.sha256((ROOT/'config/ankle_geometry.json').read_bytes()).hexdigest(),
            'motor_bounds_rad': motor_bounds,
            'motor_bounds_status': 'user-specified ±90° crank design constraint; not measured hardware stops',
            'home_crank_tilt_from_rear_horizontal_deg': home_tilt_deg,
            'old_1p5rad_control_endpoint_rear_distance_mm': old_control_rear_mm,
            'derivation': 'q in URDF box, analytic home-branch IK exists, |motor|<=pi/2, and crank endpoint remains rearward',
            'sides': summaries, 'common_centered_boxes': common_boxes,
            'recommended_simulation_box_check': recommended,
            'motor_only_counterexample': motor_only_example}
    (output/'motor_to_joint_metrics.json').write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    left = summaries['L']
    lines = ['# 电机角度范围反推脚踝关节工作区域', '',
             '本结果以 Pitch=Roll=0 为电机零位，曲柄向后近似水平。'
             '用户给定的设计条件是每个电机相对零位不超过 ±90°，且曲柄端点始终位于电机轴后方。'
             '电机 ±1.5 rad = ±85.94° 是此前 UI/控制范围，距 90° 尚有 4.06°，不是新的机械止挡。',
             f'在旧 ±1.5 rad 的四电机两个端点处，曲柄端点沿 X 仍位于电机轴后方 '
             f'{min(value for side_values in old_control_rear_mm.values() for pair in side_values for value in pair):.2f}–'
             f'{max(value for side_values in old_control_rear_mm.values() for pair in side_values for value in pair):.2f} mm；'
             '这相当于从向后近水平摆到接近竖直。',
             f'当前 B0-A 向量并非严格水平：上、下曲柄分别偏离后向水平约 '
             f'{home_tilt_deg["L"][0]:.3f}°、{home_tilt_deg["L"][1]:.3f}°。'
             '因此严格的后半平面条件使四个电机的角度上下界略微不对称。', '',
             '| 电机 | 后半平面 ∩ ±90° 允许角度 (rad) | 角度 (°) |',
             '|---|---:|---:|']
    for side in ('L', 'R'):
        for i, name in enumerate(('upper', 'lower')):
            lo, hi = motor_bounds[side][i]
            lines.append(f'| {side} {name} | [{lo:.6f}, {hi:.6f}] | '
                         f'[{np.rad2deg(lo):.3f}, {np.rad2deg(hi):.3f}] |')
    lines += ['', '以下计算集合为 `{q ∈ xcbot URDF 关节盒 | IK(q) 存在，'
              '且该脚的两个曲柄满足上述角度与后半平面条件}`。'
              '这仍是设计运动范围，没有计入球铰摆角、碰撞、减速器或真实编码器标定。', '',
             '仅凭电机角范围无法推出唯一的全局关节机械限位：'
             f'例如令 Pitch=0、Roll=π rad，左脚电机角约为 '
             f'`[{motor_only_example["L"][0]:.3f}, {motor_only_example["L"][1]:.3f}] rad`，'
             '仍处于上述角度与后半平面条件内，但足部已经翻转，不能当作实机可用姿态。'
             '因此下面的“反推”明确限定在 xcbot URDF 的候选关节方框内。', '',
             '![从电机约束反推的关节可行域](fig6_motor_to_joint.png)', '',
             '## 直接结论', '',
             f'- 左脚 {left["sample_count"]:,} 个 URDF 姿态网格点中，'
             f'{left["feasible_count"]:,} 个同时满足解析 IK 和曲柄设计条件；'
             f'{left["ik_unreachable"]:,} 个 IK 不可达，'
             f'{left["ik_reachable_but_motor_exceeded"]:,} 个超出曲柄设计条件。'
             '右脚计数相同，图形沿 Roll 镜像。',
             f'- 若沿用旧 ±1.5 rad 控制范围，可行点为 '
             f'{left["feasible_with_previous_1p5rad_control_range"]:,} 个；'
             '放宽至 ±90° 并要求曲柄在后半平面后，增加的可行点集中在 URDF 边缘，'
             '下表的中心矩形限位保持不变。',
             '- 两轴单独投影仍各为 `[-0.8,0.8] rad`。这**不表示**整个 ±0.8 × ±0.8 矩形可用；'
             '例如左脚 Pitch=-0.8、Roll=+0.8 rad 的解析 IK 不可达。',
             f'- 网格步长约 `{left["grid_step_rad"]:.6f} rad`。以下矩形均为网格近似，'
             '不是连续空间的数学证明或实机限位。', '',
             '| 双脚共同的对称矩形方案 | Pitch 半宽 (rad / °) | Roll 半宽 (rad / °) | 含义 |',
             '|---|---:|---:|---|']
    rows = [('preserve_urdf_pitch', '保留 URDF Pitch 全范围'),
            ('preserve_urdf_roll', '保留 URDF Roll 全范围'),
            ('maximum_area', '采样网格内面积最大的中心矩形')]
    for key, label in rows:
        box = common_boxes[key]
        lines.append(f'| {label} | ±{box["pitch_abs_rad"]:.3f} / ±{box["pitch_abs_deg"]:.2f} | '
                     f'±{box["roll_abs_rad"]:.3f} / ±{box["roll_abs_deg"]:.2f} | '
                     '框内采样姿态均满足 IK 和曲柄设计条件 |')
    lines += ['', f'原演示范围 Pitch ±{old["pitch"][1]:.1f}、Roll ±{old["roll"][1]:.1f} rad '
              '已在此前密集网格中全部通过。若只为仿真设置独立的 Pitch/Roll 限位，'
              f'并希望保留 Pitch ±0.8 rad，可把 Roll **暂取 ±{recommended["roll_abs_rad"]:.2f} rad** '
              f'作为有网格余量的仿真值；双脚各 {recommended["grid_size_per_axis"]}² 个更密网格点'
              '均通过检查，'
              '其成立仍以当前几何和给定曲柄运动约束为前提。', '',
              '更准确的控制方式是保留二维条件 `IK(q)` 可解且每个 `m_i` 均在允许区间，'
              '不要只用逐轴最大最小值判定。电机角度方形中的所有组合也不一定都对应'
              '同一装配分支下的有效足部姿态。', '',
              '重算：`venv/bin/python scripts/derive_joint_limits.py`。'
              '如获得实测电机角度、减速比和零位，应更新运动约束并重算。', '']
    (output/'motor_to_joint.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--grid-size', type=int, default=1401,
                        help='odd samples per joint axis; default 1401')
    args, _ = parser.parse_known_args()
    if args.grid_size < 3 or args.grid_size % 2 != 1:
        raise ValueError('grid-size must be odd and >=3')
    ankle = CustomParallelAnkle()
    snapshot = ankle.config['xcbot_urdf_joint_limits_rad']
    motor_bounds, home_tilt_deg = {}, {}
    for side in ('L', 'R'):
        motor_bounds[side], home_tilt_deg[side] = rear_motor_bounds(ankle, side)
    axis = np.linspace(*snapshot['L']['pitch'], args.grid_size)
    if any(snapshot[side]['pitch'] != snapshot[side]['roll'] or
           snapshot[side]['pitch'] != snapshot['L']['pitch'] for side in ('L', 'R')):
        raise ValueError('This report expects the saved symmetric xcbot joint box')
    summaries, states = {}, {}
    for side in ('L', 'R'):
        summaries[side], states[side] = analyze(ankle, side, axis, motor_bounds[side],
                                               ankle.config['assumed_limits_rad']['motor'])
    common = (states['L'] == 2) & (states['R'] == 2)
    common_boxes = centered_boxes(common, axis)
    pitch_abs = common_boxes['preserve_urdf_pitch']['pitch_abs_rad']
    roll_abs = float(np.floor((common_boxes['preserve_urdf_pitch']['roll_abs_rad']-.005)*100)/100)
    recommended = check_recommended_box(ankle, motor_bounds, pitch_abs, roll_abs)
    motor_only_example = {side: ankle.ik([0., np.pi], side).tolist() for side in ('L', 'R')}
    old_control = ankle.config['assumed_limits_rad']['motor']
    old_control_rear_mm = {
        side: [[rear_distance_mm(ankle, side, i, angle) for angle in old_control]
               for i in range(2)] for side in ('L', 'R')}
    output = args.output.resolve()/'paper'
    output.mkdir(parents=True, exist_ok=True)
    plot(states, axis, common_boxes, ankle.config['assumed_limits_rad'], output)
    write_report(output, snapshot, motor_bounds, summaries, common_boxes, recommended,
                 motor_only_example, home_tilt_deg, old_control_rear_mm,
                 ankle.config['assumed_limits_rad'])
    print(f'Motor-to-joint: {output}; common full-pitch Roll ±'
          f'{common_boxes["preserve_urdf_pitch"]["roll_abs_rad"]:.3f} rad '
          f'on {args.grid_size}×{args.grid_size} grid')


if __name__ == '__main__':
    main()
