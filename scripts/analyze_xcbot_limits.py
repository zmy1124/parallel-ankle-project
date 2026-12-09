#!/usr/bin/env python3
"""Map xcbot v14's serial ankle joint limits through this project's parallel IK.

The saved URDF values are a snapshot in config/ankle_geometry.json. A finite
grid gives approximate motor extrema over geometrically reachable poses; it
does not certify mechanical stops, collisions, or independent motor commands.
"""
import argparse
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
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

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 200})


def verify_urdf(path, snapshot):
    root = ET.parse(path).getroot()
    for side, prefix in [('L', 'left'), ('R', 'right')]:
        for joint, axis in [('pitch', [0., 1., 0.]), ('roll', [1., 0., 0.])]:
            node = root.find(f".//joint[@name='{prefix}_ankle_{joint}_joint']")
            if node is None:
                raise ValueError(f'Missing {prefix} ankle {joint} joint in {path}')
            actual = [float(node.find('limit').get(key)) for key in ('lower', 'upper')]
            direction = [float(value) for value in node.find('axis').get('xyz').split()]
            if actual != snapshot[side][joint] or direction != axis:
                raise ValueError(f'URDF differs from saved {side} {joint} limits or axis')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'path': str(path.resolve()), 'sha256': digest,
            'matches_source_sha256': digest == snapshot['source_sha256']}


def motor_grid(ankle, side, pitch, roll):
    """Vector form of CustomParallelAnkle._solve_leg_ik for a meshgrid."""
    p, r = np.meshgrid(pitch, roll)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    A, B, C, lengths = ankle.geometry[side]
    angles = []
    valid = np.ones(p.shape, dtype=bool)
    for i in range(2):
        vx, vy, vz = B[i]-A[i]
        cx, cy, cz = C[i]
        rotated_x = cp*cx + sp*(sr*cy+cr*cz)
        rotated_y = cr*cy - sr*cz
        rotated_z = -sp*cx + cp*(sr*cy+cr*cz)
        px, py, pz = rotated_x-A[i, 0], rotated_y-A[i, 1], rotated_z-A[i, 2]
        aa = px*vx + pz*vz
        bb = px*vz - pz*vx
        cc = .5*(px*px+py*py+pz*pz+vx*vx+vy*vy+vz*vz-lengths[i]**2)-py*vy
        d = np.hypot(aa, bb)
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = cc/d
        valid &= (d >= 1e-14) & np.isfinite(ratio) & (np.abs(ratio) <= 1+1e-12)
        alpha, beta = np.arctan2(bb, aa), np.arccos(np.clip(ratio, -1, 1))
        root_a = (alpha+beta+np.pi)%(2*np.pi)-np.pi
        root_b = (alpha-beta+np.pi)%(2*np.pi)-np.pi
        theta = np.where(np.abs(root_a) <= np.abs(root_b), root_a, root_b)
        angles.append(theta*ankle.directions[side][i])
    return p, r, np.stack(angles), valid


def verify_grid(ankle, side, p, r, motor, valid):
    rng = np.random.default_rng(20261208)
    flat = rng.choice(np.flatnonzero(valid), size=min(120, np.count_nonzero(valid)), replace=False)
    for index in flat:
        row, col = np.unravel_index(index, valid.shape)
        expected = ankle.ik([p[row, col], r[row, col]], side)
        if not np.allclose(motor[:, row, col], expected, atol=1e-12, rtol=0):
            raise RuntimeError('Vector grid and scalar IK disagree')
    invalid = np.flatnonzero(~valid)
    if len(invalid):
        flat = rng.choice(invalid, size=min(40, len(invalid)), replace=False)
        for index in flat:
            row, col = np.unravel_index(index, valid.shape)
            try:
                ankle.ik([p[row, col], r[row, col]], side)
            except KinematicsError:
                continue
            raise RuntimeError('Vector grid rejected a scalar-IK reachable pose')


def summarize_side(ankle, side, limits, n, assumed_motor):
    pitch = np.linspace(*limits['pitch'], n)
    roll = np.linspace(*limits['roll'], n)
    p, r, motor, valid = motor_grid(ankle, side, pitch, roll)
    verify_grid(ankle, side, p, r, motor, valid)
    motor_ok = valid & np.all((motor >= assumed_motor[0]) &
                              (motor <= assumed_motor[1]), axis=0)
    intervals = []
    for i in range(2):
        values = np.where(valid, motor[i], np.nan)
        minidx, maxidx = np.nanargmin(values), np.nanargmax(values)
        minrow, mincol = np.unravel_index(minidx, valid.shape)
        maxrow, maxcol = np.unravel_index(maxidx, valid.shape)
        for row, col in ((minrow, mincol), (maxrow, maxcol)):
            scalar = ankle.ik([p[row, col], r[row, col]], side)[i]
            if not np.isclose(scalar, values[row, col], atol=1e-12, rtol=0):
                raise RuntimeError('Motor extremum disagrees with scalar IK')
        intervals.append({
            'side': side, 'motor': 'upper' if i == 0 else 'lower',
            'min_rad': float(values[minrow, mincol]),
            'max_rad': float(values[maxrow, maxcol]),
            'min_deg': float(np.rad2deg(values[minrow, mincol])),
            'max_deg': float(np.rad2deg(values[maxrow, maxcol])),
            'at_min_joint_deg': np.rad2deg([p[minrow, mincol], r[minrow, mincol]]).tolist(),
            'at_max_joint_deg': np.rad2deg([p[maxrow, maxcol], r[maxrow, maxcol]]).tolist(),
        })
    summary = {
        'grid_size_per_axis': n,
        'grid_step_deg': {'pitch': float(np.rad2deg(pitch[1]-pitch[0])),
                          'roll': float(np.rad2deg(roll[1]-roll[0]))},
        'joint_samples': int(valid.size),
        'geometrically_reachable': int(np.count_nonzero(valid)),
        'geometrically_unreachable': int(np.count_nonzero(~valid)),
        'reachable_within_assumed_motor_limit': int(np.count_nonzero(motor_ok)),
        'reachable_exceeding_assumed_motor_limit': int(np.count_nonzero(valid & ~motor_ok)),
        'intervals': intervals,
    }
    return summary


def plot(ankle, limits, assumed_motor, intervals, out):
    pitch = np.linspace(*limits['L']['pitch'], 185)
    roll = np.linspace(*limits['L']['roll'], 185)
    _, _, motors, valid = motor_grid(ankle, 'L', pitch, roll)
    motor_ok = valid & np.all((motors >= assumed_motor[0]) &
                              (motors <= assumed_motor[1]), axis=0)
    state = np.where(~valid, 0, np.where(motor_ok, 2, 1))
    cmap = ListedColormap(['#e4e8ed', '#efad65', '#2b9c91'])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    extent = np.rad2deg([pitch[0], pitch[-1], roll[0], roll[-1]])
    axes[0].imshow(state, origin='lower', extent=extent, aspect='equal', cmap=cmap,
                   norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3))
    old = ankle.config['assumed_limits_rad']
    rect = Rectangle((np.rad2deg(old['pitch'][0]), np.rad2deg(old['roll'][0])),
                     np.rad2deg(old['pitch'][1]-old['pitch'][0]),
                     np.rad2deg(old['roll'][1]-old['roll'][0]),
                     fill=False, edgecolor='#193e79', linewidth=1.5, linestyle='--')
    axes[0].add_patch(rect)
    axes[0].set(xlabel='Pitch [deg]', ylabel='Roll [deg]',
                title='xcbot URDF joint box; left ankle')
    axes[0].legend(handles=[Patch(facecolor='#e4e8ed', label='IK unreachable'),
                            Patch(facecolor='#efad65', label='beyond assumed motor range'),
                            Patch(facecolor='#2b9c91', label='within assumed motor range'),
                            Patch(facecolor='none', edgecolor='#193e79', linestyle='--',
                                  label='current simulation box')],
                   loc='lower left', fontsize=7, framealpha=.9)
    axes[0].grid(False)
    labels = ['L upper', 'L lower', 'R upper', 'R lower']
    for y, item in enumerate(intervals):
        color = '#147d77' if item['side'] == 'L' else '#396db3'
        axes[1].plot([item['min_deg'], item['max_deg']], [y, y],
                     color=color, linewidth=5, solid_capstyle='round')
        axes[1].plot([item['min_deg'], item['max_deg']], [y, y],
                     marker='|', linestyle='None', color=color, markersize=12)
        axes[1].text(item['min_deg']-1.5, y-.11, f'{item["min_deg"]:.1f}',
                     ha='right', va='center', fontsize=8)
        axes[1].text(item['max_deg']+1.5, y-.11, f'{item["max_deg"]:.1f}',
                     ha='left', va='center', fontsize=8)
    axes[1].axvline(np.rad2deg(assumed_motor[0]), color='#d05c38', linestyle='--',
                    label=f'assumed ±{assumed_motor[1]:g} rad')
    axes[1].axvline(np.rad2deg(assumed_motor[1]), color='#d05c38', linestyle='--')
    axes[1].set(xlim=(-108, 108), ylim=(-.5, 3.5), yticks=range(4), yticklabels=labels,
                xlabel='Project motor-coordinate angle [deg]',
                title='Approximate IK motor envelopes')
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, loc='lower center', fontsize=8)
    axes[1].grid(axis='x', alpha=.2)
    fig.savefig(out/'fig5_xcbot_limits.pdf')
    fig.savefig(out/'fig5_xcbot_limits.png')
    plt.close(fig)


def write_report(out, snapshot, checks, sides, current_sides, assumed_motor, current):
    intervals = [item for side in ('L', 'R') for item in sides[side]['intervals']]
    with (out/'xcbot_motor_intervals.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['side', 'motor', 'min_rad', 'max_rad',
                                                'min_deg', 'max_deg',
                                                'at_min_joint_deg', 'at_max_joint_deg'],
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(intervals)
    result = {'project_config_sha256': hashlib.sha256((ROOT/'config/ankle_geometry.json').read_bytes()).hexdigest(),
              'source': snapshot['source'], 'source_sha256': snapshot['source_sha256'],
              'verified_urdf': checks, 'joint_limits_rad': {side: snapshot[side] for side in ('L','R')},
              'motor_limit_assumption_rad': assumed_motor,
              'motor_envelopes_are': 'sampled IK projections over geometrically reachable poses',
              'sides': sides, 'current_simulation_box_sides': current_sides}
    (out/'xcbot_limit_metrics.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    lines = ['# xcbot 关节限位映射到并联脚踝电机', '',
             f'来源：`{snapshot["source"]}`，SHA256 `{snapshot["source_sha256"]}`。',
             '该 URDF 把踝关节建成串联 Pitch/Roll；其角度正方向与本项目的 Ry(Pitch) Rx(Roll) 一致。',
             '四个关节均为 Pitch、Roll 各 `[-0.8, +0.8] rad`（约 ±45.84°）。',
             '原脚踝项目的旧界面为 Pitch ±0.8、Roll ±0.4 rad。'
             f'当前暂定仿真框为 Pitch {current["pitch"]}、Roll {current["roll"]} rad。',
             f'电机 `±{assumed_motor[1]:g} rad`（约 ±{np.rad2deg(assumed_motor[1]):.2f}°）是当前控制范围，'
             '**未证实是真实电机机械限位**。', '',
             '下表采用当前脚踝项目的电机零位与符号约定；尚未和 xcbot 实机编码器零位、方向或减速比标定。', '',
             '![关节盒、机构可达性和电机角度区间](fig5_xcbot_limits.png)', '',
             '| 电机 | 可达姿态的近似最小角 (rad / °) | 近似最大角 (rad / °) |',
             '|---|---:|---:|']
    for item in intervals:
        lines.append(f'| {item["side"]} {item["motor"]} | '
                     f'{item["min_rad"]:.5f} / {item["min_deg"]:.2f} | '
                     f'{item["max_rad"]:.5f} / {item["max_deg"]:.2f} |')
    lines += ['', '这里每行是电机角在二维关节姿态集合上的投影范围；'
              '两个电机不能在各自区间内独立任意组合。极值来自网格扫描，非严格全局界。', '']
    for side in ('L','R'):
        s = sides[side]
        lines.append(f'- {side}：{s["joint_samples"]} 个关节样本（每轴 {s["grid_size_per_axis"]} 点，'
                     f'步长约 {s["grid_step_deg"]["pitch"]:.3f}°），'
                     f'{s["geometrically_unreachable"]} 个 IK 不可达；'
                     f'{s["reachable_exceeding_assumed_motor_limit"]} 个虽可达、'
                     f'但超出当前假设的电机 ±{assumed_motor[1]:g} rad。')
    lines += ['', '## 当前暂定仿真框', '',
              f'Pitch `{current["pitch"]} rad`、Roll `{current["roll"]} rad` 的四电机近似区间：', '',
              '| 电机 | 最小角 (°) | 最大角 (°) |', '|---|---:|---:|']
    for side in ('L','R'):
        for item in current_sides[side]['intervals']:
            lines.append(f'| {item["side"]} {item["motor"]} | '
                         f'{item["min_deg"]:.2f} | {item["max_deg"]:.2f} |')
    current_ok = all(current_sides[side]['geometrically_unreachable'] == 0 and
                     current_sides[side]['reachable_exceeding_assumed_motor_limit'] == 0
                     for side in ('L', 'R'))
    lines += ['', ('在本次网格上，当前仿真框内所有姿态均解析 IK 可达，'
                  f'也都落在假设电机 ±{assumed_motor[1]:g} rad 内。'
                  if current_ok else '当前仿真框内存在 IK 不可达或超出电机范围的姿态，须收缩限位。'), '',
              '边界上的不可达区域说明不能把 URDF 的整个关节角矩形直接当作本并联机构的工作空间。'
              '由于没有球铰摆角、碰撞和真实执行器止挡，这些区间只用于模型分析与论文图示，'
              '不应直接作为实机驱动命令。', '',
              '运行 `venv/bin/python scripts/analyze_xcbot_limits.py --urdf /path/to/xcbot_v14.urdf`'
              ' 可再次核对 URDF 的角度和轴方向；单独运行无需 xcbot 工作区。', '']
    (out/'xcbot_joint_to_motor.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results',
                        help='result directory; figures go into its paper subdirectory')
    parser.add_argument('--urdf', type=Path, help='optionally verify the source xcbot URDF')
    parser.add_argument('--grid-size', type=int, default=1401,
                        help='samples per joint axis for motor extrema (default: 1401)')
    args, _ = parser.parse_known_args()
    if args.grid_size < 3:
        raise ValueError('grid-size must be >= 3')
    ankle = CustomParallelAnkle()
    snapshot = ankle.config['xcbot_urdf_joint_limits_rad']
    checks = verify_urdf(args.urdf, snapshot) if args.urdf else None
    assumed_motor = ankle.config['assumed_limits_rad']['motor']
    sides = {side: summarize_side(ankle, side, snapshot[side], args.grid_size,
                                  assumed_motor) for side in ('L','R')}
    current = ankle.config['assumed_limits_rad']
    current_joint_limits = {'pitch': current['pitch'], 'roll': current['roll']}
    current_sides = {side: summarize_side(ankle, side, current_joint_limits, args.grid_size,
                                          assumed_motor) for side in ('L','R')}
    out = args.output.resolve()/'paper'
    out.mkdir(parents=True, exist_ok=True)
    intervals = [item for side in ('L','R') for item in sides[side]['intervals']]
    plot(ankle, snapshot, assumed_motor, intervals, out)
    write_report(out, snapshot, checks, sides, current_sides, assumed_motor, current)
    print(f'xcbot limits: {out}; IK reachable '
          f'{sides["L"]["geometrically_reachable"]}/{sides["L"]["joint_samples"]} '
          'joint samples per mirrored side')


if __name__ == '__main__':
    main()
