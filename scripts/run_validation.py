#!/usr/bin/env python3
"""Reproducible metrics + plots + actual MuJoCo playback (no pose teleporting)."""
import argparse,base64,csv,hashlib,json,os,platform,sys,time
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('MPLBACKEND','Agg')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'python'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from CustomParallelAnkle import CustomParallelAnkle,KinematicsError
from cpp_bridge import CppAnkle
from ankle_simulation import AnkleSimulation,generate_model,reference,mujoco

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'savefig.dpi':160})
COLORS=['#159c91','#ef923b','#426fc4','#ad6ec4']


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def mathematical_validation(a,cpp,out):
    rows=[];summary={}
    # Exact assumed operating rectangle, independently for left and right.
    for side in ('L','R'):
        for p in np.linspace(*a.config['assumed_limits_rad']['pitch'],41):
            for r in np.linspace(*a.config['assumed_limits_rad']['roll'],25):
                q=np.array([p,r]);row={'side':side,'pitch_rad':p,'roll_rad':r}
                try:
                    m=a.ik(q,side);J=a.jacobian(q,side)
                    recovered,info=a.fk(m,side,return_info=True)
                    h=1e-6;eye=np.eye(2)
                    Jfd=np.column_stack([(a.ik(q+h*eye[i],side)-a.ik(q-h*eye[i],side))/(2*h) for i in range(2)])
                    velocity=np.array([.5,-.3]);torque=np.array([10.,5.])
                    dm=J@velocity;tm=np.linalg.solve(J.T,torque)
                    row.update(status='ok',fk_error_rad=float(max(abs(recovered-q))),closure_error_m=float(max(abs(a.closure(q,m,side)))),jacobian_fd_error=float(max(abs(J-Jfd).ravel())),condition=float(np.linalg.cond(J)),iterations=info.iterations,power_error_W=float(abs(velocity@torque-dm@tm)),motor0_rad=m[0],motor1_rad=m[1])
                except (KinematicsError,np.linalg.LinAlgError) as e:
                    row.update(status=str(e),fk_error_rad=np.nan,closure_error_m=np.nan,jacobian_fd_error=np.nan,condition=np.nan,iterations=-1,power_error_W=np.nan,motor0_rad=np.nan,motor1_rad=np.nan)
                rows.append(row)
    save_csv(out/'kinematics.csv',rows)
    ok=[r for r in rows if r['status']=='ok']
    summary={'samples':len(rows),'successful':len(ok),'failed':len(rows)-len(ok),'pitch_range_rad':a.config['assumed_limits_rad']['pitch'],'roll_range_rad':a.config['assumed_limits_rad']['roll']}
    for name in ('fk_error_rad','closure_error_m','jacobian_fd_error','condition','iterations','power_error_W'):
        v=np.array([r[name] for r in ok]);summary[name]={'max':float(max(v)),'rms':float(np.sqrt(np.mean(v*v))),'median':float(np.median(v))}
    # Finite differences above are independent of the analytical Jacobian;
    # this cross-language comparison checks implementation/sign agreement.
    rng=np.random.default_rng(20261207);diff=[];roundtrip=[]
    for _ in range(300):
        q=rng.uniform([a.config['assumed_limits_rad'][j][0] for j in ('pitch','roll','pitch','roll')],[a.config['assumed_limits_rad'][j][1] for j in ('pitch','roll','pitch','roll')]);v=rng.normal(size=4);tau=rng.normal(size=4)*10
        py=a.s_to_p(q,v,tau);cp=cpp.convert(q,v,tau)
        diff.append(np.max(np.abs(np.array(py)-np.array(cp)),axis=1))
        recovered=cpp.convert(*cp,inverse=False)
        roundtrip.append(np.max(np.abs(np.array(recovered)-np.array([q,v,tau])),axis=1))
    summary['cpp_python_max_errors_position_velocity_torque']=np.max(diff,axis=0).tolist()
    summary['cpp_roundtrip_max_errors_position_velocity_torque']=np.max(roundtrip,axis=0).tolist()
    bench={};q=np.array([.2,-.1]);m=a.ik(q)
    for name,fn in [('python_ik_one_ankle',lambda:a.ik(q)),('python_fk_cold_one_ankle',lambda:a.fk(m)),('cpp_ik_qvt_both_ankles_via_ctypes',lambda:cpp.convert([.2,-.1,.2,.1],[0]*4,[0]*4))]:
        for _ in range(20):fn()
        ts=[]
        for _ in range(500):
            t=time.perf_counter_ns();fn();ts.append((time.perf_counter_ns()-t)/1000)
        bench[name]={'median_us':float(np.median(ts)),'p95_us':float(np.percentile(ts,95))}
    summary['runtime_non_realtime_benchmark']=bench
    return summary,rows


def workspace(a,out):
    pitch=np.arange(-70,71,2);roll=np.arange(-44,45,2)
    rows=[];maps={}
    for side in ('L','R'):
        maps[side]={key:np.full((len(roll),len(pitch)),np.nan) for key in ['condition','sigma_min','state']}
        for ri,r in enumerate(roll):
            for pi,p in enumerate(pitch):
                q=np.deg2rad([p,r]);row={'side':side,'pitch_deg':int(p),'roll_deg':int(r),'geometric_reachable':False,'within_assumed_limits':False,'condition':np.nan,'sigma_min':np.nan,'motor0_deg':np.nan,'motor1_deg':np.nan}
                maps[side]['state'][ri,pi]=0
                try:
                    m=a.ik(q,side);J=a.jacobian(q,side)
                    sv=np.linalg.svd(J,compute_uv=False);cond=sv[0]/sv[-1]
                    limited=a.within_limits(q,m)
                    row.update(geometric_reachable=True,within_assumed_limits=bool(limited),condition=float(cond),sigma_min=float(sv[-1]),motor0_deg=float(np.rad2deg(m[0])),motor1_deg=float(np.rad2deg(m[1])))
                    maps[side]['condition'][ri,pi]=cond;maps[side]['sigma_min'][ri,pi]=sv[-1];maps[side]['state'][ri,pi]=2 if limited else 1
                except KinematicsError:pass
                rows.append(row)
    save_csv(out/'workspace.csv',rows)
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    extent=[pitch[0]-1,pitch[-1]+1,roll[0]-1,roll[-1]+1]
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Rectangle
    for j,side in enumerate(('L','R')):
        im=axes[0,j].imshow(maps[side]['state'],origin='lower',extent=extent,aspect='auto',cmap=ListedColormap(['#e8edf2','#8fb8cd','#169b8f']),vmin=0,vmax=2)
        axes[0,j].set_title(f'{side}: reachability / assumed operating box')
        axes[1,j].imshow(np.log10(maps[side]['condition']),origin='lower',extent=extent,aspect='auto',cmap='magma',vmin=0,vmax=2)
        axes[1,j].set_title(f'{side}: log10 condition number of d(motor)/d(joint)')
        for ax in axes[:,j]:
            lim=a.config['assumed_limits_rad'];ax.add_patch(Rectangle(np.rad2deg([lim['pitch'][0],lim['roll'][0]]),np.rad2deg(lim['pitch'][1]-lim['pitch'][0]),np.rad2deg(lim['roll'][1]-lim['roll'][0]),fill=False,edgecolor='#ee8a26',lw=1.6))
            ax.set(xlabel='Pitch [deg]',ylabel='Roll [deg]');ax.grid(False)
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm=plt.Normalize(0,2),cmap='magma'),ax=axes[1,:],label='log10 condition number')
    fig.suptitle('Gray: unreachable | Blue: geometry only | Green: assumed limits\nNo collision, joint-stop or hardware torque feasibility is claimed',fontsize=12)
    fig.savefig(out/'workspace.png');plt.close(fig)
    return {'grid_pitch_deg':[-70,70,2],'grid_roll_deg':[-44,44,2],'samples':len(rows),'geometrically_reachable':sum(r['geometric_reachable'] for r in rows),'within_assumed_limits':sum(r['within_assumed_limits'] for r in rows)}


def dynamic_case(a,case,out,duration,render=False):
    sim=AnkleSimulation(a);dt=sim.model.opt.timestep
    steps=int(round(duration/dt));rows=[];frames=[];renderer=None
    if render:
        renderer=mujoco.Renderer(sim.model,600,960)
        camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,.14];camera.distance=.88;camera.azimuth=135;camera.elevation=-20
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    # Prepare exact sampled command and velocity before stepping; no IK time
    # measurements are mixed into physical simulation time.
    targets=[]
    for i in range(steps+1):
        q,dq=reference(i*dt,case);m,dm=sim.targets(q,dq)
        for k,side in enumerate(('L','R')):
            if not a.within_limits(q[k*2:k*2+2],m[k*2:k*2+2]):raise RuntimeError(f'{case} target outside assumed limits')
        targets.append((q,m,dm))
    estimate=np.zeros(4);fk_failures=0;saturated=0;active_commands=0;max_raw_torque=0.
    for i in range(steps):
        q,m,dm=targets[i];raw=sim.step(m,dm)
        if sim.data.time>=1:
            saturated+=int(np.count_nonzero(abs(raw)>sim.settings['motor_torque_limit_Nm']));active_commands+=4
            max_raw_torque=max(max_raw_torque,float(max(abs(raw))))
        if i%5==4:
            qref=targets[i+1][0];actual=sim.data.qpos[sim.jq].copy();motors=sim.data.qpos[sim.mq].copy()
            for k,side in enumerate(('L','R')):
                sl=slice(2*k,2*k+2)
                try:estimate[sl]=a.fk(motors[sl],side,initial=estimate[sl])
                except KinematicsError:estimate[sl]=np.nan;fk_failures+=1
            row={'time_s':float(sim.data.time)}
            for j,name in enumerate(('L_pitch','L_roll','R_pitch','R_roll')):
                row[f'{name}_target_deg']=float(np.rad2deg(qref[j]));row[f'{name}_actual_deg']=float(np.rad2deg(actual[j]));row[f'{name}_fk_deg']=float(np.rad2deg(estimate[j]))
            for j,name in enumerate(('L_upper','L_lower','R_upper','R_lower')):
                row[f'{name}_motor_target_rad']=float(m[j]);row[f'{name}_motor_rad']=float(motors[j]);row[f'{name}_torque_Nm']=float(sim.data.ctrl[j]);row[f'{name}_closure_m']=float(sim.closure_error()[j])
            rows.append(row)
        if render and i%50==49:
            renderer.update_scene(sim.data,camera=camera);im=Image.fromarray(renderer.render())
            draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,75),fill='#14212d')
            actual=np.rad2deg(sim.data.qpos[sim.jq]);qref=np.rad2deg(targets[i+1][0])
            draw.text((20,10),f'ACTUAL MuJoCo closed-chain simulation | t = {sim.data.time:5.2f} s',font=font,fill='white')
            draw.text((20,40),f'L pitch {actual[0]:6.2f} / ref {qref[0]:6.2f} deg     L roll {actual[1]:6.2f} / ref {qref[1]:6.2f} deg',font=font,fill='#85d5c9')
            frames.append(im)
    if renderer:renderer.close()
    save_csv(out/f'trajectory_{case}.csv',rows)
    metrics={'duration_s':duration,'evaluation_from_s':1.,'samples':len(rows),'fk_failures':fk_failures,'warnings':int(sum(w.number for w in sim.data.warning)),'motor_saturation_fraction':saturated/max(1,active_commands),'max_raw_torque_Nm':max_raw_torque}
    evaluated=[r for r in rows if r['time_s']>=1]
    for name in ('L_pitch','L_roll','R_pitch','R_roll'):
        e=np.array([r[f'{name}_actual_deg']-r[f'{name}_target_deg'] for r in evaluated]);fk=np.array([r[f'{name}_fk_deg']-r[f'{name}_actual_deg'] for r in evaluated])
        metrics[name]={'tracking_rmse_deg':float(np.sqrt(np.mean(e*e))),'tracking_max_deg':float(max(abs(e))),'encoder_fk_rmse_deg':float(np.sqrt(np.mean(fk*fk))),'encoder_fk_max_deg':float(max(abs(fk)))}
    metrics['max_closure_error_m']=float(max(r[f'{name}_closure_m'] for r in evaluated for name in ('L_upper','L_lower','R_upper','R_lower')))
    metrics['max_applied_torque_Nm']=float(max(abs(r[f'{name}_torque_Nm']) for r in evaluated for name in ('L_upper','L_lower','R_upper','R_lower')))
    if frames:
        frames[0].save(out/'simulation.gif',save_all=True,append_images=frames[1:],duration=50,loop=0,optimize=False)
        frames[len(frames)//3].save(out/'simulation.png')
    return metrics,rows


def plots(out,kin_rows,dynamics):
    coupled=dynamics['coupled'];t=np.array([r['time_s'] for r in coupled])
    fig,axes=plt.subplots(2,2,figsize=(12,7.4),constrained_layout=True)
    for j,name in enumerate(('L_pitch','L_roll')):
        ref=np.array([r[f'{name}_target_deg'] for r in coupled]);act=np.array([r[f'{name}_actual_deg'] for r in coupled]);fk=np.array([r[f'{name}_fk_deg'] for r in coupled])
        axes[0,0].plot(t,ref,'--',color=COLORS[j],alpha=.55);axes[0,0].plot(t,act,color=COLORS[j],label=name)
        axes[0,1].plot(t,act-ref,color=COLORS[j],label=name)
        axes[1,0].plot(t,fk-act,color=COLORS[j],label=name)
    for j,name in enumerate(('L_upper','L_lower')):
        axes[1,1].plot(t,[r[f'{name}_torque_Nm'] for r in coupled],color=COLORS[j],label=name)
    for ax,title,ylabel in zip(axes.ravel(),['Reference (dashed) vs actual foot motion','Dynamic tracking error','Motor encoder FK vs MuJoCo foot angle','Applied motor torque'],['Angle [deg]','Error [deg]','Error [deg]','Torque [N m]']):
        ax.set(title=title,xlabel='Time [s]',ylabel=ylabel);ax.legend(loc='upper right');ax.axvspan(0,1,alpha=.08,color='gray')
    fig.suptitle('Coupled trajectory | fixed shanks, gravity, motor PD only | first 1 s excluded from metrics')
    fig.savefig(out/'tracking.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    ok=[r for r in kin_rows if r['status']=='ok']
    for ax,key,title in zip(axes,['fk_error_rad','jacobian_fd_error','iterations'],['IK -> FK error [rad]','Analytic J vs central difference','Cold-start FK iterations']):
        values=np.array([r[key] for r in ok]);ax.hist(values,bins=25,color='#159c91',edgecolor='white');ax.set(title=title,ylabel='Count');ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,3))
    fig.suptitle('2,050 pose samples: both ankles over the assumed operating rectangle')
    fig.savefig(out/'numerical_validation.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
    for i,(case,rows) in enumerate(dynamics.items()):
        e=[]
        for name in ('L_pitch','L_roll'):
            vals=[r[f'{name}_actual_deg']-r[f'{name}_target_deg'] for r in rows if r['time_s']>=1]
            e.append(np.sqrt(np.mean(np.square(vals))))
        ax.bar(np.arange(2)+i*.18-.27,e,width=.18,color=COLORS[i],label=case)
    ax.set(xticks=[0,1],xticklabels=['Pitch','Roll'],ylabel='Tracking RMSE [deg]',title='Motor-only dynamics: trajectory comparison (left ankle)');ax.legend()
    fig.savefig(out/'comparison.png');plt.close(fig)


def create_report(out,metrics):
    k=metrics['kinematics'];d=metrics['dynamics']['coupled'];lim=metrics['config']['assumed_limits_rad']
    animation='<img src="simulation.gif" alt="MuJoCo 实际运动动画">' if metrics.get('rendered_animation',True) else '<p>本次使用 --no-render，未生成动画；数据与曲线仍来自物理积分。</p>'
    def img(name):return 'data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()
    rows=''.join(f'<tr><td>{c}</td><td>{x["L_pitch"]["tracking_rmse_deg"]:.4f}</td><td>{x["L_roll"]["tracking_rmse_deg"]:.4f}</td><td>{x["max_closure_error_m"]*1e6:.3f}</td><td>{x["max_applied_torque_Nm"]:.3f}</td></tr>' for c,x in metrics['dynamics'].items())
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>并联脚踝 · 仿真验证报告</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#edf2f5;color:#1c3041;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:36px 24px}}header{{background:#173347;color:#fff;border-radius:18px;padding:32px}}h1{{font-size:32px;margin:4px 0}}.sub{{color:#aad7d6}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}}.card,section{{background:white;border-radius:14px;padding:22px;margin-bottom:18px}}.value{{font-size:25px;font-weight:700;color:#128a81}}img{{width:100%;height:auto;border-radius:8px}}.note{{background:#fff5df;border-left:4px solid #ed9b40;padding:16px;margin-top:14px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #e0e7ec;text-align:left}}a{{color:#087e9b}}code{{background:#edf2f5;padding:2px 5px}}@media(max-width:700px){{.cards{{grid-template-columns:repeat(2,1fr)}}main{{padding:16px}}h1{{font-size:25px}}}}
</style><main><header><div class="sub">CUSTOM HUMANOID · 2-RSS-1-U · Zhou & Tsagarakis 2018</div><h1>并联脚踝：从几何解算到闭链仿真</h1><div>双脚镜像机构 / 解析逆解 / Newton 正解 / 电机空间速度与力矩映射</div></header>
<div class="cards"><div class="card">有效位姿<div class="value">{k['successful']} / {k['samples']}</div>左右脚分别验证</div><div class="card">最大正逆解误差<div class="value">{k['fk_error_rad']['max']:.2e}</div>rad · 数学一致性</div><div class="card">复合运动 Pitch RMSE<div class="value">{d['L_pitch']['tracking_rmse_deg']:.4f}°</div>物理仿真跟踪</div><div class="card">最大闭链端点误差<div class="value">{d['max_closure_error_m']*1e6:.3f} μm</div>复合运动 · MuJoCo 约束</div></div>
<section><h2>01 / 实际闭链仿真回放</h2>{animation}<p>蓝色为推杆，橙色为电机曲柄；绿色和紫色分别为左右足。固定小腿，四个电机施加 PD 力矩，Pitch/Roll 无直接执行器。动画来自逐步物理积分，不是按 IK 直接摆放模型。</p><div class="note">几何来自项目现有 A/B0/C0。质量、惯量、PD 增益、20 N·m 扭矩限位及角度限位均为仿真假设；无接触、自碰撞、真实关节止挡或制造误差。因此结果不是实机精度、承载能力或安全工作空间认证。</div></section>
<section><h2>02 / 四组轨迹量化结果</h2><table><tr><th>轨迹</th><th>左 Pitch RMSE / °</th><th>左 Roll RMSE / °</th><th>最大闭链误差 / μm</th><th>最大电机力矩 / N·m</th></tr>{rows}</table><p>每组 {d['duration_s']:g} s，1 kHz 积分，200 Hz 导出；统计剔除前 1 s。左右脚全部指标见 metrics.json。</p><img src="{img('tracking.png')}"><img src="{img('comparison.png')}"></section>
<section><h2>03 / 工作空间与雅可比</h2><img src="{img('workspace.png')}"><p>橙框为当前暂定仿真范围：Pitch {lim['pitch']} rad，Roll {lim['roll']} rad，电机 {lim['motor']} rad。绿色同时通过几何与这些假设角度限位。xcbot v14 URDF 中左右脚 Pitch/Roll 均为 ±0.8 rad；其关节矩形不能直接等同于本并联机构的工作空间，详见 <a href="paper/xcbot_joint_to_motor.md">关节到电机角度分析</a>和<a href="paper/motor_to_joint.md">电机约束反推</a>。图中空白或灰色不能据此解释为实际碰撞边界。</p></section>
<section><h2>04 / 独立数值检查</h2><img src="{img('numerical_validation.png')}"><p>杆长约束残差 + FK 冷启动回环 + 雅可比中心差分 + 虚功功率一致性 + C++/Python 对照 + MuJoCo 非零位姿端点检查。</p><p>C++/Python 位置、速度、力矩最大差异：<code>{k['cpp_python_max_errors_position_velocity_torque']}</code>。</p></section>
<section><h2>05 / 复现与下载</h2><p><a href="metrics.json">全部指标 JSON</a> · <a href="kinematics.csv">正逆解 CSV</a> · <a href="workspace.csv">工作空间 CSV</a> · <a href="trajectory_coupled.csv">复合轨迹 CSV</a> · <a href="report.md">中文报告</a></p><pre>./run_validation.sh\n./run_interactive.sh</pre><p>参考：<a href="https://doi.org/10.1115/1.4040886">Zhou & Tsagarakis 2018</a>；<a href="https://github.com/RRGGZZ/parallel-ankle-sim">parallel-ankle-sim</a> 的分析/仿真对照流程；<a href="https://github.com/Roboparty/roboparty_inference">RoboParty</a> 的 Q/V/τ 映射接口。未复制第三方项目源代码。</p></section></main></html>'''
    (out/'report.html').write_text(html)
    lines=['# 自研并联脚踝：可复现实验报告','',f"生成时间（UTC）：{metrics['generated_utc']}",'',
      '## 参数与适用范围','几何坐标沿用项目原始 C++，右脚按 Y 镜像。旋转为 Ry(pitch)Rx(roll)。长度单位 m，角度 rad。',
      '质量、惯量、限位、阻尼、控制增益均为仿真假设。固定小腿、无接触/碰撞；数值误差不是实机精度。',
      '', '## 数学验证',f"- 位姿 {k['samples']}，成功 {k['successful']}，失败 {k['failed']}。"]
    for name in ('fk_error_rad','closure_error_m','jacobian_fd_error','condition','iterations','power_error_W'):
        lines.append(f"- {name}: {k[name]}")
    lines+=['',f"C++/Python 最大差异（位置 rad，速度 rad/s，力矩 N·m）：{k['cpp_python_max_errors_position_velocity_torque']}",'',
        '## xcbot 关节限位对照',f'xcbot v14 URDF 中左右脚 Pitch/Roll 均为 [-0.8, 0.8] rad；当前暂定仿真框为 Pitch {lim["pitch"]}、Roll {lim["roll"]} rad，电机 {lim["motor"]} rad。原界面 Roll ±0.4 rad 已保留在 Git 历史中。详见 [映射区间](paper/xcbot_joint_to_motor.md)与[电机反推关节区域](paper/motor_to_joint.md)。','',
        '## 物理仿真','角度由电机 PD 驱动闭链获得，不直接写入足部关节位置。1 kHz 积分，200 Hz CSV，首 1 s 不计入指标。','',
        '| 轨迹 | 左 Pitch RMSE (°) | 左 Roll RMSE (°) | 最大端点误差 (m) | 最大电机力矩 (N·m) |','|---|---:|---:|---:|---:|']
    for case,x in metrics['dynamics'].items():lines.append(f"| {case} | {x['L_pitch']['tracking_rmse_deg']:.6f} | {x['L_roll']['tracking_rmse_deg']:.6f} | {x['max_closure_error_m']:.3e} | {x['max_applied_torque_Nm']:.6f} |")
    lines+=['','完整的左右脚、编码器 FK 对照、饱和率及 warning 见 [metrics.json](metrics.json)。',
      '','## 重要修复','- 原 XML connect anchor 使用了全局坐标；MuJoCo 实际按 body1 局部坐标解释。改成实际端点 site1/site2。',
      '- 原 Python 交互调用了不存在的 s_to_p；已补齐 FK/Jacobian/QVT。','- 将外部电机方向写进 MuJoCo 电机轴；不会将外部编码器角度误当内部 +Y 角度。',
      '- 不可达输入和未收敛 FK 显式报错，不再回退为零角度。','- 配置 JSON 是 Python/C++/MJCF 共同参数来源；C++ 头文件由 CMake 生成。',
      '', '## 复现','在项目根目录运行 `./run_validation.sh`；桌面交互 `./run_interactive.sh`。','',
      '## 参考','- https://doi.org/10.1115/1.4040886','- https://github.com/RRGGZZ/parallel-ankle-sim','- https://github.com/Roboparty/roboparty_inference/blob/master/src/utils/decouple_rpo.cpp','- https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-connect']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--duration',type=float,default=8.);p.add_argument('--no-render',action='store_true');p.add_argument('--output',type=Path,default=ROOT/'results');args=p.parse_args()
    if args.duration<2:raise ValueError('Duration must be >= 2 s')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);a=CustomParallelAnkle();cpp=CppAnkle()
    generate_model(a)
    # Repair legacy filename as well; untouched original is in backup/.
    (ROOT/'model/custom_ankle_pure.xml').write_text((ROOT/'model/custom_ankle_validated.xml').read_text())
    print('1/4: mathematical validation',flush=True);kin,kin_rows=mathematical_validation(a,cpp,out)
    print('2/4: workspace scan',flush=True);ws=workspace(a,out)
    metrics={};series={}
    print('3/4: MuJoCo physical simulation',flush=True)
    for case in ('pitch','roll','coupled','boundary'):
        metrics[case],series[case]=dynamic_case(a,case,out,args.duration,render=case=='coupled' and not args.no_render)
        print(case,metrics[case]['L_pitch']['tracking_rmse_deg'],metrics[case]['L_roll']['tracking_rmse_deg'],flush=True)
    from datetime import datetime,timezone
    result={'generated_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'numpy':np.__version__,'mujoco':mujoco.__version__,'platform':platform.platform()},'config':a.config,'config_sha256':hashlib.sha256(a.config_path.read_bytes()).hexdigest(),'kinematics':kin,'workspace':ws,'dynamics':metrics,'rendered_animation':not args.no_render}
    # Verification gates are declared independently of measured output.
    checks={'all_kinematics_solved':kin['failed']==0,'fk_error_below_1e-8_rad':kin['fk_error_rad']['max']<1e-8,'jacobian_error_below_1e-6':kin['jacobian_fd_error']['max']<1e-6,'closure_below_1e-10_m':kin['closure_error_m']['max']<1e-10,'cpp_python_agreement':max(kin['cpp_python_max_errors_position_velocity_torque'])<1e-8,'dynamic_no_warnings':all(x['warnings']==0 and x['fk_failures']==0 for x in metrics.values()),'dynamic_closure_below_1e-4_m':all(x['max_closure_error_m']<1e-4 for x in metrics.values())}
    result['verification_checks']=checks;result['all_checks_passed']=all(checks.values())
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print('4/4: plots and report',flush=True);plots(out,kin_rows,series);create_report(out,result)
    print(json.dumps({'all_checks_passed':result['all_checks_passed'],'kinematics':kin,'report':str(out/'report.html')},indent=2))
    if not result['all_checks_passed']:raise SystemExit(1)

if __name__=='__main__':main()
