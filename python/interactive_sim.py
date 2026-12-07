#!/usr/bin/env python3
"""Native MuJoCo viewer plus explicit position-control sliders.
Joint: 4 foot targets; Motor: 4 physical encoder targets; Demo: coupled motion.
Zero is a valid command in every mode; it is never used as a mode sentinel.
"""
import argparse,time
import numpy as np
from CustomParallelAnkle import CustomParallelAnkle,KinematicsError
from ankle_simulation import AnkleSimulation,reference,mujoco


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--headless',action='store_true');ap.add_argument('--duration',type=float,default=0.);args=ap.parse_args()
    a=CustomParallelAnkle();sim=AnkleSimulation(a)
    if args.headless:
        duration=args.duration or 2.
        while sim.data.time<duration:
            q,dq=reference(sim.data.time);m,dm=sim.targets(q,dq);sim.step(m,dm)
        print('Headless demo OK. Actual [L_pitch,L_roll,R_pitch,R_roll] deg:',np.rad2deg(sim.data.qpos[sim.jq]));return
    import mujoco.viewer
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider,RadioButtons,Button
    fig=plt.figure(figsize=(8.6,6));fig.canvas.manager.set_window_title('Parallel ankle controls - SI geometry / degree sliders')
    fig.text(.08,.94,'Custom parallel ankle | motor-driven closed loop',size=15,weight='bold')
    fig.text(.08,.89,'Fixed shanks / assumed masses and limits / no collision',size=10,color='#576879')
    sliders=[]
    for i,label in enumerate(('L pitch','L roll','R pitch','R roll')):
        ax=fig.add_axes([.22,.73-i*.11,.69,.045]);sliders.append(Slider(ax,label,-90,90,valinit=0,valfmt='%1.2f deg'))
    radio=RadioButtons(fig.add_axes([.08,.08,.2,.19]),('Joint','Motor','Demo'))
    zero=Button(fig.add_axes([.34,.13,.16,.07]),'Zero target')
    note=fig.text(.08,.30,'',size=10,color='#ad5a20')
    actual_text=fig.text(.54,.08,'',size=10)
    state={'mode':'Joint','target':np.zeros(4),'error':''}
    def mode_changed(label):
        state['mode']=label
        vals=sim.data.qpos[sim.mq] if label=='Motor' else sim.data.qpos[sim.jq]
        labels=('L upper','L lower','R upper','R lower') if label=='Motor' else ('L pitch','L roll','R pitch','R roll')
        limits=[a.config['assumed_limits_rad']['motor']]*4 if label=='Motor' else [a.config['assumed_limits_rad'][x] for x in ('pitch','roll','pitch','roll')]
        for i,s in enumerate(sliders):
            s.label.set_text(labels[i]);s.valmin,s.valmax=np.rad2deg(limits[i]);s.ax.set_xlim(s.valmin,s.valmax);s.set_val(np.rad2deg(vals[i]))
    radio.on_clicked(mode_changed);zero.on_clicked(lambda _: [s.set_val(0.) for s in sliders]);mode_changed('Joint')
    plt.show(block=False)
    start=time.perf_counter();last_ui=-1
    with mujoco.viewer.launch_passive(sim.model,sim.data) as viewer:
        viewer.cam.lookat[:]=[0,0,.14];viewer.cam.distance=.88;viewer.cam.azimuth=135;viewer.cam.elevation=-20
        while viewer.is_running() and plt.fignum_exists(fig.number):
            if args.duration and sim.data.time>=args.duration:break
            try:
                if state['mode']=='Demo':q,dq=reference(sim.data.time);m,dm=sim.targets(q,dq)
                elif state['mode']=='Joint':
                    q=np.deg2rad([s.val for s in sliders]);m,dm=sim.targets(q)
                    for k,side in enumerate(('L','R')):
                        if not a.within_limits(q[2*k:2*k+2],m[2*k:2*k+2]):raise KinematicsError('Outside assumed motor/joint limits')
                else:
                    m=np.deg2rad([s.val for s in sliders]);dm=np.zeros(4)
                    for k,side in enumerate(('L','R')):
                        q=a.fk(m[2*k:2*k+2],side,initial=sim.data.qpos[sim.jq[2*k:2*k+2]])
                        if not a.within_limits(q,m[2*k:2*k+2]):raise KinematicsError('Motor target outside assumed ankle limits')
                state['target']=m.copy();state['error']=''
            except KinematicsError as e:
                m,dm=state['target'],np.zeros(4);state['error']='Rejected target; holding last valid target: '+str(e)
            sim.step(m,dm)
            if sim.data.time-last_ui>=1/30:
                viewer.sync();note.set_text(state['error'])
                actual_text.set_text('ACTUAL [deg]\nL P/R: %7.2f / %7.2f\nR P/R: %7.2f / %7.2f'%tuple(np.rad2deg(sim.data.qpos[sim.jq])))
                plt.pause(.001);last_ui=sim.data.time
            delay=sim.data.time-(time.perf_counter()-start)
            if delay>0:time.sleep(min(delay,sim.model.opt.timestep))
    plt.close(fig)

if __name__=='__main__':main()
