"""Generate and step an actual MuJoCo closed-chain model from shared geometry.
Only the four physical motors are actuated. No direct foot actuation or pose
writes during stepping. Sites identify the physical rod endpoints explicitly.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from CustomParallelAnkle import CustomParallelAnkle, ROOT


def vec(v):return ' '.join(f'{float(x):.12g}' for x in v)

def element(parent,tag,**attrs):
    return ET.SubElement(parent,tag,{k:str(v) for k,v in attrs.items()})


def generate_model(ankle=None,destination=None):
    a=ankle or CustomParallelAnkle();s=a.config['simulation_assumptions']
    r=ET.Element('mujoco',model='Custom parallel ankle - L and R')
    element(r,'compiler',angle='radian')
    element(r,'option',timestep=s['timestep_s'],gravity=vec(s['gravity']),integrator='implicitfast',solver='Newton',iterations='100',tolerance='1e-12')
    default=element(r,'default')
    element(default,'geom',contype='0',conaffinity='0',density='0')
    element(default,'site',size='0.006',rgba='1 0.85 0.3 1',group='0')
    element(default,'equality',solref=vec(s['closure_solref']),solimp=vec(s['closure_solimp']))
    visual=element(r,'visual');element(visual,'global',offwidth='1100',offheight='800')
    element(visual,'headlight',ambient='0.4 0.4 0.4',diffuse='0.8 0.8 0.8')
    element(r,'statistic',center='0 0 0.15',extent='0.7')
    asset=element(r,'asset')
    element(asset,'texture',name='grid',type='2d',builtin='checker',rgb1='.14 .18 .23',rgb2='.19 .24 .30',width='256',height='256')
    element(asset,'material',name='grid',texture='grid',texrepeat='4 4',reflectance='.1')
    w=element(r,'worldbody');element(w,'light',pos='1 -1 2',dir='-1 1 -2',directional='true')
    element(w,'geom',type='plane',pos='0 0 -0.07',size='1 1 .02',material='grid')
    eq=element(r,'equality');act=element(r,'actuator')
    for side,y,color in [('L',.16,'.18 .72 .68 1'),('R',-.16,'.4 .55 .88 1')]:
        A,B,C,_=a.geometry[side]
        base=element(w,'body',name=f'{side}_base',pos=vec([0,y,0]))
        element(base,'geom',type='capsule',fromto='0 0 .04 0 0 .33',size='.013',rgba='.55 .63 .7 .35')
        element(base,'geom',type='box',pos='0 0 .345',size='.06 .075 .012',rgba='.24 .3 .4 1')
        element(base,'site',name=f'{side}_origin',pos='0 0 0',rgba='1 1 1 1')
        pitch=element(base,'body',name=f'{side}_pitch_link')
        element(pitch,'inertial',pos='0 0 0',mass=s['pitch_mass_kg'],diaginertia='1e-4 1e-4 1e-4')
        element(pitch,'joint',name=f'{side}_pitch',type='hinge',axis='0 1 0',damping=s['joint_damping'])
        foot=element(pitch,'body',name=f'{side}_foot')
        element(foot,'inertial',pos=vec(s['foot_com_m']),mass=s['foot_mass_kg'],diaginertia=vec(s['foot_inertia_kg_m2']))
        element(foot,'joint',name=f'{side}_roll',type='hinge',axis='1 0 0',damping=s['joint_damping'])
        element(foot,'geom',type='box',pos='.035 0 -.014',size='.11 .052 .009',rgba=color)
        element(foot,'geom',type='capsule',fromto='0 0 0 .13 0 0',size='.004',rgba='.95 .95 .95 1')
        for i in range(2):
            v=B[i]-C[i]
            element(foot,'site',name=f'{side}_C{i}',pos=vec(C[i]))
            rod=element(foot,'body',name=f'{side}_rod{i}',pos=vec(C[i]))
            element(rod,'inertial',pos=vec(v/2),mass=s['rod_mass_kg'],diaginertia='1e-4 1e-4 1e-5')
            element(rod,'joint',name=f'{side}_rod_ball{i}',type='ball',damping='.01')
            element(rod,'geom',type='capsule',fromto=vec(np.r_[np.zeros(3),v]),size='.004',rgba='.24 .59 .95 1')
            element(rod,'site',name=f'{side}_rod_tip{i}',pos=vec(v),rgba='.9 .9 .9 1')
            motor=element(base,'body',name=f'{side}_crank{i}',pos=vec(A[i]))
            element(motor,'inertial',pos=vec((B[i]-A[i])/2),mass=s['crank_mass_kg'],diaginertia='1e-4 1e-4 1e-4')
            # Use physical encoder coordinates directly: theta_internal = sign * m.
            element(motor,'joint',name=f'{side}_motor{i}',type='hinge',axis=vec([0,a.directions[side][i],0]),damping=s['motor_damping'],armature=s['motor_armature'])
            element(motor,'geom',type='capsule',fromto=vec(np.r_[np.zeros(3),B[i]-A[i]]),size='.007',rgba='1 .58 .16 1')
            element(motor,'geom',type='sphere',size='.015',rgba='.6 .68 .74 1')
            element(motor,'site',name=f'{side}_B{i}',pos=vec(B[i]-A[i]))
            element(eq,'connect',name=f'{side}_closure{i}',site1=f'{side}_B{i}',site2=f'{side}_rod_tip{i}')
            limit=s['motor_torque_limit_Nm']
            element(act,'motor',name=f'{side}_drive{i}',joint=f'{side}_motor{i}',gear='1',ctrllimited='true',ctrlrange=vec([-limit,limit]))
    ET.indent(r,space='  ')
    dest=Path(destination or ROOT/'model/custom_ankle_validated.xml')
    dest.write_text('<!-- Generated from config/ankle_geometry.json; see README for uncalibrated assumptions. -->\n'+ET.tostring(r,encoding='unicode'))
    return dest


def reference(t,case='coupled'):
    """Smooth start; returns [L_pitch,L_roll,R_pitch,R_roll], radians."""
    specs={'pitch':(15,0,.3,.3),'roll':(0,10,.3,.3),'coupled':(20,12,.3,.45),'boundary':(40,20,.15,.225)}
    p,r,fp,fr=specs[case]
    amp=np.deg2rad([p,r]);w=2*np.pi*np.array([fp,fr])
    ramp=0.5*(1-np.cos(np.pi*t)) if t<1 else 1.
    dramp=0.5*np.pi*np.sin(np.pi*t) if t<1 else 0.
    q=amp*np.sin(w*t)*ramp;dq=amp*(w*np.cos(w*t)*ramp+np.sin(w*t)*dramp)
    return np.r_[q,q*[1,-1]],np.r_[dq,dq*[1,-1]]


class AnkleSimulation:
    def __init__(self,ankle=None,path=None):
        self.ankle=ankle or CustomParallelAnkle()
        self.model=mujoco.MjModel.from_xml_path(str(path or generate_model(self.ankle)))
        self.data=mujoco.MjData(self.model)
        self.settings=self.ankle.config['simulation_assumptions']
        names=[f'{s}_{n}' for s in ('L','R') for n in ('pitch','roll','motor0','motor1')]
        self.qadr={n:self.model.jnt_qposadr[self.model.joint(n).id] for n in names}
        self.vadr={n:self.model.jnt_dofadr[self.model.joint(n).id] for n in names}
        self.jnames=[f'{s}_{j}' for s in ('L','R') for j in ('pitch','roll')]
        self.mnames=[f'{s}_motor{i}' for s in ('L','R') for i in range(2)]
        self.jq=np.array([self.qadr[n] for n in self.jnames]);self.mq=np.array([self.qadr[n] for n in self.mnames])
        self.mv=np.array([self.vadr[n] for n in self.mnames])
        self.site_pairs=[(self.model.site(f'{s}_B{i}').id,self.model.site(f'{s}_rod_tip{i}').id) for s in ('L','R') for i in range(2)]
        mujoco.mj_forward(self.model,self.data)

    def targets(self,q,dq=None):
        dq=np.zeros(4) if dq is None else dq
        return self.ankle.s_to_p(q,dq,np.zeros(4))[:2]

    def step(self,motor_target,motor_velocity):
        raw=self.settings['kp']*(motor_target-self.data.qpos[self.mq])+self.settings['kd']*(motor_velocity-self.data.qvel[self.mv])
        self.data.ctrl[:]=np.clip(raw,-self.settings['motor_torque_limit_Nm'],self.settings['motor_torque_limit_Nm'])
        mujoco.mj_step(self.model,self.data)
        # mj_step leaves some derived position fields at the pre-integration state.
        mujoco.mj_forward(self.model,self.data)
        return raw

    def closure_error(self):
        return np.array([np.linalg.norm(self.data.site_xpos[i]-self.data.site_xpos[j]) for i,j in self.site_pairs])
