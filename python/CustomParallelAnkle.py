"""Zhou/Tsagarakis 2018: analytic IK, geometric Jacobian, Newton FK.
q=[pitch,roll], R=Ry(pitch)Rx(roll). Physical encoders m=S*theta,
where theta rotates about +Y. dm=J*dq, tau_joint=J.T*tau_motor. SI units.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

class KinematicsError(ValueError):
    """Unreachable, singular, nonfinite or nonconvergent input."""

@dataclass
class FKInfo:
    iterations: int
    residual_rad: float

def wrap(x):
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi

class CustomParallelAnkle:
    def __init__(self, config_path=None):
        self.config_path = Path(config_path or ROOT / 'config/ankle_geometry.json')
        self.config = json.loads(self.config_path.read_text())
        self.geometry = {}
        for side in ('L', 'R'):
            mirror = np.ones(3) if side == 'L' else np.array(self.config['right_mirror'])
            A, B, C = (np.array([b[k] for b in self.config['left']], dtype=float)*mirror
                       for k in ('A', 'B0', 'C0'))
            length = np.linalg.norm(B-C, axis=1)
            self.geometry[side] = (A, B, C, length)
            for i in range(2):
                for field, value in (('ra', A[i]), ('rb', B[i]), ('rc', C[i])):
                    setattr(self, f'{side}_{field}{i+1}' + ('_0' if field != 'ra' else ''), value)
                setattr(self, f'{side}_rod{i+1}_len', length[i])
        self.directions = {s: np.array(v, dtype=float) for s,v in self.config['motor_directions'].items()}

    @staticmethod
    def _Ry(t):
        c,s=np.cos(t),np.sin(t)
        return np.array([[c,0,s],[0,1,0],[-s,0,c]])

    @staticmethod
    def _Rx(t):
        c,s=np.cos(t),np.sin(t)
        return np.array([[1,0,0],[0,c,-s],[0,s,c]])

    def _foot_rot(self,pitch,roll):
        return self._Ry(pitch) @ self._Rx(roll)

    def _solve_leg_ik(self,pitch,roll,ra,rb_0,rc_0,rod_len):
        p,v=self._foot_rot(pitch,roll)@rc_0-ra,rb_0-ra
        a=p[0]*v[0]+p[2]*v[2]
        b=p[0]*v[2]-p[2]*v[0]
        c=0.5*(p@p+v@v-rod_len**2)-p[1]*v[1]
        d=np.hypot(a,b)
        if not np.isfinite([a,b,c,d]).all() or d<1e-14:
            raise KinematicsError('Degenerate/nonfinite IK input')
        ratio=c/d
        if abs(ratio)>1+1e-12:
            raise KinematicsError('Unreachable rod-length constraint')
        alpha,beta=np.arctan2(b,a),np.arccos(np.clip(ratio,-1,1))
        roots=wrap(np.array([alpha+beta,alpha-beta]))
        # Select the home crank assembly. Operating-range continuity is tested.
        return float(roots[np.argmin(np.abs(roots))])

    def ik(self,q,side='L',physical=True):
        q=np.asarray(q,dtype=float)
        if q.shape!=(2,) or not np.isfinite(q).all():
            raise KinematicsError('Expected finite [pitch, roll]')
        A,B,C,lengths=self.geometry[side]
        theta=np.array([self._solve_leg_ik(*q,A[i],B[i],C[i],lengths[i]) for i in range(2)])
        return theta*self.directions[side] if physical else theta

    def points(self,q,side='L',motors=None,physical=True):
        A,B0,C0,_=self.geometry[side]
        theta=self.ik(q,side,False) if motors is None else np.asarray(motors,dtype=float)
        if motors is not None and physical:theta=theta*self.directions[side]
        B=np.array([A[i]+self._Ry(theta[i])@(B0[i]-A[i]) for i in range(2)])
        C=(self._foot_rot(*q)@C0.T).T
        return A.copy(),B,C

    def closure(self,q,motors,side='L'):
        _,B,C=self.points(q,side,motors)
        return np.linalg.norm(B-C,axis=1)-self.geometry[side][3]

    def jacobian(self,q,side='L',physical=True):
        pitch,roll=np.asarray(q,dtype=float)
        A,B,C=self.points(q,side)
        rod=C-B
        denom=np.cross(B-A,rod)[:,1]
        if np.min(np.abs(denom))<1e-12:
            raise KinematicsError('Serial singularity: vanishing crank moment arm')
        k=np.cross(C,rod)
        J=np.column_stack((k[:,1],k[:,0]*np.cos(pitch)-k[:,2]*np.sin(pitch)))/denom[:,None]
        if not np.isfinite(J).all():raise KinematicsError('Nonfinite Jacobian')
        return self.directions[side][:,None]*J if physical else J

    def fk(self,motors,side='L',initial=None,physical=True,tol=1e-11,max_iter=60,return_info=False):
        motors=np.asarray(motors,dtype=float)
        if motors.shape!=(2,) or not np.isfinite(motors).all():raise KinematicsError('Expected two finite motor angles')
        if np.any(np.abs(motors)>np.pi):raise KinematicsError('Motor angles outside home-assembly [-pi, pi]')
        q=np.zeros(2) if initial is None else np.array(initial,dtype=float).copy()
        for n in range(max_iter+1):
            e=wrap(self.ik(q,side,physical)-motors)
            residual=float(np.linalg.norm(e))
            if residual<tol:return (q,FKInfo(n,residual)) if return_info else q
            J=self.jacobian(q,side,physical)
            if np.linalg.cond(J)>1e10:raise KinematicsError('Parallel singularity during FK')
            delta=np.linalg.solve(J,e)
            delta*=min(1.,0.3/max(np.linalg.norm(delta),1e-15))
            accepted=False
            for i in range(14):
                trial=q-0.5**i*delta
                try:err=np.linalg.norm(wrap(self.ik(trial,side,physical)-motors))
                except KinematicsError:continue
                if err<residual:
                    q,accepted=trial,True
                    break
            if not accepted:raise KinematicsError('FK line search failed')
        raise KinematicsError(f'FK did not converge after {max_iter} iterations')

    def within_limits(self,q,motors):
        lim=self.config['assumed_limits_rad']
        return (lim['pitch'][0]<=q[0]<=lim['pitch'][1] and lim['roll'][0]<=q[1]<=lim['roll'][1]
                and np.all(np.asarray(motors)>=lim['motor'][0]) and np.all(np.asarray(motors)<=lim['motor'][1]))

    def s_to_p(self,q,velocity,torque):
        out=[np.empty(4) for _ in range(3)]
        for i,side in enumerate(('L','R')):
            sl=slice(2*i,2*i+2);J=self.jacobian(np.asarray(q)[sl],side)
            out[0][sl]=self.ik(np.asarray(q)[sl],side)
            out[1][sl]=J@np.asarray(velocity)[sl]
            out[2][sl]=np.linalg.solve(J.T,np.asarray(torque)[sl])
        return tuple(out)

    def p_to_s(self,motors,velocity,torque,initial=None):
        out=[np.empty(4) for _ in range(3)]
        for i,side in enumerate(('L','R')):
            sl=slice(2*i,2*i+2)
            out[0][sl]=self.fk(np.asarray(motors)[sl],side,None if initial is None else np.asarray(initial)[sl])
            J=self.jacobian(out[0][sl],side)
            out[1][sl]=np.linalg.solve(J,np.asarray(velocity)[sl])
            out[2][sl]=J.T@np.asarray(torque)[sl]
        return tuple(out)

    def plot_3d_skeleton(self,pitch,roll,leg='L'):
        import matplotlib.pyplot as plt
        fig=plt.figure(figsize=(8,8));ax=fig.add_subplot(projection='3d')
        A,B,C=self.points([pitch,roll],leg)
        for i in range(2):
            for p,end,color in ((A[i],B[i],'#ed9b40'),(B[i],C[i],'#3288bd'),(C[i],np.zeros(3),'#37a08b')):
                ax.plot(*np.array([p,end]).T,color=color,marker='o',lw=3)
        ax.set(xlabel='X [m]',ylabel='Y [m]',zlabel='Z [m]',title=f'{leg}: pitch={np.rad2deg(pitch):.1f}, roll={np.rad2deg(roll):.1f} deg')
        ax.set_box_aspect((1,1,2));plt.show()

if __name__=='__main__':CustomParallelAnkle().plot_3d_skeleton(0.3,0.2)
