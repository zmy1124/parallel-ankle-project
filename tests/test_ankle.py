import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from CustomParallelAnkle import CustomParallelAnkle,KinematicsError
from derive_joint_limits import rear_motor_bounds
from cpp_bridge import CppAnkle
from ankle_simulation import AnkleSimulation,mujoco

class AnkleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=CustomParallelAnkle();cls.cpp=CppAnkle()

    def test_closure_fk_and_jacobian(self):
        rng=np.random.default_rng(20261207)
        limits=self.a.config['assumed_limits_rad']
        for side in ('L','R'):
            for q in rng.uniform([limits['pitch'][0],limits['roll'][0]],
                                 [limits['pitch'][1],limits['roll'][1]],(100,2)):
                m=self.a.ik(q,side)
                self.assertLess(max(abs(self.a.closure(q,m,side))),1e-12)
                np.testing.assert_allclose(self.a.fk(m,side),q,atol=1e-9,rtol=0)
                h=1e-6
                Jfd=np.column_stack([(self.a.ik(q+np.eye(2)[j]*h,side)-self.a.ik(q-np.eye(2)[j]*h,side))/(2*h) for j in range(2)])
                np.testing.assert_allclose(self.a.jacobian(q,side),Jfd,atol=1e-7,rtol=0)

    def test_rearward_crank_design_bounds(self):
        for side in ('L','R'):
            bounds, tilts = rear_motor_bounds(self.a,side)
            np.testing.assert_allclose(self.a.ik([0.,0.],side),[0.,0.],atol=1e-12)
            self.assertLess(max(abs(np.array(tilts))),.5)
            A,B0,_,_=self.a.geometry[side]
            for i,(lower,upper) in enumerate(bounds):
                self.assertLessEqual(max(abs(lower),abs(upper)),np.pi/2+1e-12)
                self.assertLessEqual(lower,0.)
                self.assertGreaterEqual(upper,0.)
                v=B0[i]-A[i]
                for motor in (lower,0.,upper):
                    theta=motor/self.a.directions[side][i]
                    x=v[0]*np.cos(theta)+v[2]*np.sin(theta)
                    self.assertLessEqual(x,1e-12)
        # The raw +90° command would put this slightly tilted crank in front.
        A,B0,_,_=self.a.geometry['L']
        v=B0[0]-A[0]
        theta=(np.pi/2)/self.a.directions['L'][0]
        self.assertGreater(v[0]*np.cos(theta)+v[2]*np.sin(theta),0.)

    def test_cross_language_and_power(self):
        rng=np.random.default_rng(4)
        limits=self.a.config['assumed_limits_rad']
        lower=[limits[j][0] for j in ('pitch','roll','pitch','roll')]
        upper=[limits[j][1] for j in ('pitch','roll','pitch','roll')]
        for _ in range(60):
            q=rng.uniform(lower,upper);v=rng.normal(size=4);tau=rng.normal(size=4)*10
            p=self.a.s_to_p(q,v,tau);cpp=self.cpp.convert(q,v,tau)
            np.testing.assert_allclose(cpp,p,atol=1e-9,rtol=0)
            np.testing.assert_allclose(self.cpp.convert(*p,inverse=False),(q,v,tau),atol=1e-8,rtol=0)
            self.assertAlmostEqual(np.dot(v,tau),np.dot(p[1],p[2]),places=10)

    def test_invalid_inputs(self):
        for m in ([np.nan,0],[4,0]):
            with self.assertRaises(KinematicsError):self.a.fk(m)
        with self.assertRaises(KinematicsError):self.cpp.convert([4,0,0,0],[0]*4,[0]*4,inverse=False)
        # Find and verify a truly unreachable pose, rather than only a UI limit.
        bad=None
        for p in np.linspace(-np.pi,np.pi,30):
            for r in np.linspace(-np.pi,np.pi,30):
                try:self.a.ik([p,r])
                except KinematicsError:bad=[p,r];break
            if bad is not None:break
        self.assertIsNotNone(bad)
        with self.assertRaises(KinematicsError):self.cpp.convert(bad+bad,[0]*4,[0]*4)

    def test_mjcf_assembly_away_from_zero(self):
        sim=AnkleSimulation(self.a)
        for side in ('L','R'):
            q=np.array([.43,-.24]);m=self.a.ik(q,side);A,B,C=self.a.points(q,side)
            sim.data.qpos[sim.qadr[f'{side}_pitch']]=q[0];sim.data.qpos[sim.qadr[f'{side}_roll']]=q[1]
            for i in range(2):
                sim.data.qpos[sim.qadr[f'{side}_motor{i}']]=m[i]
                _,B0,C0,_=self.a.geometry[side]
                u=B0[i]-C0[i];u/=np.linalg.norm(u)
                v=self.a._foot_rot(*q).T@(B[i]-C[i]);v/=np.linalg.norm(v)
                quat=np.r_[1+u@v,np.cross(u,v)];quat/=np.linalg.norm(quat)
                adr=sim.model.jnt_qposadr[sim.model.joint(f'{side}_rod_ball{i}').id]
                sim.data.qpos[adr:adr+4]=quat
            mujoco.mj_forward(sim.model,sim.data)
            offset=sim.data.xpos[sim.model.body(f'{side}_base').id]
            for i in range(2):
                np.testing.assert_allclose(sim.data.site(f'{side}_B{i}').xpos-offset,B[i],atol=1e-12)
                np.testing.assert_allclose(sim.data.site(f'{side}_C{i}').xpos-offset,C[i],atol=1e-12)
        self.assertLess(max(sim.closure_error()),1e-12)

    def test_motor_only_dynamic_response(self):
        sim=AnkleSimulation(self.a)
        self.assertEqual(sim.model.nu,4)
        for i in range(4):self.assertIn('motor',sim.model.joint(int(sim.model.actuator_trnid[i,0])).name)
        q=np.array([.2,-.1,.2,.1]);m,_=sim.targets(q)
        for _ in range(1500):sim.step(m,np.zeros(4))
        self.assertLess(max(abs(sim.data.qpos[sim.jq]-q)),.01)
        self.assertLess(max(sim.closure_error()),1e-5)
        self.assertEqual(sum(w.number for w in sim.data.warning),0)

if __name__=='__main__':unittest.main(verbosity=2)
