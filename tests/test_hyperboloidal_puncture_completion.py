"""Diagnostic puncture completion controls; no production basis is modified."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1]/'validation/hyperboloidal/audit_puncture_completion.py'
spec = importlib.util.spec_from_file_location('puncture_completion_control', path)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class PunctureCompletionTests(unittest.TestCase):
    def setUp(self):
        self.n = np.array([[.3, -.4, .5], [-.4, .1, .7], [.6, .3, -.2]])
        self.n /= np.linalg.norm(self.n,axis=-1)[:,None]
        self.c = np.array([.2,-.3,.1])

    def test_first_completion_exact_flat_source_and_cartesian_jets(self):
        a=2.3; x=.007*self.n
        def call(x):
            r=np.linalg.norm(x,axis=-1)
            return control.radial_vector_jets(x,self.c,-a*r/2,np.full(len(x),-a/2),np.zeros(len(x)))
        W,dW,ddW=call(x)
        flat=np.trace(ddW,axis1=-2,axis2=-1)+np.einsum('njij->ni',ddW)/3
        expected=-8*a/(3*.007)*(self.c-self.n*(self.n@self.c)[:,None])
        np.testing.assert_allclose(flat,expected,rtol=2e-15,atol=1e-12)
        for j in range(3):
            dx=1e-6*np.eye(3)[j]
            samples=[call(x+k*dx) for k in (-2,-1,1,2)]
            for order,jet in ((0,dW),(1,ddW)):
                finite=(samples[0][order]-8*samples[1][order]+8*samples[2][order]-samples[3][order])/(12e-6)
                np.testing.assert_allclose(finite,jet[...,j],rtol=1e-9,atol=1e-9)

    def test_first_completion_removes_curved_inverse_radius_defect(self):
        a=2.3; errors=[]
        for r in (1e-3,1e-4,1e-5):
            x=r*self.n
            jets=control.leading_metric(x,a)
            W,dW,ddW=control.radial_vector_jets(x,self.c,np.full(len(x),-a*r/2),np.full(len(x),-a/2),np.zeros(len(x)))
            value=control.longitudinal_from_jets(*jets,W+self.c,dW,ddW)['div_L']
            errors.append(r*np.max(abs(value)))
        self.assertLess(errors[1],errors[0]/9,errors)
        self.assertLess(errors[2],errors[1]/9,errors)

    def test_second_metric_by_source_has_correct_spin_axis_terms(self):
        b,d,axis=-2.1,4.2,np.array([0.,0.,1.])
        expected=control.second_metric_by_source(self.n,self.c,b,d,axis)
        errors=[]
        for r in (2e-3,1e-3,5e-4):
            x=r*self.n
            jets=control.second_metric(x,0,b,d,axis)
            geo=control.metric_geometry_from_jets(*jets)
            value=control.by_divergence(x,self.c,jets[0],jets[1],geo['inverse'],geo['Gamma'])
            errors.append(np.max(abs(r*value-expected)))
        self.assertLess(errors[1],errors[0]/3.9,errors)
        self.assertLess(errors[2],errors[1]/3.9,errors)

    def test_known_log_completion_leaves_predicted_nonlog_source(self):
        a,scale=2.3,.005
        p=dict(center=np.zeros(3),liu_metric_linear=a,orbital_momentum_compact=self.c)
        expected=a*a/32*(-3*self.c+21*self.n*(self.n@self.c)[:,None])
        errors=[]
        for r in (1e-3,1e-4,1e-5):
            x=r*self.n; jets=control.leading_metric(x,a)
            geo=control.metric_geometry_from_jets(*jets)
            value=control.by_divergence(x,self.c,jets[0],jets[1],geo['inverse'],geo['Gamma'])
            w=control.puncture_log_jets(x,(p,),log_scale=scale)
            value+=control.longitudinal_from_jets(*jets,w['W0'],w['dW0'],w['ddW0'])['div_L']
            coeff=3*a*a/32
            w1=control.radial_vector_jets(x,self.c,np.full(len(x),coeff*r*np.log(r/scale)),
                np.full(len(x),coeff*(np.log(r/scale)+1)),np.full(len(x),coeff/r))
            value+=control.longitudinal_from_jets(*jets,*w1)['div_L']
            errors.append(np.max(abs(r*value-expected)))
        self.assertLess(errors[1],errors[0]/2,errors)
        self.assertLess(errors[2],errors[1]/4,errors)
        self.assertLess(errors[-1],3e-4,errors)


if __name__=='__main__':
    unittest.main()
