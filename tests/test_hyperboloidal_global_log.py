"""Global-only logarithmic split; the native free geometry is unchanged."""
import unittest
import numpy as np

from hyperboloidal_binary_solver import add_fixed_fields, operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_curved_verify import longitudinal_from_jets
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
from hyperboloidal_puncture_log import puncture_log_jets


class GlobalLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=HiSpIDHyperboloidalFreeData(scalar_seed='sum',background_vector='core-zero')
        cls.window=(.6,cls.old.reference.r0)
        common=dict(reference=cls.old.reference,library=cls.old.library_path,scalar_seed='sum',
                    background_vector='core-zero',scalar_outer_window=cls.window)
        cls.old=HiSpIDHyperboloidalFreeData(**common)
        cls.new=HiSpIDHyperboloidalFreeData(**common,log_profile='global')
        n=np.array([.3,.4,.5]);n/=np.linalg.norm(n)
        cls.points=np.concatenate([p['center']+np.array([.003,.009,.025,.08])[:,None]*n
            for p in cls.old.punctures]+[np.array([[0.,0,0],[.51,.03,.01], [.617,0,0], [.635,0,0], [.8,0,0], [0.,0,1.]])])

    def test_default_and_geometry_identity_global_support_and_metadata(self):
        old,new=self.old.sample(self.points),self.new.sample(self.points)
        changed={'W0','dW0','ddW0','Wlog','dWlog','ddWlog'}
        for key in old.keys()-changed:
            np.testing.assert_array_equal(old[key],new[key],err_msg=key)
        for name in ('Wlog','dWlog','ddWlog'):
            np.testing.assert_array_equal(new[name][-2:],0.)
        for a,b,c in (('W0','Wlog','Wbg'),('dW0','dWlog','dWbg'),('ddW0','ddWlog','ddWbg')):
            np.testing.assert_array_equal(new[a],new[b]+new[c])
        self.assertEqual(self.old.log_profile,'compact')
        self.assertEqual(self.new.vector_log_metadata['profile'],'global')
        self.assertEqual(self.new.vector_log_metadata['global_window'],list(self.window))
        self.assertGreater(np.max(abs(new['Wlog'][8:10])),.1)
        self.assertTrue(all(np.all(np.isfinite(v))for v in new.values()))
        single=self.new.sample(self.points[8])
        for key in single:np.testing.assert_array_equal(single[key],new[key][8],err_msg=key)

    def test_raw_sum_times_one_global_scalar_window(self):
        f=self.new.sample(self.points)
        raw=puncture_log_jets(self.points,self.new.punctures,window=(1.5,2.),log_scale=self.new.log_scale)
        v,g,h=raw['W0'],raw['dW0'],raw['ddW0']
        F,dF,ddF=f['scalar_weight'],f['dscalar_weight'],f['ddscalar_weight']
        np.testing.assert_allclose(f['Wlog'],F[:,None]*v,rtol=2e-15,atol=1e-15)
        np.testing.assert_allclose(f['dWlog'],F[:,None,None]*g+v[:,:,None]*dF[:,None,:],rtol=2e-15,atol=1e-13)
        expected=F[:,None,None,None]*h+v[:,:,None,None]*ddF[:,None,:,:]
        expected+=g[:,:,:,None]*dF[:,None,None,:]+g[:,:,None,:]*dF[:,None,:,None]
        np.testing.assert_allclose(f['ddWlog'],expected,rtol=2e-15,atol=2e-12)

    def test_same_local_singular_jets_and_coupled_leading_cancellation(self):
        n=np.array([[.3,.4,.5],[-.2,.7,.4]]);n/=np.linalg.norm(n,axis=-1)[:,None]
        p=self.new.punctures[0]
        x=p['center']+1e-4*n
        local=puncture_log_jets(x,(p,),log_scale=self.new.log_scale)
        glob=puncture_log_jets(x,(p,),log_scale=self.new.log_scale,global_window=self.window)
        for key in local:np.testing.assert_array_equal(local[key],glob[key])
        # The other hole's added raw log is smooth here. Curved L of its
        # bounded value can be 1/r, but cannot alter the leading 1/r^2 source.
        scaled=[]
        for radius in (1e-4,5e-5,2.5e-5):
            x=p['center']+radius*n
            old,new=self.old.sample(x),self.new.sample(x)
            delta=[new[k]-old[k]for k in ('Wlog','dWlog','ddWlog')]
            div=longitudinal_from_jets(old['h'],old['dh'],old['ddh'],*delta)['div_L']
            scaled.append(radius**2*np.max(abs(div)))
        self.assertLess(scaled[1],.6*scaled[0],scaled)
        self.assertLess(scaled[2],.6*scaled[1],scaled)

    def test_cartesian_derivatives_include_global_taper(self):
        x=self.points[[1,8,9,10,11]]
        f=self.new.sample(x)
        for axis in range(3):
            dx=2e-6*np.eye(3)[axis]
            s=[self.new.sample(x+j*dx)for j in (-2,-1,1,2)]
            for value,derivative in (('Wlog','dWlog'),('dWlog','ddWlog')):
                fd=(s[0][value]-8*s[1][value]+8*s[2][value]-s[3][value])/(12*2e-6)
                np.testing.assert_allclose(fd,f[derivative][...,axis],rtol=3e-8,atol=5e-7)

    def test_exact_correction_shift_keeps_complete_constraints(self):
        x=self.points[:-1];old,new=self.old.sample(x),self.new.sample(x)
        raw=dict(values=np.zeros((len(x),4)),gradient=np.zeros((len(x),4,3)),hessian=np.zeros((len(x),4,3,3)))
        raw['values'][:,0]=.03;raw['values'][:,1:]=.02*x;raw['gradient'][:,1:]=.02*np.eye(3)
        shifted={k:v.copy()for k,v in raw.items()}
        for key,name in (('values','W0'),('gradient','dW0'),('hessian','ddW0')):
            shifted[key][:,1:]+=old[name]-new[name]
        before,after=add_fixed_fields(raw,old),add_fixed_fields(shifted,new)
        op=CurvedCTTOperator(operator_data(old))
        ro,rn=op.residual(*before),op.residual(*after)
        np.testing.assert_allclose(rn,ro,rtol=3e-12,atol=3e-8)
        for a,b in zip(op.physical_constraints(ro,before[0][:,0]),op.physical_constraints(rn,after[0][:,0])):
            np.testing.assert_allclose(a,b,rtol=3e-12,atol=3e-12)

    def test_invalid_profile_or_support_rejected(self):
        for kwargs in (dict(log_profile='bad'),dict(log_profile='global',scalar_outer_window=(.2,.6)),
                       dict(log_profile='global',scalar_outer_window=(.6,.7))):
            with self.assertRaises(ValueError):
                HiSpIDHyperboloidalFreeData(reference=self.old.reference,library=self.old.library_path,**kwargs)
        with self.assertRaises(ValueError):
            puncture_log_jets(self.points,self.old.punctures,global_window=(.2,.6))


if __name__=='__main__':unittest.main()
