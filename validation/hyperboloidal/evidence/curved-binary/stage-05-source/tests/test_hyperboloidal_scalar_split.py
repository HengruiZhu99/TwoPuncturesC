"""An optional scalar representation changes neither free geometry nor PDEs."""
import unittest
import numpy as np

from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_evolution_export import conformal_evolution_fields,physical_horizon_jet


def operator_data(f):
    return dict(h=f['h'],dh=f['dh'],ddh=f['ddh'],R=f['R'],omega=f['omega'],
                grad_omega=f['domega'],hess_omega=f['ddomega'],K=f['K'],grad_K=f['dK'],
                M_cov=f['M_cov'],dM_cov=f['dM_cov'],div_M=f['divM'])


class ScalarSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=HiSpIDHyperboloidalFreeData(background_vector='core-zero')
        cls.new=HiSpIDHyperboloidalFreeData(reference=cls.old.reference,
            library=cls.old.library_path,background_vector='core-zero',scalar_seed='sum')
        center=cls.old.punctures[0]['center']
        cls.points=np.array([center+[.006,.002,.001],center+[.025,.01,.003],
                             center+[.035,.002,-.001],[.12,.15,.08],[.51,.02,.01],
                             [.85,.02,.01],[.98,0.,0.]])

    def test_native_inner_sum_and_unchanged_free_geometry(self):
        points=self.points
        a,b=self.old.sample(points),self.new.sample(points)
        for key in ('h','dh','ddh','hinv','Gamma','dGamma','Ricci','R','K','dK',
                    'M_cov','dM_cov','M_up','dM_up','divM','omega','domega','ddomega',
                    'W0','dW0','ddW0'):
            np.testing.assert_array_equal(a[key],b[key],err_msg=key)
        # The native scalar sum is independent of companion f_a. Each isolated
        # call already includes the compact constant conformal rescaling.
        inner=points[:4]
        s0,s1=self.new.isolated(inner,0),self.new.isolated(inner,1)
        expected=s0['psi_seed']+s1['psi_seed']-1/np.sqrt(self.new.k)
        np.testing.assert_allclose(b['psi_seed'][:4],expected,rtol=3e-16)
        np.testing.assert_allclose(b['dpsi_seed'][:4],s0['dpsi_seed']+s1['dpsi_seed'],rtol=4e-15,atol=1e-12)
        np.testing.assert_allclose(b['ddpsi_seed'][:4],s0['ddpsi_seed']+s1['ddpsi_seed'],rtol=4e-15,atol=1e-10)
        self.assertGreater(abs(a['phi0'][0]-b['phi0'][0]),.01)
        self.assertEqual(self.old.scalar_seed,'attenuated')
        self.assertEqual(self.new.scalar_seed_metadata['mode'],'sum')

    def test_sum_scalar_cartesian_jets(self):
        points=self.points[:5]
        fields=self.new.sample(points);step=2e-7
        for axis in range(3):
            d=step*np.eye(3)[axis]
            samples=[self.new.sample(points+j*d) for j in (-2,-1,1,2)]
            for field,derivative in [('psi_seed','dpsi_seed'),('dpsi_seed','ddpsi_seed'),
                                     ('phi0','dphi0'),('dphi0','ddphi0')]:
                fd=sum(w*s[field] for w,s in zip((1,-8,8,-1),samples))/(12*step)
                exact=fields[derivative][...,axis]
                self.assertLess(np.max(abs(fd-exact)/(1+abs(exact))),2e-6,(field,axis))

    def test_exact_correction_shift_preserves_equations_and_export(self):
        points=self.points
        old,new=self.old.sample(points),self.new.sample(points)
        u=.02+.01*points[:,0]**2-.005*points[:,1]
        du=np.zeros_like(points);du[:,0]=.02*points[:,0];du[:,1]=-.005
        ddu=np.zeros(points.shape+(3,));ddu[:,0,0]=.02
        shifted=u+old['phi0']-new['phi0']
        dshifted=du+old['dphi0']-new['dphi0']
        ddshifted=ddu+old['ddphi0']-new['ddphi0']
        results=[]
        for f,c,dc,ddc in ((old,u,du,ddu),(new,shifted,dshifted,ddshifted)):
            value=np.column_stack((f['phi0']+c,f['W0']+.002*points))
            grad=np.concatenate(((f['dphi0']+dc)[:,None,:],f['dW0']+.002*np.eye(3)),axis=1)
            hess=np.concatenate(((f['ddphi0']+ddc)[:,None,:,:],f['ddW0']),axis=1)
            op=CurvedCTTOperator(operator_data(f))
            residual,fields=op.residual(value,grad,hess,return_fields=True)
            H,M=op.physical_constraints(residual,value[:,0])
            data=dict(h=f['h'],dh=f['dh'],phi=value[:,0],grad_phi=grad[:,0],
                      Ahat=fields['A'],K=f['K'],omega=f['omega'],domega=f['domega'])
            results.append((H,M,conformal_evolution_fields(data),physical_horizon_jet(data)))
        a,b=results
        np.testing.assert_allclose(a[0],b[0],rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(a[1],b[1],rtol=2e-12,atol=2e-12)
        for category in (2,3):
            for key in a[category]:
                np.testing.assert_allclose(a[category][key],b[category][key],rtol=2e-13,atol=2e-12,err_msg=key)


if __name__=='__main__':unittest.main(verbosity=2)
