"""Bounded current FastFlow callback tests with exact native rotating geometry."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from hyperboloidal_fastflow import BuiltinFastFlow,KOKKOS_BUILD
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData,KerrHole
from hyperboloidal_reference import NATIVE_ROOT


class FastFlowBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (NATIVE_ROOT/'src/z4c/fastflow.cpp').exists() or not (KOKKOS_BUILD/'config.hpp').exists():
            raise unittest.SkipTest('current production FastFlow checkout/build unavailable')
        mass=1/6
        axis=np.array([.2,-.3,.6]);axis/=np.linalg.norm(axis)
        cls.hole=KerrHole(mass,(2.,0.,0.),tuple(.7*mass**2*axis))
        cls.free=HiSpIDHyperboloidalFreeData((cls.hole,))
        def geometry(points):
            f=cls.free.isolated(points);p=f['psi_seed']
            gamma=p[:,None,None]**4*f['h']
            K=f['M_cov']/p[:,None,None]**2+gamma*f['K_seed'][:,None,None]/3
            dg=p[:,None,None,None]**4*f['dh']
            dg+=4*p[:,None,None,None]**3*f['dpsi_seed'][:,None,None,:]*f['h'][:,:,:,None]
            return dict(gamma=gamma,K_cov=K,dgamma=dg)
        cls.finder=BuiltinFastFlow(geometry)

    def test_rotated_displaced_horizon(self):
        center=self.free.punctures[0]['center']+np.array([.0001,-.00015,.0002])
        radius=self.hole.liu_coefficient*self.free.k
        with tempfile.TemporaryDirectory(prefix='native-fastflow-test-') as directory:
            result=self.finder.find(center,1.02*radius,Path(directory)/'rotated',
                ntheta=12,lmax=8,iterations=250,seconds=30)
            self.assertTrue(result['found'],result)
            self.assertTrue(result['complete_surface'])
            self.assertLess(result['expansion_rms'],1e-8)
            self.assertAlmostEqual(result['mass'],self.hole.mass,delta=1e-9)
            np.testing.assert_allclose(result['spin'],self.hole.spin,rtol=2e-8,atol=1e-11)
            self.assertGreater(result['last_max_radius']-result['min_radius'],.0004)
            self.assertTrue((Path(directory)/'rotated.horizon_shape_0.txt').exists())

    def test_sample_budget_preserves_failed_receipt(self):
        center=self.free.punctures[0]['center']
        radius=self.hole.liu_coefficient*self.free.k
        with tempfile.TemporaryDirectory(prefix='native-fastflow-budget-') as directory:
            result=self.finder.find(center,radius,Path(directory)/'budget',maximum_samples=1)
            self.assertEqual(result['status'],'failed')
            self.assertIn('budget',result['error'])
            self.assertEqual(result['geometry_samples'],1)
            self.assertTrue((Path(directory)/'budget.result.json').exists())


if __name__=='__main__':unittest.main(verbosity=2)
