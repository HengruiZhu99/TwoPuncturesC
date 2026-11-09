"""Bounded current FastFlow callback tests with exact native rotating geometry."""
from pathlib import Path
import tempfile
import unittest
import json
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
                ntheta=12,lmax=8,iterations=250,seconds=30,flow='standard',flow_alpha=.02)
            self.assertTrue(result['found'],result)
            self.assertTrue(result['complete_surface'])
            self.assertLess(result['expansion_rms'],1e-8)
            self.assertAlmostEqual(result['mass'],self.hole.mass,delta=1e-9)
            np.testing.assert_allclose(result['spin'],self.hole.spin,rtol=2e-8,atol=1e-11)
            self.assertGreater(result['last_max_radius']-result['min_radius'],.0004)
            self.assertTrue((Path(directory)/'rotated.horizon_shape_0.txt').exists())

    def test_default_nflow_rotated_displaced_horizon(self):
        """Literature N weighting converges without a symmetry-aligned center."""
        center=self.free.punctures[0]['center']+np.array([.0001,-.00015,.0002])
        radius=self.hole.liu_coefficient*self.free.k
        with tempfile.TemporaryDirectory(prefix='native-nflow-test-') as directory:
            result=self.finder.find(center,1.1*radius,Path(directory)/'rotated',
                ntheta=12,lmax=8,iterations=120,seconds=30,batch=True)
            self.assertTrue(result['found'],result)
            self.assertLess(result['expansion_rms'],1e-8)
            self.assertAlmostEqual(result['mass'],self.hole.mass,delta=1e-9)
            np.testing.assert_allclose(result['spin'],self.hole.spin,rtol=2e-8,atol=1e-11)
            self.assertEqual(result['flow'],'shear')
            self.assertEqual(result['flow_alpha'],1.)
            self.assertEqual(result['flow_beta'],.5)

    def test_invalid_flow_rejected_before_native_call(self):
        with tempfile.TemporaryDirectory(prefix='native-flow-invalid-') as directory:
            for alpha in (0.,-1.,float('nan'),float('inf')):
                with self.assertRaises(ValueError):
                    self.finder.find([0,0,0],1,Path(directory)/'invalid',flow_alpha=alpha)
            with self.assertRaises(ValueError):
                self.finder.find([0,0,0],1,Path(directory)/'invalid',flow='unknown')

    def test_sample_budget_preserves_failed_receipt(self):
        center=self.free.punctures[0]['center']
        radius=self.hole.liu_coefficient*self.free.k
        with tempfile.TemporaryDirectory(prefix='native-fastflow-budget-') as directory:
            result=self.finder.find(center,radius,Path(directory)/'budget',maximum_samples=1)
            self.assertEqual(result['status'],'failed')
            self.assertIn('budget',result['error'])
            self.assertEqual(result['geometry_samples'],1)
            self.assertFalse(result['found'])
            self.assertFalse(result['complete_surface'])
            self.assertEqual(result['iterations'],1)
            for key in ('last_expansion_rms','last_mean_radius','last_max_radius','mass'):
                self.assertIsNone(result[key],key)
            self.assertTrue((Path(directory)/'budget.result.json').exists())

    def test_sample_budget_retains_last_completed_trial(self):
        """Interrupt iteration2 and compare diagnostics with a complete iteration1."""
        center=self.free.punctures[0]['center']+np.array([.0001,-.00015,.0002])
        radius=1.02*self.hole.liu_coefficient*self.free.k
        # Production GaussLegendreGrid has 2*ntheta**2 angular samples.
        ntheta=8
        one_surface=2*ntheta**2
        with tempfile.TemporaryDirectory(prefix='native-fastflow-progress-') as directory:
            prefix=Path(directory)
            first=self.finder.find(center,radius,prefix/'one-iteration',
                ntheta=ntheta,lmax=4,iterations=1,seconds=30)
            interrupted=self.finder.find(center,radius,prefix/'interrupted',
                ntheta=ntheta,lmax=4,iterations=10,seconds=30,
                maximum_samples=one_surface+7)
            self.assertEqual(first['status'],'not_found')
            self.assertEqual(first['iterations'],1)
            self.assertEqual(first['geometry_samples'],one_surface)
            self.assertEqual(interrupted['status'],'failed')
            self.assertIn('budget',interrupted['error'])
            # Native iterations includes the interrupted current attempt;
            # last_* must still describe the fully integrated first trial.
            self.assertEqual(interrupted['iterations'],2)
            self.assertEqual(interrupted['geometry_samples'],one_surface+7)
            self.assertGreater(interrupted['seconds'],0)
            self.assertEqual(interrupted['callback_errors'],[])
            for key in ('last_expansion_rms','last_mean_radius','last_max_radius'):
                self.assertIsNotNone(interrupted[key],key)
                self.assertGreater(interrupted[key],0,key)
                self.assertAlmostEqual(interrupted[key],first[key],delta=1e-13)
            self.assertFalse(interrupted['found'])
            self.assertFalse(interrupted['complete_surface'])
            for key in ('area','areal_radius','irreducible_mass','mass','mean_radius',
                        'min_radius','expansion_rms','expansion_mean'):
                self.assertIsNone(interrupted[key],key)
            self.assertNotIn('spin',interrupted)
            self.assertFalse((prefix/'interrupted.horizon_shape_0.txt').exists())
            self.assertTrue((prefix/'interrupted.result.json').exists())

    def test_batch_dispatch_preserves_native_flow_and_trial(self):
        center=self.free.punctures[0]['center']+np.array([.0001,-.00015,.0002])
        radius=1.02*self.hole.liu_coefficient*self.free.k
        with tempfile.TemporaryDirectory(prefix='native-fastflow-parity-') as directory:
            prefix=Path(directory);results=[];histories=[]
            for batch in (False,True):
                name=prefix/str(batch)
                results.append(self.finder.find(center,radius,name,ntheta=8,lmax=4,
                    iterations=8,seconds=30,batch=batch))
                histories.append([json.loads(line) for line in
                    Path(str(name)+'.iterations.jsonl').read_text().splitlines()])
            self.assertEqual(results[0]['geometry_samples'],results[1]['geometry_samples'])
            self.assertEqual(results[1]['geometry_callback_calls'],8)
            self.assertEqual(len(histories[0]),8)
            for point,batch in zip(*histories):
                for key in ('area','expansion_rms','expansion_mean','spin','a0','ac','as'):
                    np.testing.assert_allclose(point[key],batch[key],rtol=2e-11,atol=2e-12)
            trial=json.loads((prefix/'True.last_trial.json').read_text())
            self.assertEqual(len(trial['flow_source']),128)
            self.assertAlmostEqual(sum(trial['weights']),4*np.pi,delta=2e-13)
            self.assertEqual(trial['iteration'],8)
            self.assertIsNone(results[1]['mass'])

    def test_batch_rotated_displaced_horizon_and_partial_budget(self):
        center=self.free.punctures[0]['center']+np.array([.0001,-.00015,.0002])
        radius=1.02*self.hole.liu_coefficient*self.free.k
        with tempfile.TemporaryDirectory(prefix='native-fastflow-batch-') as directory:
            prefix=Path(directory)
            result=self.finder.find(center,radius,prefix/'found',ntheta=12,lmax=8,
                iterations=250,seconds=30,batch=True)
            self.assertTrue(result['found'],result)
            self.assertLess(result['expansion_rms'],1e-8)
            self.assertAlmostEqual(result['mass'],self.hole.mass,delta=1e-9)
            np.testing.assert_allclose(result['spin'],self.hole.spin,rtol=2e-8,atol=1e-11)
            interrupted=self.finder.find(center,radius,prefix/'interrupted',ntheta=8,lmax=4,
                iterations=10,seconds=30,batch=True,maximum_samples=128+7)
            self.assertEqual(interrupted['geometry_samples'],135)
            self.assertEqual(interrupted['geometry_callback_calls'],2)
            self.assertEqual(interrupted['iterations'],2)
            self.assertFalse(interrupted['found'])
            self.assertIsNone(interrupted['mass'])
            history=(prefix/'interrupted.iterations.jsonl').read_text().splitlines()
            self.assertEqual(len(history),1)
            self.assertAlmostEqual(json.loads(history[0])['expansion_rms'],
                                   interrupted['last_expansion_rms'],delta=1e-13)


if __name__=='__main__':unittest.main(verbosity=2)
