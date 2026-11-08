"""Coordinate/conformal round trips and defining connection, not an evolution."""
import unittest
import numpy as np
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
from hyperboloidal_evolution_export import (conformal_evolution_fields,
                                            physical_horizon_jet, CurvedEvolutionExporter)


class SeedSampler:
    def __init__(self, free): self.free=free
    def conformal(self, points):
        f=self.free.sample(points)
        f.update(phi=f['phi0'],grad_phi=f['dphi0'],Ahat=f['M_up'])
        return f


class EvolutionExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.free=HiSpIDHyperboloidalFreeData()
        cls.sampler=SeedSampler(cls.free)

    def test_curved_round_trip_and_connection(self):
        points=np.array([[.21,.006,.008],[-.23,.02,-.013],[.51,.02,.01]])
        data=self.sampler.conformal(points)
        f=conformal_evolution_fields(data)
        np.testing.assert_allclose(np.linalg.det(f['metric']),1.,atol=7e-16)
        np.testing.assert_allclose(np.einsum('...ij,...ij->...',np.linalg.inv(f['metric']),f['bar_A']),0.,atol=1e-13)
        physical=physical_horizon_jet(data)
        omega=data['omega']
        restored_gamma=f['metric']/(omega**2*f['bar_chi'])[:,None,None]
        restored_K=f['bar_A']/(omega*f['bar_chi'])[:,None,None]+restored_gamma*data['K'][:,None,None]/3
        np.testing.assert_allclose(restored_gamma,physical['gamma'],rtol=1e-14)
        # Abar is the Penrose-conformal covariant tracefree curvature. Its
        # production physical conversion is Abar/(Omega*chi_bar).
        np.testing.assert_allclose(restored_K,physical['K_cov'],rtol=1e-14,atol=1e-12)
        eps=1e-7
        fd=np.zeros_like(f['Lambda'])
        for j in range(3):
            direction=eps*np.eye(3)[j]
            plus=conformal_evolution_fields(self.sampler.conformal(points+direction))
            minus=conformal_evolution_fields(self.sampler.conformal(points-direction))
            fd-=(np.linalg.inv(plus['metric'])[...,j]-np.linalg.inv(minus['metric'])[...,j])/(2*eps)
            dp=physical_horizon_jet(self.sampler.conformal(points+direction))['gamma']
            dm=physical_horizon_jet(self.sampler.conformal(points-direction))['gamma']
            np.testing.assert_allclose((dp-dm)/(2*eps),physical['dgamma'][...,j],rtol=2e-8,atol=2e-7)
        np.testing.assert_allclose(fd,f['Lambda'],rtol=2e-8,atol=2e-8)

    def test_layout_gauge_and_surface(self):
        points=np.array([[.21,.006,.008],[.65,.02,.01],[1.,0,0]])
        exporter=CurvedEvolutionExporter(self.sampler,self.free.reference,gauge='precollapsed-core')
        q=exporter.evolution_fields(points)
        np.testing.assert_array_equal(q[:,25:28],q[:,15:18])
        np.testing.assert_array_equal(q[:,19:22],0)
        np.testing.assert_array_equal(q[:,28:31],0)
        self.assertGreater(np.max(abs(q[0,1:7])),.01)
        self.assertGreater(np.max(abs(q[0,15:18])),.01)
        self.assertEqual(q[-1,0],1.)
        np.testing.assert_array_equal(q[-1,1:18],0.)
        self.assertEqual(q[-1,18],0.)
        np.testing.assert_array_equal(q[-1,22:25],0.)
        native=q.copy();native[:,18]+=.015
        preserved=CurvedEvolutionExporter(self.sampler,self.free.reference).evolution_fields(points,native)
        np.testing.assert_array_equal(preserved[:,18],native[:,18])

    def test_gauge_profile_surface_roundoff_only(self):
        exporter=CurvedEvolutionExporter(self.sampler,self.free.reference,gauge='precollapsed-core')
        point=np.array([[1+5e-15,0.,0.]])
        saved=point.copy()
        q=exporter.evolution_fields(point)
        np.testing.assert_array_equal(point,saved)
        self.assertTrue(np.all(np.isfinite(q)))
        self.assertEqual(q[0,0],1.)
        with self.assertRaisesRegex(ValueError,'outside'):
            exporter.evolution_fields(np.array([[1+3e-14,0.,0.]]))


if __name__=='__main__':unittest.main(verbosity=2)
