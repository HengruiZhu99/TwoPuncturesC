"""Native/reference parity at nonspherical, axis, focus, and interface points."""
import os
from unittest.mock import patch
import unittest
import numpy as np

from hyperboloidal_prolate import ProlatePunctureGrid
from hyperboloidal_binary_core import ComponentwiseProlateGrid
from hyperboloidal_curved import MetricGeometry
from hyperboloidal_binary_solver import build_binary_problem
from hyperboloidal_binary_sampler import BinaryCTTSampler


def backend(name):
    return patch.dict(os.environ, HYPERBOLOIDAL_BACKEND=name)


class NativeParityTests(unittest.TestCase):
    def test_focus_bases_and_off_grid_first_jets(self):
        settings=dict(b=.18,radial_points=8,polar_points=10,mmax=3,azimuth_points=11,
                      radial_stretch=.2,polar_stretch=2,focus_order=1)
        grid=ComponentwiseProlateGrid(ProlatePunctureGrid(**settings),
            ProlatePunctureGrid(**settings,constrained_low_modes=True))
        c=np.random.default_rng(42).normal(size=grid.coefficient_shape+(4,))*.0001
        points=np.array([[.18+1e-4,1e-6,-1e-5],[-.18-2e-4,1e-5,1e-6],
                         [.07,0,0],[.31,1e-12,0],[.03,.12,-.08]])
        with backend('numpy'):
            old=grid.field_jets(c); sampled=grid.sample(c,points)
        with backend('cpp'):
            new=grid.field_jets(c); full=grid.sample(c,points)
            first=grid.sample(c,points,derivative_order=1)
        for key in old: np.testing.assert_allclose(new[key],old[key],rtol=3e-12,atol=1e-10)
        for key in sampled: np.testing.assert_allclose(full[key],sampled[key],rtol=3e-12,atol=1e-9)
        self.assertNotIn('hessian',first)
        for key in first: np.testing.assert_allclose(first[key],full[key],rtol=3e-13,atol=1e-10)

    def test_arbitrary_metric_tensors_and_broadcasts(self):
        rng=np.random.default_rng(17);n=1025
        raw=rng.normal(size=(n,3,3))*.03
        h=np.eye(3)+raw+raw.swapaxes(-1,-2)
        dh=rng.normal(size=(n,3,3,3))*.02;dh+=dh.swapaxes(1,2)
        ddh=rng.normal(size=(n,3,3,3,3))*.01;ddh+=ddh.swapaxes(1,2)
        g=MetricGeometry(h,dh,ddh)
        W,first,second=(rng.normal(size=(n,)+(3,)*rank) for rank in (1,2,3))
        A,B=rng.normal(size=(n,3,3)),rng.normal(size=(3,3))
        with backend('numpy'): L,d=g.longitudinal(W,first,second);cross=g.tensor_product(A,B)
        with backend('cpp'): nL,nd=g.longitudinal(W,first,second);ncross=g.tensor_product(A,B)
        for a,b in ((L,nL),(d,nd),(cross,ncross)):
            np.testing.assert_allclose(a,b,rtol=2e-13,atol=2e-13)
        with backend('cpp'):
            with self.assertRaises(ValueError):g.longitudinal(W[:,:2],first,second)

    def test_light_sampler_and_physical_path(self):
        config=dict(core=dict(radial_points=8,polar_points=10,mmax=3,
            focus_order=1,constrained_low_modes=True,low_mode_fields='vector'),
            shell=dict(radial_points=8,lmax=3),sampling=dict(blend_radii=[.41,.49]))
        full=build_binary_problem(config); light=build_binary_problem(config,sampling_only=True)
        self.assertFalse(hasattr(light,'cop'))
        state=full.initial_guess()
        a,b=(BinaryCTTSampler(p,state,blend_radii=(.41,.49)) for p in (full,light))
        rng=np.random.default_rng(7);points=rng.normal(size=(1025,3));points*=.07/np.linalg.norm(points,axis=1)[:,None]
        points+=np.array([.18,0,0])
        fast=b.physical(points); slow=a.physical(points,first_derivatives=False)
        for k in fast:np.testing.assert_allclose(fast[k],slow[k],rtol=2e-12,atol=2e-11)
        mixed=np.array([[.05,.1,.2],[.44,.02,0],[.51,.03,-.01],[.985,0,0]])
        for k,v in a.conformal(mixed).items():np.testing.assert_array_equal(v,b.conformal(mixed)[k])


if __name__=='__main__':unittest.main()
