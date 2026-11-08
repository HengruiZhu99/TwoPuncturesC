"""Component-specific prolate bases, with no alteration of physical fields."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from hyperboloidal_prolate import ProlatePunctureGrid
from hyperboloidal_binary_core import ComponentwiseProlateGrid
from test_hyperboloidal_axis_cusp import (cartesian_cusp, cusp_coefficients,
                                         midpoint_points, FOCAL_DISTANCE)


def pair(nt=8, ne=10, mmax=2):
    options=dict(b=FOCAL_DISTANCE,transverse_radius=.5,radial_points=nt,
                 polar_points=ne,mmax=mmax,azimuth_points=2*(2*mmax+1)-1,
                 radial_stretch=.2,polar_stretch=2.,focus_order=1)
    scalar=ProlatePunctureGrid(**options)
    vector=ProlatePunctureGrid(**options,constrained_low_modes=True)
    return scalar,vector,ComponentwiseProlateGrid(scalar,vector)


class ComponentwiseCoreTests(unittest.TestCase):
    def setUp(self):
        self.scalar,self.vector,self.grid=pair()
        self.coefficients=1e-4*np.random.default_rng(381).normal(size=self.grid.coefficient_shape+(4,))
        self.points=np.array([[.43,0,0],[-.43,0,0],[0.,0,0],[.22,.03,-.02],[-.15,.04,.03]])

    def test_incompatible_grids_and_state_shapes_rejected(self):
        with self.assertRaises(ValueError):ComponentwiseProlateGrid(self.vector,self.vector)
        with self.assertRaises(ValueError):ComponentwiseProlateGrid(self.scalar,self.scalar)
        _,vector,_=pair(ne=12)
        with self.assertRaises(ValueError):ComponentwiseProlateGrid(self.scalar,vector)
        with self.assertRaises(ValueError):self.grid.field_jets(self.coefficients[...,1:])
        with self.assertRaises(ValueError):self.grid.sample(self.coefficients,self.points,chunk_size=0)
        with self.assertRaises(ValueError):self.grid.plan(self.points).from_partials((np.zeros(1),)*6)
        self.assertEqual(self.grid.constrained_components,(1,2,3))
        self.assertEqual(self.grid.scalar_focus_powers,self.scalar.focus_powers)
        self.assertEqual(self.grid.focus_powers,self.vector.focus_powers)

    def test_component_jets_evaluation_and_cached_plans(self):
        c=self.coefficients;s=self.scalar;v=self.vector;g=self.grid
        original=c.copy()
        expected=(s.field_jets(c[...,:1]),v.field_jets(c[...,1:]))
        actual=g.field_jets(c)
        for key in actual:
            np.testing.assert_array_equal(actual[key],np.concatenate((expected[0][key],expected[1][key]),axis=1))
        np.testing.assert_array_equal(g.evaluate(c),np.concatenate((s.evaluate(c[...,:1]),v.evaluate(c[...,1:])),axis=1))
        expected=(s.sample(c[...,:1],self.points),v.sample(c[...,1:],self.points))
        cache=g.coefficient_partials(c)
        self.assertEqual(len(cache),6)
        self.assertTrue(all(a.shape==c.shape for a in cache))
        plan=g.plan(self.points)
        for actual in (g.sample(c,self.points,chunk_size=2),g.sample(c,self.points,partials=cache),
                       plan.field_jets(c),plan.sample(c,partials=cache),plan.from_partials(cache)):
            for key in actual:
                np.testing.assert_allclose(actual[key],np.concatenate((expected[0][key],expected[1][key]),axis=1),rtol=3e-13,atol=2e-11)
        np.testing.assert_allclose(plan.values(c,partials=cache),plan.field_jets(c)['values'],rtol=3e-13,atol=2e-14)
        np.testing.assert_array_equal(c,original)

    def test_fit_projection_and_outer_rows_use_each_basis(self):
        c=self.coefficients;g=self.grid
        values=g.evaluate(c)
        np.testing.assert_allclose(g.fit_values(values),c,rtol=2e-9,atol=2e-11)
        np.testing.assert_array_equal(g.project(values),self.vector.project(values))
        np.testing.assert_array_equal(g.inverse_project(c),self.vector.inverse_project(c))
        expected=np.concatenate((self.scalar.outer_values(c[...,:1]),self.vector.outer_values(c[...,1:])),axis=1)
        np.testing.assert_array_equal(g.outer_values(c),expected)
        residual=np.arange(g.npoints*4,dtype=float).reshape(-1,4)
        target=np.ones((len(g.outer_xyz),4))*.03
        result=g.replace_outer_rows(residual,c,target).reshape(g.point_shape+(4,))
        np.testing.assert_array_equal(result[:-1],residual.reshape(g.point_shape+(4,))[:-1])
        np.testing.assert_array_equal(result[-1],(expected-target).reshape(len(g.eta),g.nphi,4))
        # A constant scalar makes an accidental vector-basis surface route
        # observable, independently of any random coefficient cancellation.
        constant=np.zeros_like(c);constant[:,:,0,0]=.02
        np.testing.assert_allclose(g.outer_values(constant)[:,0],.02,atol=2e-16)
        self.assertGreater(np.max(abs(self.vector.outer_values(constant)[:,0]-.02)),.01)

    def test_focus_rows_and_preconditioner_are_vector_only(self):
        c=self.coefficients;g=self.grid
        residual=np.random.default_rng(71).normal(size=c.shape)
        out=g.apply_focus_rows(residual,c)
        np.testing.assert_array_equal(out[...,0],residual[...,0])
        np.testing.assert_array_equal(out[...,1:],self.vector.apply_focus_rows(residual[...,1:],c[...,1:]))
        raw=g.focus_constraint_values(c,scaled=False)
        self.assertEqual(raw.shape,(int(np.count_nonzero(g.constraint_row_mask)),3))
        np.testing.assert_array_equal(raw,self.vector.focus_constraint_values(c[...,1:],scaled=False))
        actual=g.laplacian_preconditioner(residual)
        expected=np.concatenate((self.scalar.laplacian_preconditioner(residual[...,:1]),
                                 self.vector.laplacian_preconditioner(residual[...,1:])),axis=-1)
        np.testing.assert_array_equal(actual,expected)

    def test_isotropic_scalar_and_vector_corner_cusp_independent_jets(self):
        scalar,vector,g=pair(nt=40,ne=40,mmax=1)
        vector_coefficients,_,_=cusp_coefficients(vector)
        c=np.zeros(g.coefficient_shape+(4,));c[...,1:]=vector_coefficients
        # u=r_plus+r_minus=2b*xi, an isotropic cusp at each focus. It remains
        # in its original m=0 scalar basis without vector numerator tau.
        xi=(1+g.t)/(1-g.t);c[:,:,0,0]=2*g.b*xi[:,None]
        points=midpoint_points(g)
        jets=g.sample(c,points)
        value=np.zeros(len(points));gradient=np.zeros((len(points),3));hessian=np.zeros((len(points),3,3))
        for side in (-1,1):
            d=points-np.array([side*g.b,0,0]);r=np.linalg.norm(d,axis=1);n=d/r[:,None]
            value+=r;gradient+=n;hessian+=(np.eye(3)-n[:,:,None]*n[:,None,:])/r[:,None,None]
        np.testing.assert_allclose(jets['values'][:,0],value,rtol=0,atol=2e-11)
        np.testing.assert_allclose(jets['gradient'][:,0],gradient,rtol=0,atol=2e-8)
        np.testing.assert_allclose(jets['hessian'][:,0],hessian,rtol=0,atol=1e-5)
        exact=cartesian_cusp(points)
        h=jets['hessian'][:,1:]
        momentum=np.trace(h,axis1=-2,axis2=-1)+np.einsum('njij->ni',h)/3
        np.testing.assert_allclose(momentum,exact['momentum'],rtol=0,atol=1e-6)
        self.assertLess(np.max(abs(g.focus_constraint_values(c,scaled=False))),5e-13)
        # Scalar is deliberately nonzero at the foci. No vector focus
        # functional may remove its PDE rows or alter these coefficients.
        residual=np.ones_like(c)
        np.testing.assert_array_equal(g.apply_focus_rows(residual,c)[...,0],1.)

    def test_actual_archive_sampler_preserves_component_bases(self):
        from hyperboloidal_binary_solver import build_binary_problem
        from hyperboloidal_binary_sampler import BinaryCTTSampler
        config=dict(core=dict(radial_points=8,polar_points=10,mmax=2,focus_order=1,
                              constrained_low_modes=True,low_mode_fields='vector'),
                    shell=dict(radial_points=8,lmax=3),sampling=dict(blend_radii=[.41,.49]))
        p=build_binary_problem(config)
        self.assertIsInstance(p.core,ComponentwiseProlateGrid)
        state=p.initial_guess();c,s=p.unpack(state)
        original=BinaryCTTSampler(p,state,blend_radii=(.41,.49))
        points=np.array([[.43,0,0],[-.43,0,0],[0.,.44,0],[.51,.02,-.01],[.98,0,0],[1.,0,0]])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.npz'
            np.savez_compressed(path,core_coefficients=c,shell_coefficients=s,configuration=json.dumps(config))
            loaded=BinaryCTTSampler.from_archive(path)
            self.assertIsInstance(loaded.core,ComponentwiseProlateGrid)
            for key,value in original.conformal(points).items():
                np.testing.assert_array_equal(loaded.conformal(points)[key],value)
            for patch in ('core','shell'):
                a=original.conformal(points[:3],patch=patch);b=loaded.conformal(points[:3],patch=patch)
                for key in a:np.testing.assert_array_equal(a[key],b[key])


if __name__=='__main__':unittest.main(verbosity=2)
