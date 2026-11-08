"""Constrained rational low-mode controls; no binary qualification claim."""
import unittest
import numpy as np

from hyperboloidal_prolate import ProlatePunctureGrid


def grid(**kwargs):
    options=dict(b=.2,transverse_radius=.5,radial_points=20,polar_points=24,
                 mmax=3,focus_order=1,constrained_low_modes=True)
    options.update(kwargs)
    return ProlatePunctureGrid(**options)


def constrained_lift(g,c):
    """Test-only low-degree lift, never a production unknown projection."""
    c=c.copy();s,z=np.meshgrid(g.radial_coordinate,g.polar_coordinate,indexing='ij')
    for k,m in enumerate(g.modes):
        if abs(m)>1:continue
        basis=[(1-s)*(1-z)/2,(1-s)*(1+z)/2]
        if m==0:basis += [s*(1-s)*(1-z)/2,s*(1-s)*(1+z)/2]
        basis=np.asarray(basis)
        rows=g._focus_functionals[abs(m)]*g._focus_scales[abs(m)][:,None,None]
        matrix=np.einsum('qij,pij->qp',rows,basis)
        defect=np.einsum('qij,ij->q',rows,c[:,:,k])
        c[:,:,k]-=np.einsum('p,pij->ij',np.linalg.solve(matrix,defect),basis)
    return c


def quadrupole(points,b=.2):
    x=points-np.array([b,0.,0.]);r=np.linalg.norm(x,axis=1);n=x/r[:,None]
    numerator=x[:,0]**2-x[:,1]**2
    dn=np.column_stack((2*x[:,0],-2*x[:,1],np.zeros(len(x))))
    value=numerator/r
    grad=dn/r[:,None]-(numerator/r**2)[:,None]*n
    hess=np.broadcast_to(np.diag([2.,-2.,0.]),(len(x),3,3))/r[:,None,None]
    hess-=(dn[:,:,None]*n[:,None,:]+n[:,:,None]*dn[:,None,:])/r[:,None,None]**2
    hess+=(numerator/r**3)[:,None,None]*(3*n[:,:,None]*n[:,None,:]-np.eye(3))
    return dict(values=value,gradient=grad,hessian=hess)


class ConstrainedFocusTests(unittest.TestCase):
    def test_default_path_identical_and_option_validation(self):
        kwargs=dict(b=.2,radial_points=8,polar_points=10,mmax=2,focus_order=1)
        a=ProlatePunctureGrid(**kwargs);b=ProlatePunctureGrid(**kwargs,constrained_low_modes=False)
        c=np.random.default_rng(130).normal(size=a.coefficient_shape)
        for key,value in a.field_jets(c).items():np.testing.assert_array_equal(value,b.field_jets(c)[key])
        np.testing.assert_array_equal(a.apply_focus_rows(c,c),c)
        self.assertEqual(a.focus_constraint_values(c).shape,(0,))
        with self.assertRaises(ValueError):grid(focus_order=None)
        with self.assertRaises(ValueError):grid(constrained_low_modes=1)

    def test_tau_functionals_linearity_and_raw_normalization(self):
        g=grid(radial_stretch=.2,polar_stretch=2.)
        self.assertEqual(g.focus_powers,(1,1,1,1,1,2,2))
        self.assertEqual(int(g.constraint_row_mask.sum()),8)
        self.assertFalse(np.any(g.constraint_row_mask[-1]))
        rng=np.random.default_rng(319);c=rng.normal(size=g.coefficient_shape+(2,))
        r=np.full_like(c,17.);changed=g.apply_focus_rows(r,c)
        np.testing.assert_array_equal(changed[~g.constraint_row_mask],17.)
        np.testing.assert_array_equal(r,17.)
        raw=g.focus_constraint_values(c,scaled=False)
        scales=np.array([v['scale'] for v in g.focus_constraint_metadata])
        np.testing.assert_allclose(changed[g.constraint_row_mask],raw*scales[:,None],atol=1e-14,rtol=2e-15)
        np.testing.assert_allclose(g.focus_constraint_values(3*c),3*g.focus_constraint_values(c),atol=1e-13,rtol=2e-15)
        for mode in (0,1,-1):
            k=g.modes.index(mode);single=np.zeros(g.coefficient_shape);single[:,:,k]=1
            values=g.focus_constraint_values(single,scaled=False)
            for meta,value in zip(g.focus_constraint_metadata,values):
                expected=1. if meta['mode']==mode and meta['kind']=='value' else 0.
                self.assertLess(abs(value-expected),2e-9)

    def test_mzero_factor_and_all_mode_cartesian_jets(self):
        g=grid(radial_points=12,polar_points=14)
        rng=np.random.default_rng(23);c=rng.normal(size=g.coefficient_shape)
        # A low polynomial avoids attributing off-grid differences to unresolved
        # interpolation while testing every cosine and sine factor.
        s,z=np.meshgrid(g.radial_coordinate,g.polar_coordinate,indexing='ij')
        for k in range(g.nm):c[:,:,k]=rng.normal()+s*rng.normal()+z*rng.normal()
        points=np.array([[.13,.08,-.07],[-.28,-.04,.11],[.205,.004,-.003]])
        jets=g.sample(c,points)
        for axis in range(3):
            h=2e-7;step=np.eye(3)[axis]*h
            plus=g.sample(c,points+step);minus=g.sample(c,points-step)
            np.testing.assert_allclose((plus['values']-minus['values'])/(2*h),jets['gradient'][:,axis],rtol=2e-8,atol=2e-6)
            np.testing.assert_allclose((plus['gradient']-minus['gradient'])/(2*h),jets['hessian'][:,:,axis],rtol=2e-7,atol=2e-4)
        only=np.zeros(g.coefficient_shape);only[:,:,0]=1
        expected=1/g._focus_product_jets(points)[0]
        np.testing.assert_allclose(g.sample(only,points)['values'],expected,atol=3e-14,rtol=2e-15)
        np.testing.assert_allclose(g.outer_values(c),g.sample(c,g.outer_xyz)['values'],atol=1e-12,rtol=1e-12)

    def test_ordinary_axis_jets_remain_regular(self):
        g=grid(radial_points=12,polar_points=14)
        c=np.ones(g.coefficient_shape);points=np.array([[0.,0.,0.],[.1,0.,0.],[.3,0.,0.],[-.4,0.,0.]])
        jets=g.sample(c,points)
        for value in jets.values():self.assertTrue(np.all(np.isfinite(value)))
        for axis in (1,2):
            h=2e-6;step=np.eye(3)[axis]*h
            plus=g.sample(c,points+step);minus=g.sample(c,points-step)
            np.testing.assert_allclose((plus['gradient']-minus['gradient'])/(2*h),jets['hessian'][:,:,axis],atol=2e-5,rtol=2e-8)

    def test_preconditioner_uses_identical_inhomogeneous_tau_rows(self):
        for mapping in ({},dict(radial_stretch=.2,polar_stretch=2.)):
            g=grid(radial_points=12,polar_points=14,mmax=2,**mapping)
            c=np.ones(g.coefficient_shape+(2,));c[...,1]*=-.7
            jets=g.field_jets(c);rhs=np.trace(jets['hessian'],axis1=-2,axis2=-1)
            rhs=g.replace_outer_rows(rhs,np.zeros_like(c),-g.outer_values(c))
            coefficients=g.apply_focus_rows(g.project(rhs),c)
            recovered=g.laplacian_preconditioner(coefficients)
            np.testing.assert_allclose(recovered,c,atol=5e-7,rtol=0)
            np.testing.assert_allclose(g.focus_constraint_values(recovered),g.focus_constraint_values(c),atol=3e-11,rtol=0)

    def test_manufactured_rho_quadrupole_without_cutoff(self):
        directions=np.array([[.2,.7,.68],[-.3,.6,.74],[.5,-.5,.707]])
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        points=np.array([.2,0.,0.])+np.array([.003,.01,.03])[:,None]*directions
        errors=[]
        for n,ne in ((32,40),(40,52)):
            current=[]
            for constrained in (False,True):
                g=grid(radial_points=n,polar_points=ne,mmax=2,
                       radial_stretch=.2,polar_stretch=2.,constrained_low_modes=constrained)
                t,e=np.meshgrid(g.t,g.eta,indexing='ij');xi=(1+t)/(1-t);D=xi*xi-e*e
                c=np.zeros(g.coefficient_shape)
                c[:,:,0]=g.b*((xi*e-1)**2-(xi*xi-1)*(1-e*e)/2)/(xi-e)
                if constrained:c[:,:,0]*=D
                c[:,:,g.modes.index(2)]=-np.sqrt(2)*g.b*(xi+e)/(1-t)**2
                if constrained:c=constrained_lift(g,c)
                actual=g.sample(c,points);expected=quadrupole(points)
                current.append([float(np.max(abs(actual[k]-expected[k]))) for k in ('values','gradient','hessian')])
                if constrained:self.assertLess(np.max(abs(g.focus_constraint_values(c))),3e-13)
            errors.append(current)
        errors=np.array(errors)
        # The mapped analytic numerator has a finite-resolution floor: value
        # interpolation was already accurate in the old basis. The relevant
        # improvement is the second derivative of this non-C1 physical field.
        self.assertLess(errors[-1,1,2],.1*errors[-1,0,2],errors)
        self.assertTrue(np.all(errors[-1,1]<[3e-7,6e-5,.02]),errors)
        self.assertTrue(np.all(errors[-1,1]<.03*errors[0,1]),errors)


if __name__=='__main__':unittest.main()
