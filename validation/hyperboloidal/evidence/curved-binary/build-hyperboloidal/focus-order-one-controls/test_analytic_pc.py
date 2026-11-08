import unittest
import numpy as np
from hyperboloidal_prolate import ProlatePunctureGrid
from analytic_pc import product_coefficients,analytic_product_fd_matrix


class AnalyticProductPreconditionerTests(unittest.TestCase):
    def test_known_focus_factor_laplacian_against_cartesian_jets(self):
        for mapping in ({},dict(radial_stretch=.2,polar_stretch=2.)):
            g=ProlatePunctureGrid(.2,.5,20,24,4,focus_order=1,azimuth_points=17,**mapping)
            for m in (0,1,2,3,4):
                k=g.modes.index(m)
                c=np.zeros(g.coefficient_shape);c[:,:,k]=1
                physical=np.trace(g.field_jets(c)['hessian'],axis1=-2,axis2=-1)
                exact=g.project(physical)[:,:,k]
                q=product_coefficients(g,m)
                predicted=q['scale']*q['potential']
                error=np.linalg.norm(exact-predicted)/max(1.,np.linalg.norm(exact))
                self.assertLess(error,2e-10)

    def test_product_rule_fd_on_quadratic_coefficient(self):
        g=ProlatePunctureGrid(.2,.5,18,20,4,focus_order=1,azimuth_points=17)
        t,e=np.meshgrid(g.t,g.eta,indexing='ij')
        P=1+.2*t+.3*e+.4*t*e+.15*e*e
        for m in (0,1,2,3,4):
            k=g.modes.index(m);c=np.zeros(g.coefficient_shape);c[:,:,k]=P
            physical=np.trace(g.field_jets(c)['hessian'],axis1=-2,axis2=-1)
            exact=g.project(physical)[:,:,k]
            exact[-1]=g.project(g.replace_outer_rows(np.zeros(g.npoints),c,np.zeros(len(g.outer_xyz))))[-1,:,k]
            actual=(analytic_product_fd_matrix(g,m)@P.reshape(-1)).reshape(P.shape)
            self.assertLess(np.linalg.norm(actual-exact)/max(1.,np.linalg.norm(exact)),2e-9)

    def test_legacy_and_focus_boundary_rows_are_exact(self):
        for focus in (None,1):
            g=ProlatePunctureGrid(.2,.5,12,14,4,focus_order=focus,radial_stretch=.2,polar_stretch=2.)
            rng=np.random.default_rng(52)
            for m in (0,2,4):
                k=g.modes.index(m);c=np.zeros(g.coefficient_shape);c[:,:,k]=rng.normal(size=c.shape[:2])
                physical=g.replace_outer_rows(np.zeros(g.npoints),c,np.zeros(len(g.outer_xyz)))
                exact=g.project(physical)[-1,:,k]
                matrix=analytic_product_fd_matrix(g,m)
                predicted=(matrix@c[:,:,k].reshape(-1)).reshape(c.shape[:2])[-1]
                np.testing.assert_allclose(predicted,exact,atol=3e-15,rtol=3e-14)


if __name__=='__main__':unittest.main()
