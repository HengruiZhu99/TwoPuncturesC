"""Finite-prolate grid controls; these are not binary-constraint qualification."""
import unittest
import numpy as np

from hyperboloidal_prolate import ProlatePunctureGrid


class ProlateGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = ProlatePunctureGrid(.20233727083953934, .5, 28, 20, 4)

    def polynomial_coefficients(self):
        g = self.g
        t, e = np.meshgrid(g.t, g.eta, indexing="ij")
        xi, b = (1+t)/(1-t), g.b
        c = np.zeros(g.coefficient_shape+(8,))
        m = {mode: k for k, mode in enumerate(g.modes)}
        c[:, :, m[0], 0] = 1
        c[:, :, m[0], 1] = b*xi*e
        c[:, :, m[1], 2] = np.sqrt(2)*b/(1-t)
        c[:, :, m[-1], 3] = np.sqrt(2)*b/(1-t)
        c[:, :, m[1], 4] = np.sqrt(2)*b*b*xi*e/(1-t)
        c[:, :, m[2], 5] = 2*np.sqrt(2)*b*b/(1-t)**2
        c[:, :, m[-2], 6] = np.sqrt(2)*b*b/(1-t)**2
        c[:, :, m[0], 7] = b*b*(xi*xi+e*e-1)
        return c

    @staticmethod
    def exact_polynomials(xyz):
        x, y, z = xyz.T
        v = np.stack((np.ones_like(x), x, y, z, x*y, y*y-z*z, y*z, x*x+y*y+z*z), axis=-1)
        d = np.zeros((len(x), 8, 3))
        d[:, 1:4] = np.eye(3)
        d[:, 4, 0], d[:, 4, 1] = y, x
        d[:, 5, 1], d[:, 5, 2] = 2*y, -2*z
        d[:, 6, 1], d[:, 6, 2] = z, y
        d[:, 7] = 2*xyz
        h = np.zeros((len(x), 8, 3, 3))
        h[:, 4, 0, 1] = h[:, 4, 1, 0] = 1
        h[:, 5, 1, 1], h[:, 5, 2, 2] = 2, -2
        h[:, 6, 1, 2] = h[:, 6, 2, 1] = 1
        h[:, 7] = 2*np.eye(3)
        return v, d, h

    def test_cartesian_polynomial_jets(self):
        jets = self.g.field_jets(self.polynomial_coefficients())
        expected = self.exact_polynomials(self.g.xyz)
        for key, exact, tol in zip(("values", "gradient", "hessian"), expected, (2e-14, 3e-11, 2e-7)):
            np.testing.assert_allclose(jets[key], exact, rtol=0, atol=tol)
        np.testing.assert_allclose(jets["hessian"], np.swapaxes(jets["hessian"], -1, -2), rtol=0, atol=2e-12)

    def test_axis_and_offgrid_sampling(self):
        points = np.array([[0., 0., 0.], [.1, 0., 0.], [-.1, 0., 0.], [.3, 0., 0.], [-.4, 0., 0.], [.1, .12, -.19], [-.2, -.11, .07]])
        jets = self.g.sample(self.polynomial_coefficients(), points)
        for key, exact, tol in zip(("values", "gradient", "hessian"), self.exact_polynomials(points), (2e-13, 3e-11, 2e-8)):
            np.testing.assert_allclose(jets[key], exact, rtol=0, atol=tol)
        plan = self.g.plan(points)
        planned = plan.sample(self.polynomial_coefficients())
        chunked = self.g.sample(self.polynomial_coefficients(), points, chunk_size=2)
        np.testing.assert_allclose(plan.values(self.polynomial_coefficients()), jets["values"], atol=2e-14, rtol=0)
        for key in jets:
            np.testing.assert_allclose(planned[key], jets[key], atol=1e-12, rtol=0)
            np.testing.assert_allclose(chunked[key], jets[key], atol=1e-12, rtol=0)
        partials = self.g.coefficient_partials(self.polynomial_coefficients())
        cached = plan.from_partials(partials, trailing=(8,))
        sampled = self.g.sample(self.polynomial_coefficients(), points, chunk_size=2, partials=partials)
        for key in jets:
            np.testing.assert_array_equal(cached[key], planned[key])
            np.testing.assert_array_equal(sampled[key], chunked[key])

    def test_fourier_completeness_and_scalar_shape(self):
        rng = np.random.default_rng(710)
        c = rng.normal(size=self.g.coefficient_shape)
        physical = self.g.evaluate(c)
        recovered = self.g.fit_values(physical)
        # Near an axis q^4 can be 1e-11: mixed physical values cannot retain
        # all digits of a tiny high-m coefficient next to an O(1) m=0 mode.
        # Test the physical error, then the isolated sectors without that
        # unavoidable floating-point dynamic-range loss.
        np.testing.assert_allclose(self.g.evaluate(recovered), physical, rtol=0, atol=6e-15)
        for k in range(self.g.nm):
            isolated = np.zeros_like(c)
            isolated[:, :, k] = c[:, :, k]
            roundtrip = self.g.fit_values(self.g.evaluate(isolated))
            np.testing.assert_allclose(roundtrip[:, :, k], isolated[:, :, k], rtol=3e-12, atol=3e-12)
        self.assertEqual(self.g.field_jets(c)["gradient"].shape, (self.g.npoints, 3))
        self.assertEqual(set(self.g.modes), set(range(-4, 5)))
        np.testing.assert_allclose(self.g.inverse_project(self.g.project(physical)), physical, rtol=0, atol=6e-15)

    def test_independent_differences_all_modes(self):
        g = self.g
        rng = np.random.default_rng(771)
        c = np.empty(g.coefficient_shape)
        t, e = np.meshgrid(g.t, g.eta, indexing="ij")
        for k in range(g.nm):
            a = rng.normal(size=4)
            c[:, :, k] = a[0]+a[1]*t+a[2]*e+a[3]*t*e
        points = np.array([[.07, .19, .12], [-.12, -.14, .22], [.31, .02, -.09]])
        jets = g.sample(c, points)
        eps = 2e-5
        for axis in range(3):
            step = np.eye(3)[axis]*eps
            plus, minus = g.sample(c, points+step), g.sample(c, points-step)
            np.testing.assert_allclose((plus["values"]-minus["values"])/(2*eps), jets["gradient"][:, axis], rtol=0, atol=2e-7)
            np.testing.assert_allclose((plus["gradient"]-minus["gradient"])/(2*eps), jets["hessian"][:, :, axis], rtol=0, atol=3e-6)

    def test_exact_spheroid_boundary_tau(self):
        g, c = self.g, self.polynomial_coefficients()
        outer = self.exact_polynomials(g.outer_xyz)[0]
        residual = np.ones((g.npoints, 8))
        replaced = g.replace_outer_rows(residual, c, outer).reshape(g.point_shape+(8,))
        np.testing.assert_allclose(replaced[-1], 0, rtol=0, atol=2e-14)
        np.testing.assert_array_equal(replaced[:-1], 1)
        np.testing.assert_array_equal(residual, 1)
        np.testing.assert_allclose(g.outer_xyz[:, 0]**2/g.major_radius**2+(g.outer_xyz[:, 1]**2+g.outer_xyz[:, 2]**2)/g.transverse_radius**2, 1, atol=5e-15)

    def test_sparse_modal_preconditioner_all_modes(self):
        for mapping in ({}, dict(radial_stretch=.2, polar_stretch=2.)):
            g = ProlatePunctureGrid(.2, .5, 14, 16, 4, **mapping)
            c = np.ones(g.coefficient_shape+(2,))
            c[..., 1] *= -.7
            jets = g.field_jets(c)
            rhs = np.trace(jets["hessian"], axis1=-2, axis2=-1)
            # The linear inverse has an inhomogeneous physical Dirichlet row.
            boundary = g.sample(c, g.outer_xyz)["values"]
            rhs = g.replace_outer_rows(rhs, np.zeros_like(c), -boundary)
            recovered = g.laplacian_preconditioner(g.project(rhs))
            np.testing.assert_allclose(recovered, c, rtol=0, atol=3e-7)

    def test_no_finite_inner_excision_and_invalid_inputs(self):
        g = self.g
        self.assertGreater(g.t[0], 0)
        self.assertLess(g.t[-1], g.tmax)
        fine = ProlatePunctureGrid(g.b, .5, 40, 40, 0)
        radius = lambda x: np.min(np.linalg.norm(x.xyz-np.array([x.b, 0, 0]), axis=1))
        self.assertLess(radius(fine), radius(g))
        with self.assertRaises(ValueError):
            g.sample(np.zeros(g.coefficient_shape), np.array([[g.b, 0., 0.]]))
        with self.assertRaises(ValueError):
            g.sample(np.zeros(g.coefficient_shape), np.array([[2., 0., 0.]]))
        with self.assertRaises(ValueError):
            ProlatePunctureGrid(-.1)

    def test_high_modes_retain_full_axis_powers(self):
        g = ProlatePunctureGrid(.2, .5, 12, 14, 6)
        self.assertEqual(g.exponents, (0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6))
        c = np.zeros(g.coefficient_shape)
        c[:, :, -4:] = 1
        points = np.array([[0., 0., 0.], [.3, 0., 0.], [.1, .12, -.07]])
        jets = g.sample(c, points)
        for value in jets.values():
            np.testing.assert_array_equal(value[:2], 0)
        step = 1e-5
        for axis in range(3):
            plus = g.sample(c, points[-1:]+np.eye(3)[axis]*step)
            minus = g.sample(c, points[-1:]-np.eye(3)[axis]*step)
            np.testing.assert_allclose((plus["gradient"]-minus["gradient"])/(2*step), jets["hessian"][-1:, :, axis], rtol=0, atol=3e-6)

    def test_azimuth_oversampling_removes_product_alias(self):
        grids = [ProlatePunctureGrid(.2, .5, 10, 12, 2, azimuth_points=n) for n in (5, 9)]
        projected = []
        for g in grids:
            c = np.zeros(g.coefficient_shape)
            c[:, :, g.modes.index(2)] = 1/np.sqrt(2)
            value = g.evaluate(c)
            result = g.project(value*value)
            projected.append(result)
            expected_mean = .5*(g.t[:, None]*(1-g.eta[None, :]**2))**2
            np.testing.assert_allclose(result[:, :, 0], expected_mean, atol=2e-16, rtol=0)
            np.testing.assert_allclose(g.project(g.inverse_project(c)), c, atol=5e-16, rtol=0)
            self.assertEqual(g.field_jets(c)["values"].shape, (g.npoints,))
        # cos(2phi)^2 contains cos(4phi), which aliases to m=1 on five
        # nodes; nine nodes integrate its projection into |m|<=2 exactly.
        self.assertGreater(np.max(np.abs(projected[0][:, :, 1:])), 1e-3)
        np.testing.assert_allclose(projected[1][:, :, 1:], 0, atol=2e-16, rtol=0)
        with self.assertRaises(ValueError):
            ProlatePunctureGrid(.2, .5, mmax=2, azimuth_points=4)

    def test_focus_map_chain_rule_against_independent_values(self, focus_order=None):
        g = ProlatePunctureGrid(.2, .5, 16, 18, 4, radial_stretch=.2, polar_stretch=2., focus_order=focus_order)
        rng = np.random.default_rng(525)
        amplitude = rng.normal(size=(g.nm, 4))
        s, z = np.meshgrid(g.radial_coordinate, g.polar_coordinate, indexing="ij")
        c = np.stack([a[0]+a[1]*s+a[2]*z+a[3]*s*z for a in amplitude], axis=-1)
        points = np.array([[.07, .19, .12], [-.12, -.14, .22], [.31, .02, -.09]])
        jets = g.sample(c, points)
        def independent(x):
            plus = np.sqrt(np.sum((x-[g.b, 0., 0.])**2, axis=1))
            minus = np.sqrt(np.sum((x+[g.b, 0., 0.])**2, axis=1))
            xi, eta = (plus+minus)/(2*g.b), (minus-plus)/(2*g.b)
            t = (xi-1)/(xi+1)
            s = t/(.2*g.tmax+.8*t)
            z = np.arctanh(np.tanh(2.)*eta)/2
            q, phi = np.sqrt(t*(1-eta*eta)), np.arctan2(x[:, 2], x[:, 1])
            out = np.zeros(len(x))
            for k, m in enumerate(g.modes):
                a = amplitude[k]
                P = a[0]+a[1]*s+a[2]*z+a[3]*s*z
                angular = np.ones(len(x)) if m == 0 else np.sqrt(2)*(np.cos(m*phi) if m > 0 else np.sin(-m*phi))
                out += P*q**abs(m)*angular/(xi*xi-eta*eta)**g.focus_powers[k]
            return out
        np.testing.assert_allclose(jets["values"], independent(points), atol=2e-14, rtol=0)
        h = 2e-4
        offsets, weights = [-2, -1, 1, 2], [1., -8., 8., -1.]
        for i in range(3):
            axis = np.eye(3)[i]
            values = [independent(points+offset*h*axis) for offset in offsets]
            first = sum(weight*value for weight, value in zip(weights, values))/(12*h)
            second = (-values[0]+16*values[1]-30*independent(points)+16*values[2]-values[3])/(12*h*h)
            np.testing.assert_allclose(first, jets["gradient"][:, i], atol=2e-8, rtol=0)
            np.testing.assert_allclose(second, jets["hessian"][:, i, i], atol=2e-6, rtol=0)
            for j in range(i):
                mixed = sum(wi*wj*independent(points+oi*h*axis+oj*h*np.eye(3)[j])
                            for oi, wi in zip(offsets, weights) for oj, wj in zip(offsets, weights))/(144*h*h)
                np.testing.assert_allclose(mixed, jets["hessian"][:, i, j], atol=2e-6, rtol=0)

    def test_focus_order_one_independent_jets(self):
        self.test_focus_map_chain_rule_against_independent_values(focus_order=1)
        g = ProlatePunctureGrid(.2, .5, 12, 14, 4, focus_order=1)
        c = np.zeros(g.coefficient_shape);c[:, :, g.modes.index(2)] = 1
        axis = np.array([[0., 0., 0.], [.1, 0., 0.], [.3, 0., 0.]])
        jets = g.sample(c, axis)
        np.testing.assert_array_equal(jets['values'], 0)
        np.testing.assert_array_equal(jets['gradient'], 0)
        self.assertTrue(np.all(np.isfinite(jets['hessian'])))
        h = 1e-4
        for i in (1, 2):
            derivative = (g.sample(c,axis+h*np.eye(3)[i])['gradient']-g.sample(c,axis-h*np.eye(3)[i])['gradient'])/(2*h)
            np.testing.assert_allclose(derivative, jets['hessian'][:,:,i], atol=1e-3, rtol=1e-5)
        np.testing.assert_allclose(g.outer_values(c),g.sample(c,g.outer_xyz)['values'],atol=1e-14,rtol=0)
        np.testing.assert_allclose(g.fit_values(g.evaluate(c))[:,:,g.modes.index(2)],1,atol=3e-12,rtol=0)

    def test_focus_order_one_rho_log_model_converges_without_power_growth(self):
        directions=np.array([[.2,.7,.68],[-.3,.6,.74],[.5,-.5,.707]])
        directions/=np.linalg.norm(directions,axis=1)[:,None]
        points=np.array([.2,0.,0.])+np.array([.003,.01,.03])[:,None]*directions
        radius=np.linalg.norm(points-[.2,0.,0.],axis=1)
        exact=np.log(radius)/radius*points[:,1]*points[:,2]
        errors=[];newmax=[];oldmax=[]
        for n in (16,24,36):
            g=ProlatePunctureGrid(.2,.5,n,n,2,focus_order=1,radial_stretch=.2,polar_stretch=2.)
            t,eta=np.meshgrid(g.t,g.eta,indexing='ij');xi=(1+t)/(1-t)
            plus,minus=g.b*(xi-eta),g.b*(xi+eta)
            c=np.zeros(g.coefficient_shape)
            c[:,:,g.modes.index(-2)]=np.sqrt(2)*minus*np.log(plus)/(1-t)**2
            errors.append(np.max(abs(g.sample(c,points)['values']-exact)))
            newmax.append(np.max(abs(c)))
            oldmax.append(np.max(abs(c[:,:,g.modes.index(-2)]/(plus*minus/g.b**2))))
        self.assertGreater(errors[0]/errors[1],2)
        self.assertGreater(errors[1]/errors[2],1.8)
        self.assertLess(errors[-1],3e-7)
        self.assertLess(newmax[-1]/newmax[0],1.3)
        self.assertGreater(oldmax[-1]/oldmax[0],5)

    def test_analytic_focus_factor_preconditioner_inverse(self):
        # Use independently evaluated Cartesian Hessians of the exact known
        # focus factor as the RHS. An FD derivative of D^-p fails this test
        # by orders of magnitude for m=3,4 on the actual focused grid.
        g=ProlatePunctureGrid(.20233727083953934,.5,28,36,4,azimuth_points=17,
                             radial_stretch=.2,polar_stretch=2.,focus_order=1)
        for m in (2,3,4):
            k=g.modes.index(m)
            c=np.zeros(g.coefficient_shape);c[:,:,k]=1
            laplacian=np.trace(g.field_jets(c)['hessian'],axis1=-2,axis2=-1)
            rhs=g.project(g.replace_outer_rows(laplacian,np.zeros_like(c),-g.outer_values(c)))[:,:,k]
            recovered=g._build_preconditioner(m).solve(rhs.reshape(-1))
            np.testing.assert_allclose(recovered,1,rtol=0,atol=1e-7)

    def test_focus_map_cartesian_refinement_and_density(self):
        points = np.array([[0., 0., 0.], [.1, 0., 0.], [.3, 0., 0.], [.201, .005, .003], [.21, .03, .01], [.12, -.3, .2]])
        errors = []
        original = self.g
        try:
            for n in (20, 28, 36):
                self.g = ProlatePunctureGrid(original.b, .5, n, n, 4, radial_stretch=.2, polar_stretch=2.)
                jets = self.g.sample(self.polynomial_coefficients(), points)
                errors.append(np.max(abs(jets["hessian"]-self.exact_polynomials(points)[2])))
            self.assertGreater(errors[0]/errors[1], 50)
            self.assertGreater(errors[1]/errors[2], 20)
            self.assertLess(errors[-1], 2e-5)
            uniform = ProlatePunctureGrid(original.b, .5, 24, 32, 0)
            focused = ProlatePunctureGrid(original.b, .5, 24, 32, 0, radial_stretch=.2, polar_stretch=2.)
            distance = lambda g: np.min(np.linalg.norm(g.xyz-[g.b, 0., 0.], axis=1))
            self.assertLess(distance(focused), .3*distance(uniform))
        finally:
            self.g = original


if __name__ == "__main__":
    unittest.main()
