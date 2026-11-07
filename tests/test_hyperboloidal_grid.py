"""Independent polynomial/analytic controls for the full-angular grid."""

import unittest
import numpy as np

from hyperboloidal_grid import SphericalChebyshevGrid


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = SphericalChebyshevGrid((0, .4, 1), (9, 10), lmax=4)

    def test_orthonormal_all_modes_and_components(self):
        g = self.grid
        self.assertEqual(g.nh, 25)
        self.assertEqual(set(g.modes), {(ell, m) for ell in range(5) for m in range(-ell, ell+1)})
        np.testing.assert_allclose(np.einsum('ma,an->mn', g.projection, g.Y), np.eye(g.nh), atol=5e-15)
        self.assertAlmostEqual(g.weights.sum(), 4*np.pi, places=13)
        rng = np.random.default_rng(2718)
        c = rng.normal(size=(g.nr, g.nh, 3))
        np.testing.assert_allclose(g.project(g.evaluate(c)), c, atol=2e-14)
        constant = g.project_angular(np.full((g.na, 2), [1.23, -.17]))
        np.testing.assert_array_equal(constant[1:], 0)
        np.testing.assert_array_equal(constant[0], np.sqrt(4*np.pi)*np.array([1.23, -.17]))

    def test_radial_blocks_and_interface_copies(self):
        g = self.grid
        np.testing.assert_allclose(np.einsum('ij,j->i', g.Dr, g.r**3), 3*g.r**2, atol=3e-14)
        np.testing.assert_allclose(np.einsum('ij,j->i', g.Drr, g.r**3), 6*g.r, atol=3e-12)
        left, right = g.interfaces[0]
        self.assertEqual(g.r[left], g.r[right])
        self.assertEqual(g.r[0], 0)
        self.assertEqual(g.r[-1], 1)
        self.assertTrue(np.all(g.Dr[:right, right:] == 0))
        self.assertTrue(np.all(g.Drr[right:, :right] == 0))

    def test_narrow_domain_constant_derivative_is_exact(self):
        g = SphericalChebyshevGrid((0, .97, 1), (9, 24), lmax=2)
        c = np.broadcast_to(np.arange(g.nh, dtype=float)[None, :, None]+np.array([.966, -.42]),
                            (g.nr, g.nh, 2)).copy()
        np.testing.assert_array_equal(g.radial_derivative(c), 0)
        np.testing.assert_array_equal(g.radial_derivative(c, order=2), 0)
        # The two domains can have different constants; differentiation must
        # not cross the duplicate interface, where continuity is a separate row.
        c[g.domains[1]] += .037
        np.testing.assert_array_equal(g.radial_derivative(c, order=2), 0)

    def check_polynomial(self, values, gradient, hessian, tolerance=3e-10):
        g = self.grid
        c = g.project(values)
        good = g.derivative_valid
        np.testing.assert_allclose(g.evaluate(c), values, atol=2e-14)
        np.testing.assert_allclose(g.gradient(c)[good], gradient[good], atol=tolerance)
        observed = g.hessian(c)
        np.testing.assert_allclose(observed[good], hessian[good], atol=tolerance)
        np.testing.assert_allclose(observed, observed.swapaxes(-1, -2), atol=tolerance)
        np.testing.assert_allclose(g.laplacian(c)[good], np.trace(hessian, axis1=-2, axis2=-1)[good], atol=tolerance)
        np.testing.assert_allclose(np.trace(observed, axis1=-2, axis2=-1)[good], g.laplacian(c)[good], atol=tolerance)
        self.assertTrue(np.all(observed[~good] == 0))

    def test_cartesian_linear_fields(self):
        g = self.grid
        for component in range(3):
            grad = np.zeros_like(g.x)
            grad[:, :, component] = 1
            self.check_polynomial(g.x[:, :, component], grad, np.zeros(g.x.shape+(3,)))

    def test_cartesian_quadratic_fields(self):
        g = self.grid
        x, y, z = np.moveaxis(g.x, -1, 0)
        zero = np.zeros_like(x)
        hessian = np.zeros(g.x.shape+(3,))
        hessian[:, :, 0, 1] = hessian[:, :, 1, 0] = 1
        self.check_polynomial(x*y, np.stack((y, x, zero), axis=-1), hessian)
        hessian = np.zeros_like(hessian)
        hessian[:, :, 0, 0], hessian[:, :, 1, 1] = 2, -2
        self.check_polynomial(x*x-y*y, np.stack((2*x, -2*y, zero), axis=-1), hessian)
        hessian = np.broadcast_to(2*np.eye(3), g.x.shape+(3,))
        self.check_polynomial(x*x+y*y+z*z, 2*g.x, hessian)

    def test_highest_degree_sine_mode(self):
        g = self.grid
        x, y, _ = np.moveaxis(g.x, -1, 0)
        values = x**3*y-x*y**3  # pure sin(4 phi), ell=4
        gradient = np.stack((3*x*x*y-y**3, x**3-3*x*y*y, np.zeros_like(x)), axis=-1)
        hessian = np.zeros(g.x.shape+(3,))
        hessian[:, :, 0, 0], hessian[:, :, 1, 1] = 6*x*y, -6*x*y
        hessian[:, :, 0, 1] = hessian[:, :, 1, 0] = 3*(x*x-y*y)
        self.check_polynomial(values, gradient, hessian)
        c = g.project(values)
        m = g.modes.index((4, -4))
        self.assertGreater(np.max(abs(c[:, m])), .1)
        c[:, m] = 0
        self.assertLess(np.max(abs(c)), 2e-15)

    def test_analytic_nonpolynomial_refinement(self):
        errors = []
        for count in (6, 10, 16):
            g = SphericalChebyshevGrid((.1, 1), count, lmax=1)
            n, r = g.directions, g.r[:, None]
            x = g.x[:, :, 0]
            values = np.exp(r)*x
            unit_x = np.array([1., 0., 0.])
            nn = n[:, :, None]*n[:, None, :]
            exact = np.exp(r)[:, :, None, None]*(
                unit_x[None, None, :, None]*n[None, :, None, :]
                + n[None, :, :, None]*unit_x[None, None, None, :]
                + x[:, :, None, None]*(nn[None, :, :, :] + (np.eye(3)[None, None, :, :]-nn[None, :, :, :])/r[:, :, None, None]))
            errors.append(float(np.max(abs(g.hessian(g.project(values))-exact))))
        self.assertGreater(errors[0], 1e-4)
        self.assertLess(errors[1], errors[0]*1e-3)
        self.assertLess(errors[2], 2e-10)

    def test_boundary_rows_and_interface_constraints(self):
        g = self.grid
        c = g.project(1+np.sum(g.x*g.x, axis=-1))
        rows = g.boundary_rows(c, outer_value=2.)
        self.assertEqual(set(rows), set(g.boundary_row_indices))
        for value in rows.values():
            np.testing.assert_allclose(value, 0, atol=8e-13)
        residual = np.ones_like(c)
        replaced = g.apply_boundary_conditions(residual, c, outer_value=2.)
        self.assertTrue(np.all(residual == 1))
        self.assertTrue(np.all(replaced[g.interior_rows] == 1))
        left, right = g.interfaces[0]
        bad = c.copy()
        bad[right, 2] += .3
        jump, slope_jump = g.interface_residuals(bad)[0]
        self.assertAlmostEqual(jump[2], -.3)
        self.assertGreater(np.max(abs(slope_jump)), .3)
        # Nonspherical Dirichlet data may be angular samples or coefficients.
        angular = g.directions[:, 0]*g.directions[:, 1]
        c = g.project(g.x[:, :, 0]*g.x[:, :, 1])
        np.testing.assert_allclose(g.boundary_rows(c, outer_value=angular)[g.nr-1], 0, atol=2e-15)
        np.testing.assert_allclose(g.boundary_rows(c, outer_value=np.einsum('ma,a->m', g.projection, angular))[g.nr-1], 0, atol=2e-15)

    def test_vector_boundary_api_and_linear_matrix(self):
        g = self.grid
        rng = np.random.default_rng(1618)
        c = rng.normal(size=(g.nr, g.nh, 4))
        residual = rng.normal(size=c.shape)
        outer = rng.normal(size=(g.nh, 4))
        constrained = g.boundary_rows(residual, c, outer)
        for component in range(4):
            scalar = g.boundary_rows(c[:, :, component], outer_value=outer[:, component])
            for row in g.boundary_row_indices:
                np.testing.assert_allclose(constrained[row, :, component], scalar[row], atol=2e-13)
        for mode, (ell, _) in enumerate(g.modes):
            matrix = np.eye(g.nr)
            self.assertIs(g.radial_boundary_matrix(matrix, ell), matrix)
            applied = np.einsum('ij,j->i', matrix, c[:, mode, 0])
            homogeneous = g.boundary_rows(c[:, :, 0], outer_value=0.)
            for row in g.boundary_row_indices:
                self.assertAlmostEqual(applied[row], homogeneous[row][mode], places=11)

    def test_invalid_configuration(self):
        for kwargs in ({'radial_bounds':(0, 0, 1)}, {'radial_points':2},
                       {'radial_points':(8, 8)}, {'lmax':-1},
                       {'ntheta':4}, {'nphi':5}):
            with self.assertRaises(ValueError):
                SphericalChebyshevGrid(**kwargs)


if __name__ == '__main__':
    unittest.main()
