"""Observer tests with closed-form nonspherical fields, without an elliptic solve."""
import unittest
from types import SimpleNamespace
import numpy as np

from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_verify import FlatCTTSampler, cartesian_constraints, real_harmonic_values_and_tangents, scri_compatibility


def constant_free(radius):
    radius = np.asarray(radius)
    return dict(omega=np.ones_like(radius), domega=np.zeros_like(radius), ddomega=np.zeros_like(radius),
                K=np.zeros_like(radius), dK=np.zeros_like(radius))


class SamplerTests(unittest.TestCase):
    def test_all_m_sampler_and_polar_axis(self):
        grid = SphericalChebyshevGrid((0, .4, 1), 14, 3)
        x, y, z = np.moveaxis(grid.x, -1, 0)
        values = np.stack((1 + .1*x - .2*y*z + .07*(x*x-y*y),
                           x*x+y*z, x*y+2*z*z, y*z-x*x), axis=-1)
        sampler = FlatCTTSampler(grid, grid.project(values), (), constant_free)
        points = np.array([[.13, -.22, .17], [.4, .2, -.31], [0, 0, .7], [0, 0, -.31]])
        x, y, z = points.T
        data = sampler.sample(points)
        np.testing.assert_allclose(data["u"], 1+.1*x-.2*y*z+.07*(x*x-y*y), atol=2e-13)
        expected = np.array([[2*x, z, y], [y, x, 4*z], [-2*x, z, y]]).transpose(2, 0, 1)
        np.testing.assert_allclose(data["grad_W"], expected, atol=2e-11)
        expected_u = np.stack((.1+.14*x, -.2*z-.14*y, -.2*y), axis=-1)
        np.testing.assert_allclose(data["grad_u"], expected_u, atol=2e-11)

    def test_harmonic_convention_and_tangency(self):
        grid = SphericalChebyshevGrid((0, 1), 8, 5)
        Y, tangent = real_harmonic_values_and_tangents(5, grid.directions)
        np.testing.assert_allclose(Y, grid.Y, atol=3e-14)
        np.testing.assert_allclose(tangent, grid.tangent, atol=5e-13)
        np.testing.assert_allclose(np.einsum("ahi,ai->ah", tangent, grid.directions), 0, atol=3e-14)

    def test_physical_adm_cartesian_observer_refinement(self):
        grid = SphericalChebyshevGrid((0, .4, 1), 13, 3)
        # psi=1+c/r is harmonic; W=(x^2,0,0) gives nonzero, known H/M.
        values = np.zeros(grid.x.shape[:-1] + (4,))
        values[..., 0] = 1
        values[..., 1] = grid.x[..., 0] ** 2
        c = .11
        sampler = FlatCTTSampler(grid, grid.project(values),
                                (SimpleNamespace(coefficient=c, center=(0, 0, 0)),), constant_free)
        points = np.array([[.17, .23, .19], [-.18, .14, .27], [.16, -.13, .12]])
        psi = 1 + c / np.linalg.norm(points, axis=1)
        exact_H = -32 / 3 * points[:, 0] ** 2 * psi ** -12
        exact_M = np.zeros_like(points)
        exact_M[:, 0] = 8 / 3 * psi ** -6
        errors = []
        for step in (.008, .004, .002):
            result = cartesian_constraints(sampler, points, step)
            errors.append((np.max(np.abs(result["H"]-exact_H)), np.max(np.abs(result["M"]-exact_M))))
        for component in (0, 1):
            self.assertLess(errors[1][component], errors[0][component] / 10, errors)
            self.assertLess(errors[2][component], errors[1][component] / 10, errors)
        self.assertLess(errors[-1][0], 3e-7)
        self.assertLess(errors[-1][1], 2e-7)

    def test_scri_finite_export_and_tensor_negative_control(self):
        grid = SphericalChebyshevGrid((0, .7, 1), 12, 2)
        def free(radius):
            r = np.asarray(radius)
            return dict(omega=(1-r*r)/2, domega=-r, ddomega=-np.ones_like(r),
                        K=-3*np.ones_like(r), dK=np.zeros_like(r))
        values = np.zeros(grid.x.shape[:-1]+(4,))
        epsilon = .02
        values[..., 0] = 1+epsilon*(1-grid.r[:, None])
        sampler = FlatCTTSampler(grid, grid.project(values), (), free)
        point = np.array([[0., 0., 1.]])
        self.assertTrue(np.isfinite(sampler.conformal(point)["Ahat"]).all())
        with self.assertRaises(ValueError):
            sampler.physical(point)
        trace = scri_compatibility(sampler, point)
        self.assertLess(trace["null_normal_linf"], 1e-12)
        np.testing.assert_allclose(trace["normal_phi"], -epsilon, atol=2e-12)
        self.assertAlmostEqual(trace["tensor_linf"], 8*epsilon/3, places=11)

    def test_outer_chart_retains_nonspherical_data(self):
        grid = SphericalChebyshevGrid((0, .7, 1), 13, 3)
        def free(radius):
            r = np.asarray(radius)
            return dict(omega=(1-r*r)/2, domega=-r, ddomega=-np.ones_like(r),
                        K=-3*np.ones_like(r), dK=np.zeros_like(r))
        x, y, z = np.moveaxis(grid.x, -1, 0)
        values = np.zeros(grid.x.shape[:-1]+(4,))
        values[..., 0] = .3+.04*x-.02*y*z
        sampler = FlatCTTSampler(grid, grid.project(values), (), free, outer_chart=True)
        points = np.array([[.3, .4, .75], [-.4, .2, .8], [0., 0., 1.]])
        x, y, z = points.T
        omega = (1-np.sum(points**2, axis=1))/2
        w = .3+.04*x-.02*y*z
        dw = np.stack((np.full_like(x, .04), -.02*z, -.02*y), axis=-1)
        data = sampler.conformal(points)
        np.testing.assert_allclose(data["phi"], 1+omega**3*w, atol=2e-14)
        np.testing.assert_allclose(data["grad_phi"], omega[:, None]**3*dw-3*omega[:, None]**2*w[:, None]*points, atol=3e-13)
        compatibility = scri_compatibility(sampler, np.array([[0., 0., 1.]]))
        self.assertEqual(compatibility["normal_phi_linf"], 0)
        self.assertGreater(compatibility["outer_robin_linf"], .1)


if __name__ == "__main__":
    unittest.main()
