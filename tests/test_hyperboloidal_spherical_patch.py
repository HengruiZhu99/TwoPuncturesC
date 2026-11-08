"""Analytic spherical-shell sampler, including poles and mixed derivatives."""
import unittest
import numpy as np

from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_spherical_patch import SphericalPatch


class SphericalPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = SphericalChebyshevGrid((.4, .7, .97, 1.), (12, 14, 16), 4)
        cls.patch = SphericalPatch(cls.g)

    @staticmethod
    def polynomials(points):
        x, y, z = points.T
        value = np.stack((np.ones(len(x)), x, y, z, x*y, x*x-y*y, x*x+y*y+z*z), axis=-1)
        grad = np.zeros((len(x), 7, 3))
        grad[:, 1:4] = np.eye(3)
        grad[:, 4, 0], grad[:, 4, 1] = y, x
        grad[:, 5, 0], grad[:, 5, 1] = 2*x, -2*y
        grad[:, 6] = 2*points
        hess = np.zeros((len(x), 7, 3, 3))
        hess[:, 4, 0, 1] = hess[:, 4, 1, 0] = 1
        hess[:, 5, 0, 0], hess[:, 5, 1, 1] = 2, -2
        hess[:, 6] = 2*np.eye(3)
        return dict(values=value, gradient=grad, hessian=hess)

    def coefficients(self):
        values = self.polynomials(self.patch.xyz)["values"]
        return self.g.project(values.reshape(self.g.nr, self.g.na, 7))

    def test_collocation_jets_polynomials(self):
        actual = self.patch.field_jets(self.coefficients())
        expected = self.polynomials(self.patch.xyz)
        for key, tol in (("values", 2e-14), ("gradient", 3e-11), ("hessian", 2e-7)):
            np.testing.assert_allclose(actual[key], expected[key], atol=tol, rtol=0)

    def test_poles_interfaces_and_chunking(self):
        points = np.array([[0., 0., .4], [0., 0., -.7], [0., 0., 1.], [.7, 0., 0.],
                           [-.97, 0., 0.], [.3, .2, .4], [-.1, -.3, .8]])
        c = self.coefficients()
        plan = self.patch.plan(points)
        actual = plan(c)
        np.testing.assert_array_equal(plan.values(c), actual["values"])
        chunked = self.patch.sample(c, points, chunk_size=2)
        expected = self.polynomials(points)
        for key, tol in (("values", 3e-14), ("gradient", 3e-11), ("hessian", 2e-7)):
            np.testing.assert_allclose(actual[key], expected[key], atol=tol, rtol=0)
            np.testing.assert_allclose(chunked[key], actual[key], atol=2e-13, rtol=0)

    def test_native_operator_parity_all_harmonics(self):
        rng = np.random.default_rng(812)
        c = rng.normal(size=(self.g.nr, self.g.nh, 3))
        actual = self.patch.field_jets(c)
        expected = {"values": self.g.evaluate(c).reshape(self.patch.npoints, 3),
                    "gradient": np.stack([self.g.gradient(c[:, :, k]) for k in range(3)], axis=2).reshape(self.patch.npoints, 3, 3),
                    "hessian": np.stack([self.g.hessian(c[:, :, k]) for k in range(3)], axis=2).reshape(self.patch.npoints, 3, 3, 3)}
        for key in actual:
            np.testing.assert_allclose(actual[key], expected[key], rtol=2e-13, atol=2e-7)

    def test_independent_cartesian_differences_all_m(self):
        rng = np.random.default_rng(79)
        amplitudes = rng.normal(size=(self.g.nh, 2))
        c = self.g.r[:, None, None]**2*amplitudes[None]
        points = np.array([[.2, -.4, .3], [-.6, .1, .2], [.04, .01, .86]])
        actual = self.patch.sample(c, points)
        step = 1e-5
        for axis in range(3):
            plus = self.patch.sample(c, points+step*np.eye(3)[axis])
            minus = self.patch.sample(c, points-step*np.eye(3)[axis])
            np.testing.assert_allclose((plus["values"]-minus["values"])/(2*step), actual["gradient"][:, :, axis], rtol=0, atol=2e-7)
            np.testing.assert_allclose((plus["gradient"]-minus["gradient"])/(2*step), actual["hessian"][:, :, :, axis], rtol=0, atol=3e-6)

    def test_constant_derivatives_exactly_zero(self):
        c = np.zeros((self.g.nr, self.g.nh))
        c[:, 0] = np.sqrt(4*np.pi)
        points = np.array([[0., 0., .9997], [.6001, 0., 0.], [0., -.9, 0.]])
        for actual in (self.patch.field_jets(c), self.patch.sample(c, points)):
            np.testing.assert_allclose(actual["values"], 1, atol=2e-16, rtol=0)
            np.testing.assert_array_equal(actual["gradient"], 0)
            np.testing.assert_array_equal(actual["hessian"], 0)

    def test_one_sided_interface_convention(self):
        c = np.zeros((self.g.nr, self.g.nh))
        for index, rows in enumerate(self.g.domains):
            c[rows, 0] = (index+1)*np.sqrt(4*np.pi)
        points = np.array([[.7, 0., 0.], [.97, 0., 0.]])
        np.testing.assert_allclose(self.patch.sample(c, points, side="left")["values"], [1, 2], atol=5e-16, rtol=0)
        np.testing.assert_allclose(self.patch.sample(c, points, side="right")["values"], [2, 3], atol=5e-16, rtol=0)

    def test_invalid_inputs(self):
        c = self.coefficients()
        for point in ([[0., 0., 0.]], [[2., 0., 0.]], [[np.nan, 0., 0.]]):
            with self.assertRaises(ValueError):
                self.patch.sample(c, point)
        with self.assertRaises(ValueError):
            self.patch.sample(c, [[.5, 0., 0.]], chunk_size=0)
        with self.assertRaises(ValueError):
            SphericalPatch(SphericalChebyshevGrid((0., 1.), 8, 2))


if __name__ == "__main__":
    unittest.main()
