"""Coupled all-m manufactured controls; none of these are vacuum acceptance.

The forcing is evaluated from independent Cartesian polynomial derivatives
and the original psi-form CTT equations, rather than from the solver's
discrete residual.  Its exact correction contains sine/cosine m=1 and m=2
modes in distinct vector components.  Nonconstant K exercises both directions
of the scalar--vector Jacobian coupling.
"""

import os
from pathlib import Path
import unittest

import numpy as np

from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_solver import FlatHyperboloidalCTT, Puncture, PunctureKrylov


def manufactured_free_data(r, kappa=.2):
    r = np.asarray(r)
    s = 1-r*r
    return dict(omega=s/2, domega=-r, ddomega=-np.ones_like(r),
                K=-3+kappa*s**4, dK=-8*kappa*r*s**3)


def original_ctt_sources(x, phi, gradient, laplacian, A, divergence, kappa=.2):
    """Independent original-psi CTT equations, scaled only by Omega^(5/2).

    Angular point values at scri are zero placeholders, since the elliptic
    problem replaces those rows.  Momentum is unscaled in this point oracle.
    """
    r2 = np.sum(x*x, axis=-1)
    omega = (1-r2)/2
    good = omega > 1e-14
    out = np.zeros(phi.shape+(4,))
    o = omega[good]
    p = phi[good]
    grad_o = -x[good]
    root = np.sqrt(o)
    psi = p/root
    lap_psi = laplacian[good]/root
    lap_psi -= np.sum(gradient[good]*grad_o, axis=-1)/o**1.5
    lap_psi += 1.5*p/o**1.5 + .75*p*np.sum(grad_o*grad_o, axis=-1)/o**2.5
    K = -3+kappa*(1-r2[good])**4
    grad_K = -8*kappa*(1-r2[good])[:, None]**3*x[good]
    A2 = np.sum(A[good]*A[good], axis=(-2, -1))
    out[..., 0][good] = o**2.5*(lap_psi-K*K*psi**5/12+A2/(8*psi**7))
    out[..., 1:][good] = divergence[good]-(2./3)*psi[:, None]**6*grad_K
    return out


def manufactured_fields(x, epsilon=.04, kappa=.2):
    """phi=1+epsilon*h*x*y; W=epsilon*h*(x²-y²,x*z,y*z)."""
    x = np.asarray(x)
    xx, yy, zz = np.moveaxis(x, -1, 0)
    r2 = np.sum(x*x, axis=-1)
    h = (1-r2)**2
    dh = -4*(1-r2)[..., None]*x
    ddh = 8*x[..., :, None]*x[..., None, :]-4*(1-r2)[..., None, None]*np.eye(3)
    q = np.stack((xx*yy, xx*xx-yy*yy, xx*zz, yy*zz), axis=-1)
    dq = np.zeros(q.shape+(3,))
    dq[..., 0, 0], dq[..., 0, 1] = yy, xx
    dq[..., 1, 0], dq[..., 1, 1] = 2*xx, -2*yy
    dq[..., 2, 0], dq[..., 2, 2] = zz, xx
    dq[..., 3, 1], dq[..., 3, 2] = zz, yy
    ddq = np.zeros((4, 3, 3))
    ddq[0, 0, 1] = ddq[0, 1, 0] = 1
    ddq[1, 0, 0], ddq[1, 1, 1] = 2, -2
    ddq[2, 0, 2] = ddq[2, 2, 0] = 1
    ddq[3, 1, 2] = ddq[3, 2, 1] = 1
    value = epsilon*h[..., None]*q
    value[..., 0] += 1
    first = epsilon*(h[..., None, None]*dq+q[..., :, None]*dh[..., None, :])
    second = epsilon*(h[..., None, None, None]*ddq
        + dh[..., None, :, None]*dq[..., :, None, :]
        + dq[..., :, :, None]*dh[..., None, None, :]
        + q[..., :, None, None]*ddh[..., None, :, :])
    # Explicit tensor divergence from analytic component Hessians, independent
    # of the solver's Laplacian-plus-grad-div contraction.
    DW = first[..., 1:, :]
    DDW = second[..., 1:, :, :]
    trace = sum(DW[..., j, j] for j in range(3))
    A = np.empty(x.shape[:-1]+(3, 3))
    divergence = np.zeros_like(x)
    for i in range(3):
        for j in range(3):
            A[..., i, j] = DW[..., i, j]+DW[..., j, i]
            if i == j:
                A[..., i, j] -= (2./3)*trace
            term = DDW[..., i, j, j]+DDW[..., j, i, j]
            if i == j:
                term = term-(2./3)*sum(DDW[..., k, k, j] for k in range(3))
            divergence[..., i] += term
    lap_phi = sum(second[..., 0, j, j] for j in range(3))
    source = original_ctt_sources(x, value[..., 0], first[..., 0, :], lap_phi, A, divergence, kappa)
    return dict(value=value, gradient=first, hessian=second, A=A,
                divergence=divergence, source=source)


def native_backend():
    specified = os.environ.get('HYPERBOLOIDAL_KRYLOV_LIBRARY')
    if specified:
        return PunctureKrylov(specified)
    for name in ('libHyperboloidalKrylov.dylib', 'libHyperboloidalKrylov.so'):
        path = Path(__file__).resolve().parent/name
        if path.exists():
            return PunctureKrylov(path)
    return None


def interpolate_radial(source_grid, target_grid, coefficients):
    """Barycentric interpolation, retaining distinct copies of each join."""
    np.testing.assert_array_equal(source_grid.radial_bounds, target_grid.radial_bounds)
    out = np.empty((target_grid.nr,)+coefficients.shape[1:])
    for old, new in zip(source_grid.domains, target_grid.domains):
        nodes = source_grid.r[old]
        weights = (-1.)**np.arange(len(nodes))
        weights[[0, -1]] *= .5
        difference = target_grid.r[new, None]-nodes[None, :]
        exact = difference == 0
        matrix = weights[None, :]/np.where(exact, 1, difference)
        matrix /= np.sum(matrix, axis=1)[:, None]
        for row in np.flatnonzero(exact.any(axis=1)):
            matrix[row] = exact[row]
        out[new] = np.einsum('ab,bmc->amc', matrix, coefficients[old], optimize=True)
    return out


class CoupledSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = SphericalChebyshevGrid((0, .35, .7, 1), 9, lmax=3, ntheta=12, nphi=27)
        cls.problem = FlatHyperboloidalCTT(cls.grid, manufactured_free_data(cls.grid.r), [])
        cls.oracle = manufactured_fields(cls.grid.x)
        cls.exact = cls.grid.project(cls.oracle['value'])

    def test_continuum_source_and_all_azimuthal_modes(self):
        g, p = self.grid, self.problem
        source = p.project_source(self.oracle['source'])
        difference = p.residual(self.exact)-source
        self.assertLess(np.max(abs(difference)), 2e-11)
        # Each component has a different nonzero angular mode, including sine.
        for component, mode in enumerate(((2, -2), (2, 2), (2, 1), (2, -1))):
            self.assertGreater(np.max(abs(self.exact[:, g.modes.index(mode), component])), 1e-3)
        observed = p.fields(self.exact)
        good = g.derivative_valid
        np.testing.assert_allclose(observed['A'][good], self.oracle['A'][good], atol=2e-12)
        np.testing.assert_allclose(observed['div_A'][good], self.oracle['divergence'][good], atol=2e-10)

    def test_fixed_row_scaling_preserves_equations_and_boundaries(self):
        g, p = self.grid, self.problem
        weights = p.row_weights.copy()
        self.assertTrue(np.all(weights > 0))
        np.testing.assert_array_equal(weights[list(g.boundary_row_indices)], 1)
        scaled = p.residual(self.exact).reshape(p.shape)
        raw = p.residual(self.exact, scaled=False).reshape(p.shape)
        np.testing.assert_allclose(scaled, raw*weights, rtol=2e-14, atol=2e-14)
        p.residual(.99*self.exact)
        np.testing.assert_array_equal(weights, p.row_weights)
        source = p.project_source(self.oracle['source']).reshape(p.shape)
        np.testing.assert_array_equal(source[list(g.boundary_row_indices)], 0)

    def test_jvp_fieldwise_second_order_difference_and_cross_couplings(self):
        g, p = self.grid, self.problem
        x, y, z = np.moveaxis(g.x, -1, 0)
        h = (1-np.sum(g.x*g.x, axis=-1))**2
        direction = g.project(np.stack((h*(.1+.15*(x*x-z*z)), -.17*h*y*z,
                                        .13*h*x*y, .11*h*(x*x-y*y)), axis=-1))
        base = self.exact+.3*direction
        jd = p.jvp(base, direction).reshape(p.shape)
        errors = []
        for epsilon in (.05, .025, .0125):
            fd = (p.residual(base+epsilon*direction)-p.residual(base-epsilon*direction))/(2*epsilon)
            delta = fd.reshape(p.shape)-jd
            errors.append(np.linalg.norm(delta, axis=(0, 1))/np.linalg.norm(jd, axis=(0, 1)))
        errors = np.array(errors)
        self.assertTrue(np.all(errors[1] < .4*errors[0]), errors)
        self.assertTrue(np.all(errors[2] < .4*errors[1]), errors)
        self.assertLess(np.max(errors[-1]), 1e-5)
        scalar_direction = direction.copy()
        scalar_direction[..., 1:] = 0
        vector_direction = direction.copy()
        vector_direction[..., 0] = 0
        scalar_to_vector = p.jvp(base, scalar_direction).reshape(p.shape)[g.interior_rows, :, 1:]
        vector_to_scalar = p.jvp(base, vector_direction).reshape(p.shape)[g.interior_rows, :, 0]
        self.assertGreater(np.linalg.norm(scalar_to_vector), .01)
        self.assertGreater(np.linalg.norm(vector_to_scalar), 1e-6)

    def test_all_m_manufactured_nonlinear_solve_and_offgrid_recovery(self):
        g, p = self.grid, self.problem
        initial = np.zeros_like(self.exact)
        initial[:, 0, 0] = np.sqrt(4*np.pi)  # phi=1, W=0, with no oracle guess.
        solution, history = p.solve(initial, source=p.project_source(self.oracle['source']),
            tolerance=2e-11, max_newton=10, max_krylov=300, restart=60,
            linear_backend=native_backend())
        coefficients = solution.reshape(p.shape)
        self.assertLess(np.max(abs(coefficients-self.exact)), 2e-9)
        self.assertGreater(len(history), 1)
        self.assertLess(history[-1]['residual_linf'], 2e-11)
        check = SphericalChebyshevGrid(g.radial_bounds, 12, lmax=g.lmax, ntheta=15, nphi=31)
        check_coefficients = interpolate_radial(g, check, coefficients)
        oracle = manufactured_fields(check.x)
        values = check.evaluate(check_coefficients)
        np.testing.assert_allclose(values, oracle['value'], atol=3e-9)
        check_problem = FlatHyperboloidalCTT(check, manufactured_free_data(check.r), [])
        fields = check_problem.fields(check_coefficients)
        point_source = original_ctt_sources(check.x, fields['phi'], fields['grad_phi'],
            fields['lap_phi'], fields['A'], fields['div_A'])
        good = check.derivative_valid & (check.r < 1)
        self.assertLess(np.max(abs(point_source[good]-oracle['source'][good])), 2e-7)

    def test_positivity_and_invalid_free_data(self):
        g, p = self.grid, self.problem
        bad = self.exact.copy()
        bad[:, 0, 0] = -np.sqrt(4*np.pi)
        with self.assertRaises(ValueError):
            p.residual(bad)
        bad = self.exact.copy()
        bad[3, 2, 0] = np.nan
        with self.assertRaises((ValueError, FloatingPointError)):
            p.residual(bad)
        free = manufactured_free_data(g.r)
        free['omega'][4] = -1
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, free, [])
        free = manufactured_free_data(g.r)
        free['K'][3] = np.nan
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, free, [])
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, manufactured_free_data(g.r), [Puncture(-.1)])
        seed = np.zeros((g.nr, g.na, 3, 3))
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, manufactured_free_data(g.r), [], seed=seed)
        seed[..., 0, 0] = 1
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, manufactured_free_data(g.r), [], seed=seed,
                                seed_divergence=np.zeros((g.nr, g.na, 3)))

    def test_native_krylov_callback_abi(self):
        backend = native_backend()
        if backend is None:
            self.skipTest('no explicitly available native Krylov library')
        matrix = np.array([[4., 1., -.5], [.3, 3., .2], [0., -.4, 2.]])
        expected = np.array([.3, -.7, 1.2])
        rhs = np.einsum('ij,j->i', matrix, expected)
        solution, info = backend.solve(lambda v: np.einsum('ij,j->i', matrix, v),
                                      lambda v: v/np.diag(matrix), rhs, 1e-12, 20, 5)
        self.assertEqual(info['status'], 0)
        np.testing.assert_allclose(solution, expected, atol=1e-12)
        self.assertLess(info['true_residual'], 1e-12)


if __name__ == '__main__':
    unittest.main()
