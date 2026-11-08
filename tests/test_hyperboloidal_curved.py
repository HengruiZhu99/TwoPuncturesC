"""Independent analytic curvature, conformal covariance, and coupled JVP tests."""
import unittest
import numpy as np
from hyperboloidal_curved import MetricGeometry, CurvedCTTOperator


def metric_fixture(x):
    f = .08*x[:, 0]**2+.05*x[:, 1]*x[:, 2]+.04*x[:, 2]
    df = np.stack((.16*x[:, 0], .05*x[:, 2], .05*x[:, 1]+.04), axis=-1)
    ddf = np.broadcast_to([[.16, 0, 0], [0, 0, .05], [0, .05, 0]], (len(x), 3, 3))
    h = np.exp(4*f)[:, None, None]*np.eye(3)
    dh = 4*h[..., None]*df[:, None, None, :]
    ddh = h[..., None, None]*(4*ddf+16*df[:, :, None]*df[:, None, :])[:, None, None, :, :]
    return f, df, ddf, h, dh, ddh


class CurvedOperatorTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).uniform(-.7, .7, (17, 3))
        self.f, self.df, self.ddf, h, dh, ddh = metric_fixture(self.x)
        self.g = MetricGeometry(h, dh, ddh)

    def test_metric_curvature_against_conformal_identity(self):
        expected = np.exp(-4*self.f)*(-8*np.trace(self.ddf, axis1=-2, axis2=-1)-8*np.sum(self.df**2, axis=-1))
        np.testing.assert_allclose(self.g.R, expected, rtol=3e-14, atol=3e-14)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    exact = 2*((i == k)*self.df[:, j]+(i == j)*self.df[:, k]-(j == k)*self.df[:, i])
                    np.testing.assert_allclose(self.g.Gamma[:, i, j, k], exact, atol=3e-15)

    def test_longitudinal_conformal_covariance(self):
        x = self.x
        W = np.stack((x[:, 0]**2+x[:, 1], x[:, 0]*x[:, 2], x[:, 1]**2), axis=-1)
        d = np.zeros((len(x), 3, 3)); dd = np.zeros((len(x), 3, 3, 3))
        d[:, 0, 0] = 2*x[:, 0]; d[:, 0, 1] = 1
        d[:, 1, 0] = x[:, 2]; d[:, 1, 2] = x[:, 0]; d[:, 2, 1] = 2*x[:, 1]
        dd[:, 0, 0, 0] = 2; dd[:, 1, 0, 2] = 1; dd[:, 1, 2, 0] = 1; dd[:, 2, 1, 1] = 2
        flatL = d+d.swapaxes(-1, -2)-(2/3)*np.trace(d, axis1=-2, axis2=-1)[:, None, None]*np.eye(3)
        flatdiv = np.trace(dd, axis1=-2, axis2=-1)+np.einsum('p j i j->p i', dd)/3
        L, div = self.g.longitudinal(W, d, dd)
        expectedL = np.exp(-4*self.f)[:, None, None]*flatL
        expecteddiv = np.exp(-4*self.f)[:, None]*(flatdiv+6*np.einsum('pij,pj->pi', flatL, self.df))
        np.testing.assert_allclose(L, expectedL, rtol=5e-14, atol=5e-14)
        np.testing.assert_allclose(div, expecteddiv, rtol=5e-14, atol=5e-14)
        np.testing.assert_allclose(np.einsum('pij,pij->p', self.g.h, L), 0, atol=1e-14)

    def test_coupled_jvp_and_both_cross_terms(self):
        rng = np.random.default_rng(81); n = len(self.x)
        free = dict(h=self.g.h, dh=self.g.dh, ddh=self.g.ddh,
                    omega=np.full(n, .4), grad_omega=.03*self.x,
                    hess_omega=np.broadcast_to(.03*np.eye(3), (n, 3, 3)),
                    K=-1+.02*self.x[:, 0], grad_K=np.broadcast_to([.02, 0, 0], (n, 3)),
                    M_cov=np.zeros((n, 3, 3)), dM_cov=np.zeros((n, 3, 3, 3)))
        op = CurvedCTTOperator(free)
        value = rng.normal(scale=.1, size=(n, 4)); value[:, 0] += 1.4
        first = rng.normal(scale=.1, size=(n, 4, 3))
        second = rng.normal(scale=.1, size=(n, 4, 3, 3)); second = .5*(second+second.swapaxes(-1, -2))
        delta = rng.normal(scale=.1, size=value.shape)
        dfirst = rng.normal(scale=.1, size=first.shape)
        dsecond = rng.normal(scale=.1, size=second.shape); dsecond = .5*(dsecond+dsecond.swapaxes(-1, -2))
        exact = op.jvp(value, first, second, delta, dfirst, dsecond)
        errors = []
        for eps in (.02, .01, .005):
            plus = op.residual(value+eps*delta, first+eps*dfirst, second+eps*dsecond)
            minus = op.residual(value-eps*delta, first-eps*dfirst, second-eps*dsecond)
            errors.append(np.max(abs((plus-minus)/(2*eps)-exact)))
        self.assertGreater(errors[0]/errors[1], 3.9)
        self.assertGreater(errors[1]/errors[2], 3.9)
        scalar = delta.copy(); scalar[:, 1:] = 0
        vector = delta.copy(); vector[:, 0] = 0
        zero1 = np.zeros_like(first); zero2 = np.zeros_like(second)
        self.assertGreater(np.max(abs(op.jvp(value, first, second, scalar, zero1, zero2)[:, 1:])), 1e-5)
        df = dfirst.copy(); df[:, 0] = 0
        self.assertGreater(np.max(abs(op.jvp(value, first, second, vector, df, zero2)[:, 0])), 1e-6)

    def test_covariant_momentum_rescaling(self):
        n = len(self.x)
        free = dict(h=self.g.h, dh=self.g.dh, ddh=self.g.ddh, omega=np.full(n, .42),
                    grad_omega=np.zeros((n, 3)), hess_omega=np.zeros((n, 3, 3)),
                    K=np.zeros(n), grad_K=np.zeros((n, 3)),
                    M_cov=np.zeros((n, 3, 3)), dM_cov=np.zeros((n, 3, 3, 3)))
        op = CurvedCTTOperator(free)
        residual = np.ones((n, 4)); phi = np.full(n, 2.)
        H, M = op.physical_constraints(residual, phi)
        np.testing.assert_allclose(H, -.25)
        np.testing.assert_allclose(M, .42**3/2**6*np.exp(4*self.f)[:, None]*np.ones((n, 3)))


if __name__ == '__main__':
    unittest.main()
