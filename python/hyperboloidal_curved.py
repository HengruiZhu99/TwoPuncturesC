"""Covariant four-field hyperboloidal CTT equations on prescribed geometry.

All tensor components are Cartesian. Derivative indices come last; W and
the longitudinal tensor have contravariant indices. This module knows no
grid, reference solution, puncture boundary condition, or angular symmetry.
"""
from __future__ import annotations

import numpy as np
import hyperboloidal_cpu as cpu


class MetricGeometry:
    """Connection and curvature from covariant metric jets through order 2."""

    def __init__(self, metric, first, second):
        self.h = np.asarray(metric, dtype=float)
        self.dh = np.asarray(first, dtype=float)
        self.ddh = np.asarray(second, dtype=float)
        shape = self.h.shape[:-2]
        if self.h.shape[-2:] != (3, 3) or self.dh.shape != shape+(3, 3, 3) or self.ddh.shape != shape+(3, 3, 3, 3):
            raise ValueError('metric jet shapes disagree')
        if not all(np.all(np.isfinite(a)) for a in (self.h, self.dh, self.ddh)):
            raise ValueError('nonfinite metric jet')
        if not np.allclose(self.h, self.h.swapaxes(-1, -2), rtol=1e-13, atol=1e-13):
            raise ValueError('metric must be symmetric')
        np.linalg.cholesky(self.h)
        self.inverse = np.linalg.inv(self.h)
        inv = self.inverse
        self.dinverse = -np.einsum('...ia,...abk,...bj->...ijk', inv, self.dh, inv)
        self.Gamma = np.zeros(shape+(3, 3, 3))
        self.dGamma = np.zeros(shape+(3, 3, 3, 3))
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for l in range(3):
                        C = self.dh[..., l, k, j]+self.dh[..., l, j, k]-self.dh[..., j, k, l]
                        self.Gamma[..., i, j, k] += .5*inv[..., i, l]*C
                        for m in range(3):
                            dC = self.ddh[..., l, k, j, m]+self.ddh[..., l, j, k, m]-self.ddh[..., j, k, l, m]
                            self.dGamma[..., i, j, k, m] += .5*(self.dinverse[..., i, l, m]*C+inv[..., i, l]*dC)
        self.Ricci = np.zeros_like(self.h)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    self.Ricci[..., i, j] += self.dGamma[..., k, i, j, k]-self.dGamma[..., k, i, k, j]
                    for l in range(3):
                        self.Ricci[..., i, j] += self.Gamma[..., k, i, j]*self.Gamma[..., l, k, l]-self.Gamma[..., l, i, k]*self.Gamma[..., k, j, l]
        self.R = np.einsum('...ij,...ij->...', inv, self.Ricci)

    def laplacian(self, gradient, hessian):
        covariant = hessian-np.einsum('...kij,...k->...ij', self.Gamma, gradient)
        return np.einsum('...ij,...ij->...', self.inverse, covariant)

    def dot(self, a, b):
        return np.einsum('...ij,...i,...j->...', self.inverse, a, b)

    def raise_covariant_tensor(self, tensor, derivative):
        inv, di = self.inverse, self.dinverse
        raised = np.einsum('...ia,...jb,...ab->...ij', inv, inv, tensor)
        d = np.einsum('...iam,...jb,...ab->...ijm', di, inv, tensor)
        d += np.einsum('...ia,...jbm,...ab->...ijm', inv, di, tensor)
        d += np.einsum('...ia,...jb,...abm->...ijm', inv, inv, derivative)
        return raised, d

    def divergence(self, upper, derivative):
        out = np.einsum('...ijj->...i', derivative).copy()
        out += np.einsum('...ijk,...kj->...i', self.Gamma, upper)
        out += np.einsum('...jjk,...ik->...i', self.Gamma, upper)
        return out

    def longitudinal(self, W, first, second):
        """Return (L_h W)^ij and D_j(L_h W)^ij, with every connection term."""
        if cpu.enabled():
            return cpu.longitudinal(self, W, first, second)
        inv, di, G, dG = self.inverse, self.dinverse, self.Gamma, self.dGamma
        covd = first+np.einsum('...ijk,...k->...ij', G, W)
        dcovd = second+np.einsum('...ijkm,...k->...ijm', dG, W)
        dcovd += np.einsum('...ijk,...km->...ijm', G, first)
        div = np.einsum('...ii->...', covd)
        ddiv = np.einsum('...iim->...m', dcovd)
        one = np.einsum('...ik,...jk->...ij', covd, inv)
        L = one+one.swapaxes(-1, -2)-(2/3)*div[..., None, None]*inv
        done = np.einsum('...ikm,...jk->...ijm', dcovd, inv)
        done += np.einsum('...ik,...jkm->...ijm', covd, di)
        dL = done+done.swapaxes(-3, -2)
        dL -= (2/3)*(ddiv[..., None, None, :]*inv[..., None]+div[..., None, None, None]*di)
        return L, self.divergence(L, dL)

    def tensor_product(self, A, B):
        if cpu.enabled():
            return cpu.tensor_product(self.h, A, B)
        return np.einsum('...ia,...jb,...ij,...ab->...', self.h, self.h, A, B)


class CurvedCTTOperator:
    """Local equations and analytic linearization with fixed free data.

    Required free keys: h, dh, ddh, omega, grad_omega, hess_omega, K,
    grad_K, M_cov, dM_cov. Optional `R` and `div_M` permit a native
    cancellation-free geometry evaluation, but must be validated against the
    full metric/seed jets independently. No exact solution enters equations.
    """

    def __init__(self, free):
        self.geometry = MetricGeometry(free['h'], free['dh'], free['ddh'])
        g = self.geometry
        self.o = np.asarray(free['omega'])
        self.go = np.asarray(free['grad_omega'])
        self.K = np.asarray(free['K'])
        self.gK = np.asarray(free['grad_K'])
        self.safe_o = np.where(self.o > 0, self.o, 1.)
        if np.any(self.o < 0) or np.any((self.o == 0)[..., None]*(self.gK != 0)):
            raise ValueError('Omega must be nonnegative and K constant at scri')
        self.M, dM = g.raise_covariant_tensor(free['M_cov'], free['dM_cov'])
        self.divM = np.asarray(free['div_M']) if 'div_M' in free else g.divergence(self.M, dM)
        self.R = np.asarray(free.get('R', g.R))
        self.C = .75*g.dot(self.go, self.go)-.5*self.o*g.laplacian(self.go, free['hess_omega'])-.125*self.o**2*self.R
        self.raised_grad_K = np.einsum('...ij,...j->...i', g.inverse, self.gK)

    def fields(self, value, gradient, hessian):
        phi = value[..., 0]
        if np.any(phi <= 0) or not np.all(np.isfinite(phi)):
            raise ValueError('nonpositive/nonfinite conformal factor')
        L, divL = self.geometry.longitudinal(value[..., 1:], gradient[..., 1:, :], hessian[..., 1:, :, :])
        A = self.M+L
        return dict(phi=phi, grad_phi=gradient[..., 0, :],
                    lap_phi=self.geometry.laplacian(gradient[..., 0, :], hessian[..., 0, :, :]),
                    A=A, div_A=self.divM+divL, A2=self.geometry.tensor_product(A, A))

    def residual(self, value, gradient, hessian, return_fields=False):
        f = self.fields(value, gradient, hessian)
        p = f['phi']
        H = self.o**2*f['lap_phi']-self.o*self.geometry.dot(self.go, f['grad_phi'])
        H += self.C*p-self.K**2*p**5/12+self.o**6*f['A2']/(8*p**7)
        M = f['div_A']-(2/3)*(p**6/self.safe_o**3)[..., None]*self.raised_grad_K
        residual = np.concatenate((H[..., None], M), axis=-1)
        return (residual, f) if return_fields else residual

    def jvp(self, value, gradient, hessian, delta, dgradient, dhessian, fields=None,
            return_intermediates=False):
        f = self.fields(value, gradient, hessian) if fields is None else fields
        p, dp = f['phi'], delta[..., 0]
        dA, ddiv = self.geometry.longitudinal(delta[..., 1:], dgradient[..., 1:, :], dhessian[..., 1:, :, :])
        H = self.o**2*self.geometry.laplacian(dgradient[..., 0, :], dhessian[..., 0, :, :])
        H -= self.o*self.geometry.dot(self.go, dgradient[..., 0, :])
        H += (self.C-5*self.K**2*p**4/12-7*self.o**6*f['A2']/(8*p**8))*dp
        cross = self.geometry.tensor_product(f['A'], dA)
        H += self.o**6*cross/(4*p**7)
        M = ddiv-4*(p**5*dp/self.safe_o**3)[..., None]*self.raised_grad_K
        result = np.concatenate((H[..., None], M), axis=-1)
        return (result, cross) if return_intermediates else result

    def physical_constraints(self, residual, phi):
        H = -8*residual[..., 0]/phi**5
        M = np.einsum('...ij,...j->...i', self.geometry.h, residual[..., 1:])
        M *= (self.o**3/phi**6)[..., None]
        return H, M
