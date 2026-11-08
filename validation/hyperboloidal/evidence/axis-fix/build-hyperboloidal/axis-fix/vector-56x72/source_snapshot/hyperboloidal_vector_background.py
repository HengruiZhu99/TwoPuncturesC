"""Core-zero representative of the prescribed Schwarzschild vector profile.

Wbg=(v_ref-v_core)*x vanishes identically where the native inner conformal
metric is curved.  In the flat exterior its longitudinal tensor equals that
of v_ref*x.  At scri Wbg=-v_core*x is a finite flat conformal Killing vector.

Using W=Wbg+Wlog+correction with correction zero at scri is an explicit
change of vector Dirichlet free data in the CURVED binary problem.  It is
not a gauge equivalence of that problem or a subtraction of an elliptic
reference residual.  The Schwarzschild physical gamma/K are unchanged.
"""
import numpy as np


class CoreZeroVectorBackground:
    """Fixed analytic radial vector jets, with exact inner/outer plateaus."""

    def __init__(self, reference):
        self.reference = reference
        self.core_dilation = float(reference.sample(reference.r0)['v'])
        if not np.isfinite(self.core_dilation):
            raise ValueError('nonfinite reference core dilation')

    def jets(self, points):
        """Return Wbg,dWbg,ddWbg; Cartesian derivative indices are last.

        No reference values are evaluated in the core: all three jets are
        exactly zero there. The CMC collar uses its known constant v_ref=0.
        Transition derivatives follow q=(4/3)*r*v_ref', not finite differences.
        """
        x = np.asarray(points, dtype=float)
        if x.shape[-1:] != (3,) or np.any(~np.isfinite(x)):
            raise ValueError('finite Cartesian (...,3) points required')
        shape = x.shape[:-1]
        flat = x.reshape(-1, 3)
        radius = np.linalg.norm(flat, axis=-1)
        if np.any(radius > 1+2e-14):
            raise ValueError('background points must lie in the closed compact ball')
        # An ulp outside the mathematical unit surface is immaterial for its
        # constant-v plateau; transition sample radii are never clipped.
        W = np.zeros_like(flat)
        dW = np.zeros((len(flat), 3, 3))
        ddW = np.zeros((len(flat), 3, 3, 3))
        outside = radius > self.reference.r0
        W[outside] = -self.core_dilation*flat[outside]
        dW[outside] = -self.core_dilation*np.eye(3)
        transition = outside & (radius < self.reference.compact_end)
        if np.any(transition):
            y, r = flat[transition], radius[transition]
            data = self.reference.sample(r)
            f = data['v']-self.core_dilation
            first = 3*data['q']/(4*r)
            second = .75*(data['dq']/r-data['q']/r**2)
            n = y/r[:, None]
            W[transition] = f[:, None]*y
            dW[transition] = f[:, None, None]*np.eye(3)+first[:, None, None]*y[:, :, None]*n[:, None, :]
            hessian = second[:, None, None, None]*y[:, :, None, None]*n[:, None, :, None]*n[:, None, None, :]
            hessian += (first/r)[:, None, None, None]*y[:, :, None, None]*(np.eye(3)-n[:, :, None]*n[:, None, :])[:, None]
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        hessian[:, i, j, k] += first*((i == j)*n[:, k]+(i == k)*n[:, j])
            ddW[transition] = hessian
        return dict(Wbg=W.reshape(shape+(3,)), dWbg=dW.reshape(shape+(3, 3)),
                    ddWbg=ddW.reshape(shape+(3, 3, 3)))


def background_vector_jets(points, reference):
    """Convenience API; repeated samplers should reuse CoreZeroVectorBackground."""
    return CoreZeroVectorBackground(reference).jets(points)
