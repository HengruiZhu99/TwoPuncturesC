"""Isolated asymptotic audit; W1 is deliberately NOT added to any provider."""
import unittest
import numpy as np

from hyperboloidal_curved_verify import longitudinal_from_jets
from hyperboloidal_puncture_log import puncture_log_jets


def leading_liu_metric(x, a):
    """Exact jets of the diagnostic metric delta+a*x_i*x_j/r."""
    r = np.linalg.norm(x, axis=-1)
    eye = np.eye(3)
    h = eye+a*x[:, :, None]*x[:, None, :]/r[:, None, None]
    dh = np.empty((len(x), 3, 3, 3))
    ddh = np.empty((len(x), 3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                dh[:, i, j, k] = a*((eye[i, k]*x[:, j]+eye[j, k]*x[:, i])/r-x[:, i]*x[:, j]*x[:, k]/r**3)
                for l in range(3):
                    ddh[:, i, j, k, l] = a*((eye[i, k]*eye[j, l]+eye[j, k]*eye[i, l])/r
                        -((eye[i, k]*x[:, j]+eye[j, k]*x[:, i])*x[:, l]
                          +(eye[i, l]*x[:, j]+eye[j, l]*x[:, i])*x[:, k]
                          +x[:, i]*x[:, j]*eye[k, l])/r**3
                        +3*x[:, i]*x[:, j]*x[:, k]*x[:, l]/r**5)
    return h, dh, ddh


def diagnostic_W1_jets(x, P, a):
    """Jets of W1=3a^2*r*log(r)*(P+n(P.n))/32, diagnostic only."""
    r = np.linalg.norm(x, axis=-1)
    n, s = x/r[:, None], x@P
    eye = np.eye(3)
    F = x*s[:, None]/r[:, None]**2
    dF = np.empty((len(x), 3, 3))
    ddF = np.empty((len(x), 3, 3, 3))
    for i in range(3):
        for j in range(3):
            dF[:, i, j] = (eye[i, j]*s+x[:, i]*P[j])/r**2-2*x[:, i]*s*x[:, j]/r**4
            for k in range(3):
                ddF[:, i, j, k] = (eye[i, j]*P[k]+eye[i, k]*P[j])/r**2
                ddF[:, i, j, k] -= 2*(eye[i, j]*s*x[:, k]+eye[i, k]*s*x[:, j]
                    +x[:, i]*P[j]*x[:, k]+x[:, i]*P[k]*x[:, j]+x[:, i]*s*eye[j, k])/r**4
                ddF[:, i, j, k] += 8*x[:, i]*s*x[:, j]*x[:, k]/r**6
    f, fp, fpp = r*np.log(r), np.log(r)+1, 1/r
    df = fp[:, None]*n
    ddf = fpp[:, None, None]*n[:, :, None]*n[:, None, :]
    ddf += (fp/r)[:, None, None]*(eye-n[:, :, None]*n[:, None, :])
    factor, angular = 3*a*a/32, P+F
    W = factor*f[:, None]*angular
    dW = factor*(df[:, None, :]*angular[:, :, None]+f[:, None, None]*dF)
    ddW = factor*(ddf[:, None, :, :]*angular[:, :, None, None]
        +df[:, None, :, None]*dF[:, :, None, :]+df[:, None, None, :]*dF[:, :, :, None]
        +f[:, None, None, None]*ddF)
    return W, dW, ddW


class PunctureRemainderTests(unittest.TestCase):
    def test_curved_Wlog_log_coefficient_from_analytic_metric(self):
        a, P = 2.3, np.array([.2, -.3, .1])
        n = np.array([[.3, -.4, .5], [-.4, .1, .7], [.6, .3, -.2]])
        n /= np.linalg.norm(n, axis=-1)[:, None]
        p = dict(center=np.zeros(3), liu_metric_linear=a, orbital_momentum_compact=P)
        expected = -a*a/2*(P-n*(n@P)[:, None])
        errors = []
        for radius in (1e-3, 1e-4, 1e-5):
            x = radius*n
            h, dh, ddh = leading_liu_metric(x, a)
            values = []
            for scale in (1., np.e):
                w = puncture_log_jets(x, (p,), log_scale=scale)
                values.append(longitudinal_from_jets(h, dh, ddh, w['W0'], w['dW0'], w['ddW0'])['div_L'])
            # The operator is linear and contains no log coefficients in h.
            # Increasing log(scale) by one extracts minus the log(r) coefficient.
            observed = -radius*(values[1]-values[0])
            errors.append(np.max(abs(observed-expected)))
        self.assertLess(errors[1], errors[0]/8, errors)
        self.assertLess(errors[2], errors[1]/8, errors)
        self.assertLess(errors[-1], 1e-4, errors)

    def test_next_particular_term_cancels_log_source_with_correct_sign(self):
        a, P = 2.3, np.array([.2, -.3, .1])
        n = np.array([[.3, -.4, .5], [-.4, .1, .7], [.6, .3, -.2]])
        n /= np.linalg.norm(n, axis=-1)[:, None]
        r = np.array([.003, .0007, .0002])
        _, _, hessian = diagnostic_W1_jets(r[:, None]*n, P, a)
        flat_operator = np.trace(hessian, axis1=-2, axis2=-1)+np.einsum('njij->ni', hessian)/3
        angular = n*(n@P)[:, None]
        leading_source = -a*a/(2*r[:, None])*np.log(r)[:, None]*(P-angular)
        nonlog_term = 11*a*a/(32*r[:, None])*(P+angular)
        np.testing.assert_allclose(flat_operator+leading_source, nonlog_term, rtol=4e-14, atol=3e-10)
        # The positive W1 sign is essential; the reversed sign retains twice
        # the leading logarithmic defect rather than cancelling it.
        self.assertGreater(np.max(abs(-flat_operator+leading_source-nonlog_term)), 1e4)

    def test_full_axis_factor_requires_inverse_radius_coefficients(self):
        b = .2
        r = np.array([1e-3, 1e-4, 1e-5, 1e-6])
        nx = .3
        x = np.column_stack((b+r*nx, r*np.sqrt(1-nx*nx), np.zeros(len(r))))
        rp = np.linalg.norm(x-np.array([b, 0, 0]), axis=-1)
        rm = np.linalg.norm(x+np.array([b, 0, 0]), axis=-1)
        xi, eta = (rp+rm)/(2*b), (rm-rp)/(2*b)
        t = (xi-1)/(xi+1)
        q2 = t*(1-eta*eta)
        Dscale = rp*rm/(2*b*b)
        # Suppress constants irrelevant to radial regularity of the m=2 term.
        target = r*np.log(r)*(1-nx*nx)
        old = target/q2
        cap1 = target/(q2/Dscale)
        self.assertGreater(abs(old[-1]/old[0]), 1000)
        np.testing.assert_allclose(cap1/np.log(r), 4*b, rtol=.008)
        # Cap2 leaves the m=2 factor unchanged and hence the inverse-radius
        # coefficient. Cap1 leaves only a logarithm, not a smooth coefficient.
        self.assertLess(abs(cap1[-1]/cap1[0]), 2.1)


if __name__ == '__main__':
    unittest.main()
