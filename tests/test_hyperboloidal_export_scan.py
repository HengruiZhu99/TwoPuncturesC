"""An automatic-export selector must not silently use an explicit patch."""
import unittest
from types import SimpleNamespace
import numpy as np

from scan_binary import selector


class AutomaticExportSelectorTests(unittest.TestCase):
    def test_distinguishes_auto_and_both_explicit_fields(self):
        def free(points):
            n = len(points)
            return dict(h=np.broadcast_to(np.eye(3), (n,3,3)).copy(),
                hinv=np.broadcast_to(np.eye(3), (n,3,3)).copy(), dh=np.zeros((n,3,3,3)),
                ddh=np.zeros((n,3,3,3,3)), R=np.zeros(n), omega=np.ones(n),
                domega=np.zeros((n,3)), ddomega=np.zeros((n,3,3)),
                K=np.zeros(n), dK=np.zeros((n,3)), M_cov=np.zeros((n,3,3)),
                dM_cov=np.zeros((n,3,3,3)), divM=np.zeros((n,3)))
        vector = np.array([1.,2.,-1.])
        def conformal(points, patch=None):
            amplitude = {'core':1., 'shell':2., None:3.}[patch]
            n = len(points)
            return dict(phi=np.ones(n), grad_phi=np.zeros((n,3)), hess_phi=np.zeros((n,3,3)),
                W=amplitude*np.sum(points*points, axis=1)[:,None]*vector,
                grad_W=2*amplitude*vector[None,:,None]*points[:,None,:],
                hess_W=np.broadcast_to(2*amplitude*vector[:,None,None]*np.eye(3), (n,3,3,3)),
                omega=np.ones(n))
        sampler = SimpleNamespace(free_data=SimpleNamespace(sample=free), conformal=conformal)
        points = np.array([[.1,.2,.3]]*3)
        _, momentum, norm = selector(sampler, points, np.array(['core','shell','auto']))
        # Independently: div(L(a*r^2*v))=(6+2/3)*a*v.
        expected = (20/3)*np.arange(1.,4.)[:,None]*vector
        np.testing.assert_allclose(momentum, expected, rtol=2e-15, atol=2e-14)
        np.testing.assert_allclose(norm, np.linalg.norm(expected, axis=1), rtol=2e-15)


if __name__ == '__main__':
    unittest.main()
