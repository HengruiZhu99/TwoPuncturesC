"""Core-zero boundary representative without changing Schwarzschild gamma/K."""
import unittest
import numpy as np

from hyperboloidal_reference import SchwarzschildReference
from hyperboloidal_vector_background import CoreZeroVectorBackground
from hyperboloidal_curved_verify import longitudinal_from_jets


class VectorBackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = SchwarzschildReference()
        cls.background = CoreZeroVectorBackground(cls.reference)

    def test_exact_plateaus_and_finite_scri(self):
        ref, background = self.reference, self.background
        x = np.array([[0., 0., 0.], [.6, 0., 0.], [0., ref.r0, 0.],
                      [ref.compact_end, 0., 0.], [0., 0., 1.]])
        jets = background.jets(x)
        for value in jets.values():
            np.testing.assert_array_equal(value[:3], 0.)
            self.assertTrue(np.all(np.isfinite(value)))
        np.testing.assert_array_equal(jets['Wbg'][3:], -background.core_dilation*x[3:])
        np.testing.assert_array_equal(jets['dWbg'][3:], np.broadcast_to(-background.core_dilation*np.eye(3), (2, 3, 3)))
        np.testing.assert_array_equal(jets['ddWbg'][3:], 0.)

    def test_exact_flat_longitudinal_reference_tensor_and_divergence(self):
        r = np.array([.13, .6, .75, .83, .91, .953, .98, 1.])
        n = np.array([.3, -.4, .5]); n /= np.linalg.norm(n)
        x = r[:, None]*n
        # Last mathematical endpoint represented by a Cartesian axis avoids
        # a harmless norm ulp in the independent reference API.
        x[-1] = [0., 0., 1.]
        normals = x/np.linalg.norm(x, axis=-1)[:, None]
        jets = self.background.jets(x)
        g = np.broadcast_to(np.eye(3), (len(x), 3, 3))
        got = longitudinal_from_jets(g, np.zeros((len(x), 3, 3, 3)), np.zeros((len(x), 3, 3, 3, 3)),
                                     jets['Wbg'], jets['dWbg'], jets['ddWbg'])
        reference = self.reference.sample(r)
        expected = 1.5*reference['q'][:, None, None]*(normals[:, :, None]*normals[:, None, :]-np.eye(3)/3)
        divergence = (reference['dq']+3*reference['q']/r)[:, None]*normals
        np.testing.assert_allclose(got['L_up'], expected, rtol=4e-13, atol=5e-11)
        np.testing.assert_allclose(got['div_L'], divergence, rtol=3e-12, atol=3e-8)

    def test_cartesian_jet_refinement_without_finite_difference_injection(self):
        n = np.array([[.3, -.4, .5], [-.4, .2, .6], [.1, .7, -.3]])
        n /= np.linalg.norm(n, axis=-1)[:, None]
        points = np.array([.82, .907, .953])[:, None]*n
        jets = self.background.jets(points)
        errors = []
        for step in (.0002, .0001):
            dg, ddg = [], []
            for axis in range(3):
                d = np.eye(3)[axis]*step
                samples = [self.background.jets(points+j*d) for j in (-2, -1, 1, 2)]
                weights = np.array([1, -8, 8, -1])/(12*step)
                dg.append(sum(w*s['Wbg'] for w, s in zip(weights, samples)))
                ddg.append(sum(w*s['dWbg'] for w, s in zip(weights, samples)))
            errors.append((np.max(abs(np.stack(dg, axis=-1)-jets['dWbg'])),
                           np.max(abs(np.stack(ddg, axis=-1)-jets['ddWbg']))))
        self.assertLess(errors[1][0], errors[0][0]/10, errors)
        self.assertLess(errors[1][1], errors[0][1]/10, errors)

    def test_curved_inner_longitudinal_is_exactly_zero(self):
        from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
        free = HiSpIDHyperboloidalFreeData()
        points = free.punctures[0]['center']+np.array([[.003, .005, .004], [.01, -.02, .03], [.02, .03, .04]])
        f = free.sample(points)
        jets = self.background.jets(points)
        got = longitudinal_from_jets(f['h'], f['dh'], f['ddh'], jets['Wbg'], jets['dWbg'], jets['ddWbg'])
        np.testing.assert_array_equal(got['L_up'], 0.)
        np.testing.assert_array_equal(got['div_L'], 0.)
        C = self.background.core_dilation
        old = longitudinal_from_jets(f['h'], f['dh'], f['ddh'], C*points,
                np.broadcast_to(C*np.eye(3), (len(points), 3, 3)), np.zeros((len(points), 3, 3, 3)))
        self.assertGreater(np.max(abs(old['L_up'])), 1.)


if __name__ == '__main__':
    unittest.main()
