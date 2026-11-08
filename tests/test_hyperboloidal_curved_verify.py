"""Independent ADM observer: curved analytic geometries and FD refinement."""
import unittest
import numpy as np

from hyperboloidal_curved_verify import cartesian_adm_constraints, metric_geometry_from_jets, longitudinal_from_jets
from hyperboloidal_puncture_log import puncture_log_jets


class CurvedObserverTests(unittest.TestCase):
    def test_conformal_curvature_exact_jets(self):
        x = np.array([[.13, -.22, .31], [-.42, .23, -.17]])
        lam = .31
        f = lam*np.sum(x*x, axis=-1)
        df = 2*lam*x
        g = np.exp(2*f)[:, None, None]*np.eye(3)
        dg = 2*g[..., None]*df[:, None, None, :]
        ddg = g[..., None, None]*(4*df[:, None, None, :, None]*df[:, None, None, None, :]+4*lam*np.eye(3))
        got = metric_geometry_from_jets(g, dg, ddg)
        expected = -8*lam*np.eye(3)+4*lam**2*(x[:, :, None]*x[:, None, :]-np.sum(x*x, axis=-1)[:, None, None]*np.eye(3))
        np.testing.assert_allclose(got['Ricci'], expected, atol=2e-15)
        np.testing.assert_allclose(got['R'], np.exp(-2*f)*(-24*lam-8*lam**2*np.sum(x*x, axis=-1)), atol=3e-15)

    def test_nondiagonal_coordinate_pullback(self):
        def sample(x):
            J = np.broadcast_to(np.eye(3), x.shape[:-1]+(3, 3)).copy()
            J[..., 0, 1] = .6*x[..., 1]
            return dict(gamma=np.einsum('...ai,...aj->...ij', J, J),
                        K_cov=np.einsum('...ai,a,...aj->...ij', J, np.array([.1, -.2, .4]), J))
        points = np.array([[.2, .3, -.4], [-.25, -.34, .21]])
        got = cartesian_adm_constraints(sample, points, .01)
        np.testing.assert_allclose(got['R'], 0., atol=3e-12)
        np.testing.assert_allclose(got['M'], 0., atol=3e-14)
        np.testing.assert_allclose(got['H'], .3**2-(.1**2+.2**2+.4**2), atol=3e-12)

    def test_fourth_order_physical_constraint_observer(self):
        lam, kappa = .31, -.27
        def sample(x):
            g = np.exp(2*lam*np.sum(x*x, axis=-1))[..., None, None]*np.eye(3)
            return dict(gamma=g, K_cov=kappa*g/3)
        points = np.array([[.23, -.34, .47], [-.31, .29, -.12]])
        r2 = np.sum(points*points, axis=-1)
        exact = np.exp(-2*lam*r2)*(-24*lam-8*lam**2*r2)+2*kappa**2/3
        errors = []
        for step in (.04, .02, .01):
            got = cartesian_adm_constraints(sample, points, step)
            errors.append(np.max(np.abs(got['H']-exact)))
            self.assertLess(np.max(np.abs(got['M'])), 3e-14)
        self.assertLess(errors[1], errors[0]/12, errors)
        self.assertLess(errors[2], errors[1]/12, errors)

    def test_native_liu_physical_constraint_refinement(self):
        from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData, physical_seed
        free = HiSpIDHyperboloidalFreeData()
        center = free.punctures[0]['center']
        points = center+np.array([[.012, .009, .008], [.02, -.01, .01], [.04, .02, -.01]])
        errors = []
        for step in (.0004, .0002, .0001):
            got = cartesian_adm_constraints(lambda x: physical_seed(free.isolated(x)), points, step)
            errors.append((np.max(np.abs(got['H'])), np.max(np.abs(got['M']))))
        for field in (0, 1):
            self.assertLess(errors[1][field], errors[0][field]/12, errors)
            self.assertLess(errors[2][field], errors[1][field]/12, errors)


class PunctureLogTests(unittest.TestCase):
    puncture = dict(center=np.array([.1, -.2, .05]), liu_metric_linear=2.3,
                    orbital_momentum_compact=np.array([.2, -.3, .1]))

    def test_analytic_jets_and_cutoff(self):
        p = self.puncture
        n = np.array([.3, -.4, .5]); n /= np.linalg.norm(n)
        points = p['center']+np.array([.003, .008, .013])[:, None]*n
        got = puncture_log_jets(points, (p,))
        errors = []
        for step in (4e-6, 2e-6):
            dg, ddg = [], []
            for axis in range(3):
                d = np.eye(3)[axis]*step
                s = [puncture_log_jets(points+j*d, (p,)) for j in (-2, -1, 1, 2)]
                weights = np.array([1, -8, 8, -1])/(12*step)
                dg.append(sum(w*v['W0'] for w, v in zip(weights, s)))
                ddg.append(sum(w*v['dW0'] for w, v in zip(weights, s)))
            errors.append((np.max(np.abs(np.stack(dg, axis=-1)-got['dW0'])),
                           np.max(np.abs(np.stack(ddg, axis=-1)-got['ddW0']))))
        self.assertLess(errors[-1][0], 1e-8, errors)
        self.assertLess(errors[-1][1], 2e-5, errors)
        np.testing.assert_array_equal(got['W0'][-1], 0.)
        np.testing.assert_array_equal(got['dW0'][-1], 0.)
        np.testing.assert_array_equal(got['ddW0'][-1], 0.)
        with self.assertRaises(ValueError):
            puncture_log_jets(p['center'], (p,))

    def test_flat_leading_operator_cancels_curved_by_source(self):
        p = self.puncture
        n = np.array([[.3, -.4, .5], [-.4, .1, -.7], [0., 0., 1.]])
        n /= np.linalg.norm(n, axis=-1)[:, None]
        radius = np.array([.001, .0007, .0003])
        jets = puncture_log_jets(p['center']+radius[:, None]*n, (p,))
        shape = len(n)
        got = longitudinal_from_jets(np.broadcast_to(np.eye(3), (shape, 3, 3)),
                np.zeros((shape, 3, 3, 3)), np.zeros((shape, 3, 3, 3, 3)),
                jets['W0'], jets['dW0'], jets['ddW0'])
        P, a = p['orbital_momentum_compact'], p['liu_metric_linear']
        source = a/4*(-P+5*n*np.einsum('ni,i->n', n, P)[:, None])/radius[:, None]**2
        np.testing.assert_allclose(got['div_L'], -source, rtol=3e-14, atol=2e-8)

    def test_native_liu_asymptotic_cancellation(self):
        from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
        free = HiSpIDHyperboloidalFreeData()
        p = free.punctures[0]
        n = np.array([.3, .4, .5]); n /= np.linalg.norm(n)
        r = np.array([2e-5, 1e-5, 5e-6, 2e-6])
        x = p['center']+r[:, None]*n
        fields, isolated = free.sample(x), free.isolated(x)
        jets = puncture_log_jets(x, free.punctures)
        got = longitudinal_from_jets(fields['h'], fields['dh'], fields['ddh'],
                                    jets['W0'], jets['dW0'], jets['ddW0'])
        # Subtract native spin divergence so its floating cancellation does
        # not contaminate the independent BY leading-source measurement.
        source = fields['divM']-isolated['divM']
        a, P = p['liu_metric_linear'], p['orbital_momentum_compact']
        leading = a/4*(-P+5*n*np.dot(n, P))
        source_error = np.linalg.norm(r[:, None]**2*source-leading, axis=-1)/np.linalg.norm(leading)
        cancel_error = np.linalg.norm(r[:, None]**2*(source+got['div_L']), axis=-1)/np.linalg.norm(leading)
        self.assertLess(source_error[-1], .006, source_error)
        self.assertLess(cancel_error[-1], .006, cancel_error)
        self.assertTrue(np.all(np.diff(source_error) < 0), source_error)
        self.assertTrue(np.all(np.diff(cancel_error) < 0), cancel_error)


if __name__ == '__main__':
    unittest.main()
