"""Unit tests for conformal-flat Bowen-York hyperboloidal free data."""
import unittest
import numpy as np

from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData, KerrHole
from hyperboloidal_parameter_control import binary_seed_data


def _exact_by_physical(X, holes, momenta):
    """Exact textbook / TP_Equations.c Bowen-York A_ij(X) in physical coords."""
    A = np.zeros((len(X), 3, 3), dtype=float)
    psi = np.ones(len(X), dtype=float)
    for h, P in zip(holes, momenta):
        dX = X - np.asarray(h.center, dtype=float)
        r2 = np.sum(dX * dX, axis=-1)
        r = np.sqrt(r2)
        r3 = r * r2
        n = dX / r[:, None]
        psi += 0.5 * h.mass / r
        P = np.asarray(P, dtype=float)
        S = np.asarray(h.spin, dtype=float)
        nP = np.sum(n * P[None, :], axis=-1)
        nS = np.cross(n, S[None, :])
        for i in range(3):
            for j in range(3):
                A[:, i, j] += (
                    1.5 / r2 * (P[i] * n[:, j] + P[j] * n[:, i]
                                - ((1.0 if i == j else 0.0) - n[:, i] * n[:, j]) * nP)
                    - 3.0 / r3 * (nS[:, i] * n[:, j] + nS[:, j] * n[:, i])
                )
    return psi, A


class BowenYorkFreeDataTests(unittest.TestCase):
    def _gw150914_config(self):
        return {
            'binary': {'total_mass': 1.0, 'separation_over_mass': 12.25, 'chi': 0.0},
            'seed_parameters': {
                'masses': [0.51363, 0.40207],
                'spins': [[0.0, 0.0, 0.09963], [0.0, 0.0, -0.08932]],
                'orbital_momenta': [[-0.00049, 0.083116, 0.0], [0.00049, -0.083116, 0.0]],
            },
        }

    def test_gw150914_algebraic_match_and_zero_divergence(self):
        cfg = self._gw150914_config()
        holes, momenta, _ = binary_seed_data(cfg)
        self.assertAlmostEqual(holes[0].center[0], 6.125, places=14)
        self.assertAlmostEqual(holes[1].center[0], -6.125, places=14)
        self.assertAlmostEqual(holes[0].mass, 0.51363, places=14)
        self.assertAlmostEqual(holes[1].mass, 0.40207, places=14)
        np.testing.assert_allclose(holes[0].spin, [0.0, 0.0, 0.09963], atol=1e-15)
        np.testing.assert_allclose(holes[1].spin, [0.0, 0.0, -0.08932], atol=1e-15)

        data = HiSpIDHyperboloidalFreeData(
            holes=holes,
            orbital_source='bowen-york',
            orbital_momenta=momenta,
            outer_window=(0.45, 0.60),
            scalar_outer_window=(0.60, 0.6402906611935943),
            scalar_seed='sum',
            background_vector='core-zero',
        )
        c0 = data.punctures[0]['center']
        c1 = data.punctures[1]['center']
        # Points inside F=1 core (r <= 0.45)
        inner_pts = np.array([
            c0 + np.array([0.008, 0.004, -0.003]),
            c1 + np.array([-0.009, 0.006, 0.005]),
            np.array([0.05, 0.12, -0.07]),
            np.array([-0.15, -0.18, 0.11]),
            np.array([0.30, -0.10, 0.08]),
        ])
        f = data.sample(inner_pts)
        # Conformal metric is exactly flat everywhere
        np.testing.assert_allclose(f['h'], np.broadcast_to(np.eye(3), f['h'].shape), atol=1e-15)
        np.testing.assert_allclose(f['dh'], 0.0, atol=1e-15)
        np.testing.assert_allclose(f['ddh'], 0.0, atol=1e-15)
        np.testing.assert_allclose(f['R'], 0.0, atol=1e-15)
        np.testing.assert_allclose(f['K_seed'], 0.0, atol=1e-15)
        np.testing.assert_array_equal(f['Wlog'], 0.0)
        np.testing.assert_array_equal(f['dWlog'], 0.0)
        np.testing.assert_array_equal(f['ddWlog'], 0.0)

        # Exact algebraic match against TP_Equations.c Bowen-York formula
        psi_phys, A_phys = _exact_by_physical(inner_pts / data.k, holes, momenta)
        np.testing.assert_allclose(f['psi_seed'] * np.sqrt(data.k), psi_phys, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(f['M_cov'] * (data.k ** 3), A_phys, rtol=1e-13, atol=1e-11)

        # Exact trace-freeness (relative to |M_cov|) and exact divergence-freeness inside F=1 core
        tr = np.einsum('...ii->...', f['M_cov'])
        m_scale = np.max(np.abs(f['M_cov']), axis=(-2, -1)) + 1.0
        self.assertLess(np.max(np.abs(tr) / m_scale), 1e-14)
        self.assertLess(np.max(np.abs(f['divM']) / m_scale[:, None]), 1e-12)

    def test_cartesian_derivative_parity_across_windows(self):
        cfg = self._gw150914_config()
        holes, momenta, _ = binary_seed_data(cfg)
        data = HiSpIDHyperboloidalFreeData(
            holes=holes,
            orbital_source='bowen-york',
            orbital_momenta=momenta,
            outer_window=(0.45, 0.60),
            scalar_outer_window=(0.60, 0.6402906611935943),
            scalar_seed='sum',
            background_vector='core-zero',
        )
        c0 = data.punctures[0]['center']
        pts = np.array([
            c0 + np.array([0.015, 0.008, -0.006]),
            np.array([0.52, 0.05, -0.03]),
            np.array([0.62, -0.02, 0.04]),
            np.array([0.85, 0.10, -0.05]),
        ])
        f = data.sample(pts)
        eps = 2e-6
        for axis in range(3):
            dvec = np.eye(3)[axis] * eps
            a, b, c, d = [data.sample(pts + j * dvec) for j in (-2, -1, 1, 2)]
            for name, deriv in [('M_cov', 'dM_cov'), ('M_up', 'dM_up'), ('phi0', 'dphi0')]:
                fd = (a[name] - 8 * b[name] + 8 * c[name] - d[name]) / (12 * eps)
                exact = f[deriv][..., axis]
                err = np.max(np.abs(fd - exact) / (1.0 + np.abs(exact)))
                self.assertLess(err, 2e-7, (name, axis, err))
            fd2 = (a['dphi0'] - 8 * b['dphi0'] + 8 * c['dphi0'] - d['dphi0']) / (12 * eps)
            exact2 = f['ddphi0'][..., axis]
            err2 = np.max(np.abs(fd2 - exact2) / (1.0 + np.abs(exact2)))
            self.assertLess(err2, 2e-7, ('ddphi0', axis, err2))
        div_rec = np.einsum('...ijj->...i', f['dM_up'])
        np.testing.assert_allclose(f['divM'], div_rec, rtol=1e-11, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
