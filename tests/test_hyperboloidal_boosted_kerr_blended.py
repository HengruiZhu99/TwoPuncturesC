"""Unit tests for horizon-interior smooth boosted-Kerr free data."""
import unittest
import numpy as np

from hyperboloidal_hispid import (HiSpIDHyperboloidalFreeData, KerrHole,
                                  equal_aligned_quasicircular)


class BoostedKerrBlendedTests(unittest.TestCase):
    def _make_binary(self, profile='exp6', rb=0.0065, chi=0.0):
        holes, _ = equal_aligned_quasicircular(total_mass=1.0, separation_over_mass=6.0, chi=chi)
        return HiSpIDHyperboloidalFreeData(
            holes=holes,
            orbital_source='boosted-kerr-blended',
            boost_blend_radius=rb,
            boost_blend_profile=profile,
            companion_profile='rational4',
            scalar_seed='sum',
            background_vector='core-zero',
            outer_window=(0.45, 0.60),
            scalar_outer_window=(0.60, 0.6402906611935943),
        )

    def test_cartesian_derivative_parity_exp6_and_rational6(self):
        for profile in ('exp6', 'rational6'):
            with self.subTest(profile=profile):
                data = self._make_binary(profile=profile, rb=0.0065, chi=0.0)
                center = data.punctures[0]['center']
                # Points spanning interior blend zone, near-horizon, companion transition, and outer window
                points = np.array([
                    center + np.array([0.0035, 0.0018, -0.0011]),
                    center + np.array([0.0052, -0.0031, 0.0020]),
                    center + np.array([0.0075, 0.0040, -0.0025]),
                    center + np.array([0.020, 0.012, 0.004]),
                    np.array([0.51, 0.02, 0.01]),
                    np.array([0.62, -0.01, 0.015]),
                ])
                f = data.sample(points)
                np.testing.assert_array_equal(f['Wlog'], 0.0)
                np.testing.assert_array_equal(f['dWlog'], 0.0)
                np.testing.assert_array_equal(f['ddWlog'], 0.0)
                eps = 2e-6
                for axis in range(3):
                    dvec = np.eye(3)[axis] * eps
                    a, b, c, d = [data.sample(points + j * dvec) for j in (-2, -1, 1, 2)]
                    for name, deriv in [('h', 'dh'), ('K', 'dK'), ('M_cov', 'dM_cov'),
                                        ('M_up', 'dM_up'), ('phi0', 'dphi0')]:
                        fd = (a[name] - 8*b[name] + 8*c[name] - d[name]) / (12 * eps)
                        exact = f[deriv][..., axis]
                        err = np.max(np.abs(fd - exact) / (1.0 + np.abs(exact)))
                        self.assertLess(err, 2e-7, (profile, name, axis, err))
                    for name, deriv in [('dh', 'ddh'), ('dphi0', 'ddphi0')]:
                        fd = (a[name] - 8*b[name] + 8*c[name] - d[name]) / (12 * eps)
                        exact = f[deriv][..., axis]
                        err = np.max(np.abs(fd - exact) / (1.0 + np.abs(exact)))
                        self.assertLess(err, 2e-7, (profile, name, axis, err))
                # Tracefree M wrt final h
                tr = np.einsum('...ij,...ij->...', f['hinv'], f['M_cov'])
                self.assertLess(np.max(np.abs(tr)), 1e-10)
                # Covariant divergence matches divM
                div_rec = (np.einsum('...ijj->...i', f['dM_up'])
                           + np.einsum('...ijk,...kj->...i', f['Gamma'], f['M_up'])
                           + np.einsum('...jjk,...ik->...i', f['Gamma'], f['M_up']))
                np.testing.assert_allclose(f['divM'], div_rec, rtol=1e-10, atol=1e-8)

    def test_puncture_regularity_and_zero_blowup(self):
        # Single nonspinning boosted hole: verify O(rho^6) metric, O(rho^3) M, O(rho^2) divM & psi^6 dK
        hole = KerrHole(0.5, (3.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.27, 0.0))
        data = HiSpIDHyperboloidalFreeData(
            holes=(hole,),
            orbital_source='boosted-kerr-blended',
            boost_blend_radius=0.0065,
            boost_blend_profile='exp6',
        )
        center = data.punctures[0]['center']
        np.testing.assert_array_equal(data.punctures[0]['boost_matrix'], np.eye(3))
        n = np.array([0.3, 0.7, -0.648074069840786])
        n /= np.linalg.norm(n)
        radii = np.array([1e-3, 1e-4, 1e-5, 1e-6])
        pts = center + radii[:, None] * n
        f = data.sample(pts)
        # Metric deviation |h - I| ~ O(rho^6)
        dh_norm = np.max(np.abs(f['h'] - np.eye(3)), axis=(1, 2))
        self.assertGreater(dh_norm[0] / dh_norm[1], 5e5)
        # M_cov ~ O(rho^3)
        m_norm = np.max(np.abs(f['M_cov']), axis=(1, 2))
        self.assertGreater(m_norm[0] / m_norm[1], 5e2)
        self.assertGreater(m_norm[1] / m_norm[2], 9e2)
        self.assertLess(m_norm[-1], 1e-6)
        # divM ~ O(rho^2) and psi^6 * dK ~ O(rho^2): both vanish quadratically as rho -> 0 (NO rho^-3 blowup!)
        div_norm = np.linalg.norm(f['divM'], axis=-1)
        self.assertGreater(div_norm[1] / div_norm[2], 90.0)
        self.assertGreater(div_norm[2] / div_norm[3], 95.0)
        self.assertLess(div_norm[-1], 10.0)
        psi6_dK = (f['psi_seed']**6)[:, None] * f['dK_seed']
        p6dk_norm = np.linalg.norm(psi6_dK, axis=-1)
        self.assertGreater(p6dk_norm[1] / p6dk_norm[2], 90.0)
        self.assertGreater(p6dk_norm[2] / p6dk_norm[3], 95.0)
        self.assertLess(p6dk_norm[-1], 10.0)
        # Isotropic leading puncture psi = c*sqrt(k)/rho independent of direction
        lead = data.punctures[0]['psi_coefficient'] / radii
        rel_err = np.abs(f['psi_seed'] / lead - 1.0)
        self.assertLess(rel_err[-1], 5e-4)
        self.assertLess(rel_err[-1], rel_err[0] / 800.0)

    def test_exact_boosted_kerr_exterior_and_spd(self):
        hole = KerrHole(0.5, (3.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.005, 0.27, 0.0))
        data = HiSpIDHyperboloidalFreeData(
            holes=(hole,),
            orbital_source='boosted-kerr-blended',
            boost_blend_radius=0.0065,
            boost_blend_profile='exp6',
        )
        center = data.punctures[0]['center']
        # Exterior points (rho >= 0.015 > 2.3 * rb): exact boosted Schwarzschild to machine precision
        ext_pts = center + np.array([
            [0.015, 0.004, -0.003],
            [-0.020, 0.018, 0.009],
            [0.045, -0.025, 0.015],
        ])
        f = data.sample(ext_pts)
        exact = data.isolated(ext_pts, 0)
        for key in ('h', 'dh', 'ddh', 'M_cov', 'dM_cov', 'K_seed', 'dK_seed', 'psi_seed'):
            np.testing.assert_allclose(f[key], exact[key], rtol=1e-13, atol=1e-13, err_msg=key)
        # Check physical vacuum constraints H and M_norm on exterior points
        psi = f['psi_seed']
        cov_hess = f['ddpsi_seed'] - np.einsum('...kij,...k->...ij', f['Gamma'], f['dpsi_seed'])
        lap = np.einsum('...ij,...ij->...', f['hinv'], cov_hess)
        A2 = np.einsum('...ij,...ij->...', f['M_cov'], f['M_up'])
        H = (f['R'] - 8*lap/psi) / psi**4 + (2/3)*f['K_seed']**2 - A2 / psi**12
        M = f['divM'] - (2/3)*psi[:, None]**6 * np.einsum('...ij,...j->...i', f['hinv'], f['dK_seed'])
        M_norm = np.sqrt(np.einsum('...ij,...i,...j->...', f['h'], M, M)) / psi**8
        self.assertLess(np.max(np.abs(H)), 2e-10)
        self.assertLess(np.max(M_norm), 2e-11)
        # Verify positive-definiteness across radial sweep from 1e-5 to 0.4
        sweep_r = np.geomspace(1e-5, 0.35, 30)
        n = np.array([0.5, 0.6, 0.6244997998398398])
        sweep_pts = center + sweep_r[:, None] * n
        fs = data.sample(sweep_pts)
        eigvals = np.linalg.eigvalsh(fs['h'])
        self.assertTrue(np.all(eigvals > 0.5))


if __name__ == '__main__':
    unittest.main()
