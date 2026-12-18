"""Tests for Stage 4 general PN targeting, hole permutation, 8D spin Broyden, and eccentricity."""
import unittest
import numpy as np

from hyperboloidal_hispid import (
    _pn_hamiltonian_total,
    _pn_pr_3p5pn,
    _pn_pt_coeffs,
    equal_aligned_quasicircular,
    general_quasicircular,
    map_id_to_evolution_holes,
)
from hyperboloidal_parameter_control import (
    VectorNormSafeguardedBroyden,
    aligned_configuration,
    aligned_parameters,
    binary_seed_data,
    fit_eccentricity_correction,
    general_horizon_control_residual,
    general_spin_configuration,
    general_spin_parameters,
)


def _random_rotation(rng):
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


class GeneralTargetingTests(unittest.TestCase):
    def test_equal_aligned_limit_matches_legacy_exact(self):
        for M, d, s, rad in [(1.0, 12.0, 0.7, True), (1.0 / 3.0, 10.5, -0.4, False)]:
            old_h, old_m = equal_aligned_quasicircular(
                total_mass=M, separation_over_mass=d, chi=s, radial_inspiral=rad
            )
            new_h, new_m = general_quasicircular(
                m1=0.5 * M,
                m2=0.5 * M,
                separation_over_mass=d,
                dimensionless_spins=[[0.0, 0.0, s], [0.0, 0.0, s]],
                radial_order='quadrupole' if rad else 'zero',
            )
            self.assertAlmostEqual(new_m['tangential_momentum'], old_m['tangential_momentum'], places=15)
            self.assertAlmostEqual(new_m['radial_momentum'], old_m['radial_momentum'], places=15)
            for oh, nh in zip(old_h, new_h):
                np.testing.assert_allclose(nh.center, oh.center, atol=1e-15, rtol=0)
                np.testing.assert_allclose(nh.spin, oh.spin, atol=1e-15, rtol=0)
                np.testing.assert_allclose(nh.velocity, oh.velocity, atol=1e-15, rtol=0)

    def test_so3_covariance_and_body_exchange_symmetry(self):
        rng = np.random.default_rng(12345)
        m1, m2, d = 0.7, 0.3, 11.0
        chi = np.array([[0.25, -0.35, 0.4], [-0.15, 0.2, -0.5]])
        for rad_order in ('quadrupole', '3.5pn'):
            h0, m0 = general_quasicircular(
                m1=m1, m2=m2, separation_over_mass=d,
                dimensionless_spins=chi, radial_order=rad_order, cubic_spin_fix=True,
            )
            P0 = np.array(m0['physical_orbital_momenta'])
            R = _random_rotation(rng)
            hr, mr = general_quasicircular(
                m1=m1, m2=m2, separation_over_mass=d,
                dimensionless_spins=chi @ R.T,
                orbital_axis=R @ np.array([0.0, 0.0, 1.0]),
                radial_direction=R @ np.array([1.0, 0.0, 0.0]),
                radial_order=rad_order, cubic_spin_fix=True,
            )
            Pr = np.array(mr['physical_orbital_momenta'])
            np.testing.assert_allclose(Pr, P0 @ R.T, atol=1e-14, rtol=1e-14)
            for a in range(2):
                np.testing.assert_allclose(hr[a].center, R @ np.array(h0[a].center), atol=1e-14)
                np.testing.assert_allclose(hr[a].spin, R @ np.array(h0[a].spin), atol=1e-14)
                np.testing.assert_allclose(hr[a].velocity, R @ np.array(h0[a].velocity), atol=1e-14)

            # Body exchange: swap (m1, chi1) <-> (m2, chi2) and reverse radial direction e_r -> -e_r
            he, me = general_quasicircular(
                m1=m2, m2=m1, separation_over_mass=d,
                dimensionless_spins=chi[::-1],
                orbital_axis=(0.0, 0.0, 1.0),
                radial_direction=(-1.0, 0.0, 0.0),
                radial_order=rad_order, cubic_spin_fix=True,
            )
            Pe = np.array(me['physical_orbital_momenta'])
            np.testing.assert_allclose(Pe[0], P0[1], atol=1e-14, rtol=1e-14)
            np.testing.assert_allclose(Pe[1], P0[0], atol=1e-14, rtol=1e-14)
            np.testing.assert_allclose(he[0].center, h0[1].center, atol=1e-14)
            np.testing.assert_allclose(he[1].center, h0[0].center, atol=1e-14)

    def test_pr_3p5pn_matches_hamiltonian_in_plane_sign(self):
        # Verify the corrected in-plane spin sign in _pn_pr_3p5pn agrees with Hamilton's eq.
        # P_r_outward = -p_r_fullHam where p_r_fullHam = (dr_dt - dH/dpr) / (d2H/dpr2).
        m1, m2, d = 0.65, 0.35, 14.0
        c1 = np.array([0.4, -0.3, 0.2])
        c2 = np.array([-0.2, 0.5, -0.3])
        q = m2 / m1
        ak = _pn_pt_coeffs(q, c1, c2, cubic_spin_fix=True)
        pt = (q / (1.0 + q) ** 2) * (1.0 + sum(v / d ** (k / 2.0) for k, v in ak.items())) / np.sqrt(d)
        eps = 1e-6
        h0 = _pn_hamiltonian_total(m1, m2, c1, c2, pt, 0.0, d, cubic_spin_fix=True)
        hp = _pn_hamiltonian_total(m1, m2, c1, c2, pt, +eps, d, cubic_spin_fix=True)
        hm = _pn_hamiltonian_total(m1, m2, c1, c2, pt, -eps, d, cubic_spin_fix=True)
        dHdpr = (hp - hm) / (2.0 * eps)
        d2Hdpr2 = (hp - 2.0 * h0 + hm) / (eps * eps)
        # Isolate spin-plane sign flip contribution (chi_x, chi_y -> chi_x, -chi_y flips dHdpr).
        c1f, c2f = np.array([0.4, +0.3, 0.2]), np.array([-0.2, -0.5, -0.3])
        pr_a = _pn_pr_3p5pn(m1, m2, c1, c2, d, cubic_spin_fix=True)
        pr_b = _pn_pr_3p5pn(m1, m2, c1f, c2f, d, cubic_spin_fix=True)
        # Closed-form delta = -(p_r_inward_a - p_r_inward_b) must agree in sign and scale with +dHdpr/d2Hdpr2
        # (since dHdpr flips sign under chi_y -> -chi_y).
        closed_half_diff = 0.5 * (pr_a - pr_b)
        ham_shift = +dHdpr / d2Hdpr2
        self.assertGreater(closed_half_diff * ham_shift, 0.0)
        self.assertAlmostEqual(closed_half_diff / ham_shift, 1.0, delta=0.15)

    def test_spin_units_mutual_exclusion_and_by_curved_center_guard(self):
        with self.assertRaisesRegex(ValueError, 'at most one'):
            general_quasicircular(
                dimensionless_spins=[[0, 0, 0.1], [0, 0, 0.1]],
                spins=[[0, 0, 0.01], [0, 0, 0.01]],
            )
        with self.assertRaisesRegex(ValueError, 'at most one'):
            binary_seed_data(dict(seed_parameters=dict(
                dimensionless_spins=[[0, 0, 0.1], [0, 0, 0.1]],
                spins=[[0, 0, 0.01], [0, 0, 0.01]],
            )))
        # Custom centers mismatch rejected under by-curved
        with self.assertRaisesRegex(ValueError, 'by-curved'):
            binary_seed_data(dict(
                binary=dict(m1=0.6, m2=0.4, separation_over_mass=10.0),
                free_data=dict(orbital_source='by-curved'),
                seed_parameters=dict(centers=[[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]]),
            ))
        # Allowed under native-boost
        holes, _, _ = binary_seed_data(dict(
            binary=dict(m1=0.6, m2=0.4, separation_over_mass=10.0),
            free_data=dict(orbital_source='native-boost'),
            seed_parameters=dict(centers=[[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]]),
        ))
        self.assertEqual(holes[0].center, (5.0, 0.0, 0.0))

    def test_hole_export_permutation(self):
        holes, orbit = general_quasicircular(m1=0.7, m2=0.3, separation_over_mass=10.0)
        momenta = np.array(orbit['physical_orbital_momenta'])
        # TwoPuncturesC-hyp places hole 0 on +x, hole 1 on -x.
        self.assertGreater(holes[0].center[0], 0.0)
        self.assertLess(holes[1].center[0], 0.0)
        evo_h, evo_p, perm = map_id_to_evolution_holes(holes, momenta)
        self.assertEqual(perm, (1, 0))
        self.assertLess(evo_h[0].center[0], 0.0)
        self.assertGreater(evo_h[1].center[0], 0.0)
        np.testing.assert_array_equal(evo_p[0], momenta[1])
        np.testing.assert_array_equal(evo_p[1], momenta[0])

    def test_8d_vector_norm_broyden_convergence_and_akv_rejection(self):
        cfg = dict(binary=dict(m1=0.6, m2=0.4, separation_over_mass=10.0,
                               dimensionless_spins=[[0.5, 0.4, 0.4], [-0.2, 0.3, 0.6]]))
        x0 = general_spin_parameters(cfg, target_mass=0.5)
        cfg2 = general_spin_configuration(cfg, x0, target_mass=0.5)
        np.testing.assert_allclose(general_spin_parameters(cfg2, target_mass=0.5), x0, atol=1e-15)

        target_m = np.array([0.62, 0.38])
        target_chi = np.array([[0.65, 0.55, 0.45], [-0.3, 0.2, 0.7]])
        A = np.eye(8)
        A[2, 3] = 0.15
        A[5, 0] = -0.1
        x_star = np.r_[target_m / 0.5, target_chi.reshape(6)]

        def eval_report(x):
            f = A @ (x - x_star)
            m_meas = target_m * (1.0 + f[:2])
            chi_meas = target_chi + f[2:].reshape(2, 3)
            # Clip synthetic measurement norm only for valid report construction when testing convergence
            return dict(horizons=[
                dict(hole_index=i, found=True, complete_surface=True, status='found',
                     mass=float(m_meas[i]), spin=(chi_meas[i] * m_meas[i] ** 2).tolist(),
                     expansion_rms=1e-10)
                for i in range(2)
            ])

        # Reject AKV report
        bad_akv = eval_report(x0)
        bad_akv['spin_definition'] = 'cook-whiting-akv'
        with self.assertRaisesRegex(ValueError, 'AKV'):
            general_horizon_control_residual(bad_akv, target_m, target_chi)

        # Start near the unit sphere and ensure VectorNormSafeguardedBroyden keeps ||chi|| < 1
        x_init = np.r_[0.6 / 0.5, 0.4 / 0.5, 0.55, 0.55, 0.55, -0.25, 0.25, 0.65]
        # Synthetic direct residual allowing large proposed steps near ||chi||=1
        def fun(x):
            return A @ (x - x_star) + 0.05 * (x - x_star) ** 2

        ctrl = VectorNormSafeguardedBroyden(
            x_init, fun(x_init), np.eye(8),
            lower=np.array([0.1, 0.1, -1, -1, -1, -1, -1, -1]),
            upper=np.array([5.0, 5.0, 1, 1, 1, 1, 1, 1]),
            trust_radius=0.5,
        )
        # Proposing toward a superextremal target must remain strictly inside ||chi|| < 1
        ctrl_out = VectorNormSafeguardedBroyden(
            np.array([1.2, 0.8, 0.7, 0.6, 0.2, 0.0, 0.0, 0.5]),
            np.array([0.0, 0.0, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0]),
            np.eye(8),
            lower=np.array([0.1, 0.1, -1, -1, -1, -1, -1, -1]),
            upper=np.array([5.0, 5.0, 1, 1, 1, 1, 1, 1]),
            trust_radius=1.0,
        )
        prop_out = ctrl_out.propose()
        self.assertLess(np.linalg.norm(prop_out['parameters'][2:5]), 1.0)
        with self.assertRaisesRegex(ValueError, 'spin-norm'):
            ctrl_out.accept(np.array([1.2, 0.8, 0.8, 0.8, 0.0, 0.0, 0.0, 0.5]), np.zeros(8))

        for _ in range(40):
            if np.max(np.abs(ctrl.f)) < 1e-10:
                break
            prop = ctrl.propose()
            self.assertLess(np.linalg.norm(prop['parameters'][2:5]), 1.0)
            self.assertLess(np.linalg.norm(prop['parameters'][5:8]), 1.0)
            self.assertTrue(ctrl.accept(prop['parameters'], fun(prop['parameters'])))
        self.assertLess(np.max(np.abs(ctrl.f)), 1e-10)

    def test_eccentricity_correction_sign_reduces_newtonian_orbit(self):
        # Integrate 2D Newtonian two-body orbit with small initial radial & tangential errors
        M, mu, D0 = 1.0, 0.25, 20.0
        omega0 = np.sqrt(M / D0**3)

        def integrate_r(Pt, Pr, t_end=3.0 * 2.0 * np.pi / omega0, n_steps=6000):
            dt = t_end / n_steps
            L = D0 * Pt
            r, vr = D0, Pr / mu
            ts = np.linspace(0.0, t_end, n_steps + 1)
            rs = np.empty_like(ts)
            rs[0] = r
            def acc(rv):
                return (L / mu) ** 2 / rv**3 - M / rv**2
            for k in range(n_steps):
                k1r, k1v = vr, acc(r)
                k2r, k2v = vr + 0.5 * dt * k1v, acc(r + 0.5 * dt * k1r)
                k3r, k3v = vr + 0.5 * dt * k2v, acc(r + 0.5 * dt * k2r)
                k4r, k4v = vr + dt * k3v, acc(r + dt * k3r)
                r += dt * (k1r + 2 * k2r + 2 * k3r + k4r) / 6.0
                vr += dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6.0
                rs[k + 1] = r
            return ts, rs

        # Test arbitrary phase in the linearized regime (both dPr and dPt nonzero)
        Pt0 = mu * D0 * omega0 * (1.0 - 0.001)
        Pr0 = mu * D0 * omega0 * 0.0015
        ts, rs = integrate_r(Pt0, Pr0)
        fit0 = fit_eccentricity_correction(ts, rs, D0, omega0, mu=mu)
        self.assertGreater(fit0['eccentricity'], 1e-3)

        # Applying corrected-sign update must dramatically DROP eccentricity (not double it!)
        ts1, rs1 = integrate_r(Pt0 + fit0['delta_Pt'], Pr0 + fit0['delta_Pr'])
        fit1 = fit_eccentricity_correction(ts1, rs1, D0, omega0, mu=mu)
        self.assertLess(fit1['eccentricity'], 0.05 * fit0['eccentricity'])

        # Opposite sign must INCREASE eccentricity (confirms sign sensitivity!)
        ts_bad, rs_bad = integrate_r(Pt0 - fit0['delta_Pt'], Pr0 - fit0['delta_Pr'])
        fit_bad = fit_eccentricity_correction(ts_bad, rs_bad, D0, omega0, mu=mu)
        self.assertGreater(fit_bad['eccentricity'], 1.8 * fit0['eccentricity'])

    def test_translated_rotated_prolate_grid_and_binary_problem(self):
        from hyperboloidal_binary_solver import build_binary_problem
        from hyperboloidal_prolate import ProlatePunctureGrid

        # 1. Translated + arbitrarily rotated ProlatePunctureGrid matches Cartesian FD jets (< 1e-8)
        rng = np.random.default_rng(19)
        R = _random_rotation(rng)
        center = np.array([0.07, -0.05, 0.04])
        grid = ProlatePunctureGrid(0.18, transverse_radius=0.45, radial_points=10,
                                   polar_points=12, mmax=3, center=center, frame=R)
        coeffs = rng.normal(scale=0.1, size=grid.coefficient_shape)
        pts = center + np.array([[0.12, 0.09, -0.07], [-0.08, 0.14, 0.05]]) @ R.T
        j0 = grid.sample(coeffs, pts, derivative_order=2)
        h = 1.0e-4
        for ax in range(3):
            dp = np.zeros(3); dp[ax] = h
            jp1 = grid.sample(coeffs, pts + dp, derivative_order=1)
            jm1 = grid.sample(coeffs, pts - dp, derivative_order=1)
            jp2 = grid.sample(coeffs, pts + 2.0 * dp, derivative_order=1)
            jm2 = grid.sample(coeffs, pts - 2.0 * dp, derivative_order=1)
            fd_g = (-jp2['values'] + 8.0 * jp1['values'] - 8.0 * jm1['values'] + jm2['values']) / (12.0 * h)
            np.testing.assert_allclose(j0['gradient'][:, ax], fd_g, atol=1e-8)
            fd_h = (-jp2['gradient'] + 8.0 * jp1['gradient'] - 8.0 * jm1['gradient'] + jm2['gradient']) / (12.0 * h)
            np.testing.assert_allclose(j0['hessian'][:, :, ax], fd_h, atol=1e-7)

        # 2. Unequal-mass + rotated build_binary_problem puts foci at exact [k*c0, k*c1]
        cfg = dict(
            binary=dict(
                m1=0.3, m2=0.7, separation_over_mass=12.0,
                dimensionless_spins=[[0.1, -0.2, 0.3], [-0.1, 0.15, -0.25]],
                radial_direction=[0.0, 1.0, 0.0],
                orbital_axis=[0.0, 0.0, 1.0],
            ),
            core=dict(radial_points=8, polar_points=10, mmax=2, transverse_radius=0.50),
        )
        prob = build_binary_problem(cfg, sampling_only=True)
        holes, _, _ = binary_seed_data(cfg)
        expected_foci = np.array([np.asarray(h.center) * prob.free_data.k for h in holes])
        np.testing.assert_allclose(prob.core.foci, expected_foci, atol=1e-14)

        # 3. Extreme unequal mass whose shifted focus exceeds shell r[0] is rejected explicitly
        bad_cfg = dict(
            binary=dict(m1=0.1, m2=0.9, separation_over_mass=12.0,
                        dimensionless_spins=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            core=dict(radial_points=8, polar_points=10, mmax=2, transverse_radius=0.50),
        )
        with self.assertRaisesRegex(ValueError, 'overlap'):
            build_binary_problem(bad_cfg, sampling_only=True)

    def test_controller_preserves_custom_centers_and_updates_separation_metadata(self):
        cfg = dict(
            binary=dict(m1=0.3, m2=0.7, separation_over_mass=12.0,
                        dimensionless_spins=[[0.0, 0.0, 0.2], [0.0, 0.0, -0.3]]),
            free_data=dict(orbital_source='native-boost'),
            seed_parameters=dict(
                masses=[0.3, 0.7],
                dimensionless_spins=[[0.0, 0.0, 0.2], [0.0, 0.0, -0.3]],
                centers=[[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]],
            ),
        )
        rt_gen = general_spin_configuration(cfg, general_spin_parameters(cfg))
        holes_g, _, orbit_g = binary_seed_data(rt_gen)
        np.testing.assert_allclose([h.center for h in holes_g], [[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]], atol=1e-14)
        self.assertAlmostEqual(orbit_g['separation'], 10.0, places=13)
        self.assertAlmostEqual(orbit_g['separation_over_reference_mass'], 10.0, places=13)
        self.assertAlmostEqual(orbit_g['separation_over_seed_mass_sum'], 10.0, places=13)
        self.assertAlmostEqual(orbit_g['pn_reference_separation'], 12.0, places=13)

        rt_al = aligned_configuration(cfg, aligned_parameters(cfg))
        holes_a, _, orbit_a = binary_seed_data(rt_al)
        np.testing.assert_allclose([h.center for h in holes_a], [[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]], atol=1e-14)
        self.assertAlmostEqual(orbit_a['separation'], 10.0, places=13)

    def test_eccentricity_fit_rejects_rank_deficient_times(self):
        with self.assertRaisesRegex(ValueError, 'rank deficient|ill-conditioned'):
            fit_eccentricity_correction(np.full(6, 1.0), np.full(6, 12.0), D0=12.0, omega_r=0.1)

    def test_unequal_mass_spinning_export_round_trip_with_hole_permutation(self):
        from hyperboloidal_binary_sampler import BinaryCTTSampler
        from hyperboloidal_binary_solver import build_binary_problem
        from hyperboloidal_evolution_export import CurvedEvolutionExporter

        cfg = dict(
            binary=dict(
                m1=0.35, m2=0.65, separation_over_mass=12.0,
                dimensionless_spins=[[0.2, -0.1, 0.4], [-0.15, 0.25, -0.3]],
                radial_direction=[1.0, 0.0, 0.0],
                orbital_axis=[0.0, 0.0, 1.0],
            ),
            core=dict(radial_points=6, polar_points=8, mmax=2, transverse_radius=0.50),
        )
        prob = build_binary_problem(cfg, sampling_only=True)
        raw_holes, raw_mom, _ = binary_seed_data(cfg)
        evo_holes, evo_mom, perm = map_id_to_evolution_holes(raw_holes, raw_mom)
        self.assertEqual(perm, (1, 0))
        self.assertLess(evo_holes[0].center[0], evo_holes[1].center[0])
        self.assertAlmostEqual(evo_holes[0].mass, 0.65, places=14)
        self.assertAlmostEqual(evo_holes[1].mass, 0.35, places=14)
        np.testing.assert_allclose(evo_holes[0].spin, raw_holes[1].spin, atol=1e-14)
        np.testing.assert_allclose(evo_mom[0], raw_mom[1], atol=1e-14)

        sampler = BinaryCTTSampler(prob, np.zeros(prob.size), switch_radius=0.42)
        exp = CurvedEvolutionExporter(sampler, reference=prob.free_data.reference, gauge='precollapsed-core')
        pts = np.array([[0.30, 0.20, 0.10], [0.55, -0.25, 0.15], [0.85, 0.0, 0.2]])
        fields = exp.evolution_fields(pts)
        self.assertEqual(fields.shape, (3, 31))
        self.assertTrue(np.all(np.isfinite(fields)))
        self.assertTrue(np.all(fields[:, 0] > 0.0))
        # det(gt) == 1 check on exported metric perturbation fields[..., 1:7]
        ti, tj = np.triu_indices(3)
        gt = np.broadcast_to(np.eye(3), (3, 3, 3)).copy()
        gt[:, ti, tj] += fields[:, 1:7]
        gt[:, tj, ti] += fields[:, 1:7] - (fields[:, 1:7] * (ti == tj))
        np.testing.assert_allclose(np.linalg.det(gt), 1.0, atol=1e-13)

    def test_prolate_outer_radius_bound_rejects_scri_crossing_core(self):
        from hyperboloidal_binary_solver import BinaryCTTRepresentation, build_binary_problem
        from hyperboloidal_grid import SphericalChebyshevGrid
        from hyperboloidal_prolate import ProlatePunctureGrid

        # Uncentered open-collocation counterexample: sampled nodes stay < 1.0 while tip hits hypot(0.4, 0.92) > 1.0
        core = ProlatePunctureGrid(0.4, transverse_radius=0.92, radial_points=6, polar_points=4, mmax=2)
        expected_max = float(np.hypot(0.4, 0.92))
        self.assertGreater(expected_max, 1.0)
        self.assertAlmostEqual(core.max_outer_radius, expected_max, places=14)
        self.assertGreater(core.max_outer_radius, 1.0)
        sampled_max = float(np.max(np.linalg.norm(core.outer_xyz, axis=1)))
        self.assertLess(sampled_max, 1.0)
        exterior = SphericalChebyshevGrid(radial_bounds=[0.45, 0.97, 1.0], radial_points=4, lmax=2)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            BinaryCTTRepresentation(core, exterior, free_data=None)
        cfg = dict(
            binary=dict(m1=0.5, m2=0.5, separation_over_mass=12.0,
                        dimensionless_spins=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            core=dict(radial_points=6, polar_points=4, mmax=2, transverse_radius=0.99),
        )
        with self.assertRaisesRegex(ValueError, 'overlap'):
            build_binary_problem(cfg, sampling_only=True)

        # Translated spheroid crossing scri via center offset
        core_tr = ProlatePunctureGrid(
            0.4, transverse_radius=0.85, radial_points=6, polar_points=4, mmax=2,
            center=np.array([0.08, 0.0, 0.0]),
        )
        expected_tr_max = float(np.hypot(0.4, 0.85) + 0.08)
        self.assertGreater(expected_tr_max, 1.0)
        self.assertAlmostEqual(core_tr.max_outer_radius, expected_tr_max, places=14)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            BinaryCTTRepresentation(core_tr, exterior, free_data=None)


if __name__ == '__main__':
    unittest.main()
