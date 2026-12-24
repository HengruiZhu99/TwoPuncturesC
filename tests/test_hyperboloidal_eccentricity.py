"""Unit, synthetic, and archived-data tests for hyperboloidal_eccentricity."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))

from hyperboloidal_eccentricity import (
    _shaikh_e_gw_from_extrema,
    analyze_bondi_waveform_eccentricity,
    estimate_bondi_news_eccentricity,
    estimate_eccentricity_ensemble,
    fit_omega_dot_varpro,
    pn_radial_frequency,
    preprocess_hyperboloidal_omega,
    reconstruct_orbital_series,
    varpro_solve,
)
from hyperboloidal_evolution_diagnostics import load_bondi_news, load_trajectory_csv


def _make_synthetic_traj(
    *,
    t_end: float = 950.0,
    dt: float = 1.0,
    om0: float = 0.022,
    e_true: float = 0.014,
    w_r: float = 0.017,
    phi0: float = -1.2,
    cav_amp_om: float = 0.0005,
    cav_period: float = 40.0,
    ss_amp_om: float = 0.0,
    noise_om: float = 0.0,
    k_scale: float = 0.033,
    rng_seed: int = 7,
) -> dict:
    rng = np.random.default_rng(rng_seed)
    t = np.arange(0.0, t_end + 1.0e-9, dt)
    # Secular inspiral: Omega_sec(t) = A_sec * (Tc - t)^(-3/8)
    tc = 6500.0
    a_sec = om0 * (tc ** (3.0 / 8.0))
    om_sec = a_sec * np.power(tc - t, -3.0 / 8.0)
    # Eccentric omega: om_ecc = 2*e*om0*sin(w_r*t + phi0)
    # -> d(om_ecc)/dt = 2*e*om0*w_r*cos(w_r*t + phi0) = C_c cos + C_s sin
    om = om_sec + 2.0 * e_true * om0 * np.sin(w_r * t + phi0)
    if cav_amp_om > 0.0:
        w_cav = 2.0 * math.pi / cav_period
        om = om + cav_amp_om * np.exp(-t / 500.0) * np.sin(w_cav * t + 0.4)
        # Also add a secondary 20 M cavity harmonic
        om = om + 0.25 * cav_amp_om * np.exp(-t / 400.0) * np.sin(2.0 * w_cav * t - 0.3)
    if ss_amp_om > 0.0:
        om = om + ss_amp_om * np.sin(2.0 * om0 * t + 0.7)
    if noise_om > 0.0:
        om = om + rng.normal(0.0, noise_om, size=t.size)
    # Initial ramp mimicking zero-shift settling over first 30 M
    om = om * (1.0 - 0.7 * np.exp(-t / 8.0))

    phi = np.zeros_like(t)
    phi[1:] = np.cumsum(0.5 * (om[:-1] + om[1:]) * np.diff(t))
    d_phys = 12.25 * np.power(np.maximum(om_sec, 1e-4) / om0, -2.0 / 3.0)
    d_comp = k_scale * d_phys
    x1 = 0.5 * np.column_stack([d_comp * np.cos(phi), d_comp * np.sin(phi), np.zeros_like(t)])
    x0 = -x1
    return {
        't': t, 'x0': x0, 'x1': x1,
        'D_compact': d_comp, 'D_phys': d_phys,
        'k_eff': k_scale,
    }


class EccentricityEstimatorTests(unittest.TestCase):
    def test_golub_pereyra_jacobian_matches_finite_difference(self):
        rng = np.random.default_rng(123)
        t = np.linspace(100.0, 800.0, 250)
        t_m = 0.5 * (t[0] + t[-1])
        dt_m = t - t_m
        tc_true, w_true, wd_true = 4500.0, 0.0172, 2.0e-7
        y = (
            0.3 * np.power(tc_true - t, -11.0 / 8.0)
            + 5e-6 * np.cos(w_true * dt_m + 0.5 * wd_true * dt_m ** 2)
            - 8e-6 * np.sin(w_true * dt_m + 0.5 * wd_true * dt_m ** 2)
            + rng.normal(0.0, 1e-7, size=t.size)
        )
        tc_s, w_s, wd_s = 3000.0, 0.02, 1e-6

        def basis_fn(q):
            tc = t[-1] + q[0] * tc_s
            w = q[1] * w_s
            wd = q[2] * wd_s
            tau_c = tc - t
            b11 = np.power(tau_c, -11.0 / 8.0)
            db11 = (-11.0 / 8.0) * np.power(tau_c, -19.0 / 8.0) * tc_s
            th = w * dt_m + 0.5 * wd * dt_m ** 2
            ct, st = np.cos(th), np.sin(th)
            phi = np.column_stack([b11, ct, st])
            d_tc = np.column_stack([db11, np.zeros_like(t), np.zeros_like(t)])
            d_w = np.column_stack([np.zeros_like(t), -st * dt_m * w_s, ct * dt_m * w_s])
            d_wd = np.column_stack([np.zeros_like(t), -st * 0.5 * dt_m ** 2 * wd_s, ct * 0.5 * dt_m ** 2 * wd_s])
            return phi, [d_tc, d_w, d_wd]

        # Test Jacobian directly by checking 1-step FD against analytic J_vp at an off-optimum point.
        q_test = np.array([1.1, 0.88, 0.3])
        weights = np.linspace(0.5, 1.5, t.size)
        sw = np.sqrt(weights)

        def eval_res(q):
            phi, _ = basis_fn(q)
            pw = sw[:, None] * phi
            beta, *_ = np.linalg.lstsq(pw, sw * y, rcond=None)
            return pw @ beta - sw * y

        def eval_jac(q):
            phi, dphis = basis_fn(q)
            pw = sw[:, None] * phi
            cn = np.linalg.norm(pw, axis=0)
            u, s, vt = np.linalg.svd(pw / cn[None, :], full_matrices=False)
            c_hat = vt.T @ ((u.T @ (sw * y)) / s)
            beta = c_hat / cn
            resid = pw @ beta - sw * y
            J = np.empty((t.size, 3))
            for k, dp in enumerate(dphis):
                dpw = sw[:, None] * dp
                db = dpw @ beta
                t1 = db - u @ (u.T @ db)
                t2 = u @ ((vt @ ((dpw.T @ resid) / cn)) / s)
                J[:, k] = t1 - t2
            return J

        J_ana = eval_jac(q_test)
        eps = 1.0e-6
        J_fd = np.empty_like(J_ana)
        for k in range(3):
            dq = np.zeros(3)
            dq[k] = eps
            J_fd[:, k] = (eval_res(q_test + dq) - eval_res(q_test - dq)) / (2.0 * eps)
        rel_err = np.linalg.norm(J_ana - J_fd) / np.linalg.norm(J_fd)
        self.assertLess(rel_err, 1.0e-6)

        # Also verify solver recovers true parameters accurately
        sol = varpro_solve(t, y, basis_fn, q_test, ([0.2, 0.5, 0.0], [5.0, 1.5, 2.0]), weights=weights)
        self.assertTrue(sol['success'])
        self.assertAlmostEqual(sol['q'][1] * w_s, w_true, delta=2.0e-4)

    def test_hyperboloidal_cavity_rejection_and_scale_invariance(self):
        # Huge T=40M + T=20M lapse-cavity contamination + spin-spin 2*Omega line
        traj1 = _make_synthetic_traj(
            e_true=0.014, w_r=0.017, phi0=-1.2,
            cav_amp_om=0.0008, cav_period=40.0, ss_amp_om=0.00015, k_scale=0.033,
        )
        traj2 = _make_synthetic_traj(
            e_true=0.014, w_r=0.017, phi0=-1.2,
            cav_amp_om=0.0008, cav_period=40.0, ss_amp_om=0.00015, k_scale=0.071,
        )
        est1 = estimate_eccentricity_ensemble(traj1, M=1.0, eta=0.2475, t_min=120.0, trim_right_M=60.0)
        est2 = estimate_eccentricity_ensemble(traj2, M=1.0, eta=0.2475, t_min=120.0, trim_right_M=60.0)
        self.assertEqual(est1['status'], 'ok')
        p1, p2 = est1['primary'], est2['primary']
        # Cavity amplitude must be strongly suppressed by filter-Omega-first
        self.assertLess(est1['preprocessing']['gain_at_cavity_40M'], 1.0e-4)
        self.assertLess(est1['preprocessing']['domega_filt_detrend_rms'], 0.2 * est1['preprocessing']['domega_raw_detrend_rms'])
        # Recover (e, w_r, phi_ref) to < 3%
        self.assertAlmostEqual(p1['e_omega'], 0.014, delta=5.0e-4)
        self.assertAlmostEqual(p1['omega_r'], 0.017, delta=5.0e-4)
        # Note phi_ref convention: om_ecc = 2*e*om0*sin(w*t + phi0) -> d(om)/dt = C*cos(w*t + phi0)
        # -> C_c = C*cos(phi0), C_s = -C*sin(phi0) -> atan2(-C_s, C_c) = phi0
        self.assertAlmostEqual(p1['phi_ref'], -1.2, delta=0.12)
        # Scale invariance under compactification k
        self.assertAlmostEqual(p1['e_omega'], p2['e_omega'], places=10)
        self.assertAlmostEqual(p1['omega_r'], p2['omega_r'], places=10)

    def test_prefix_truncation_and_noise_floor(self):
        traj_full = _make_synthetic_traj(t_end=1200.0, e_true=0.014, w_r=0.017, phi0=-1.1, cav_amp_om=0.0004)
        e_800 = estimate_eccentricity_ensemble(traj_full, M=1.0, eta=0.2475, t_min=120.0, t_prefix_end=800.0)
        e_1200 = estimate_eccentricity_ensemble(traj_full, M=1.0, eta=0.2475, t_min=120.0, t_prefix_end=1200.0)
        self.assertAlmostEqual(e_800['primary']['e_omega'], 0.014, delta=8.0e-4)
        self.assertAlmostEqual(e_800['primary']['e_omega'], e_1200['primary']['e_omega'], delta=8.0e-4)

        # Pure white noise (zero eccentricity) must report measurement_floor, not a bogus confident fit
        traj_noise = _make_synthetic_traj(t_end=900.0, e_true=0.0, cav_amp_om=0.0, noise_om=2.0e-4)
        est_n = estimate_eccentricity_ensemble(traj_noise, M=1.0, eta=0.2475, t_min=120.0)
        self.assertIn(est_n['status'], ('measurement_floor', 'gauge_contamination'))

    def test_synthetic_bondi_e_gw_recovery(self):
        # Exact analytical Shaikh check (Eq. 7-8 of arXiv:2302.11257):
        # e_omega_22 -> (3/4) e_t at small e, so sqrt(om_p/om_a) = (1 + 0.75*e)/(1 - 0.75*e).
        e_in = 0.02
        om_p = 0.04 * (1.0 + 0.75 * e_in) ** 2
        om_a = 0.04 * (1.0 - 0.75 * e_in) ** 2
        e_out = _shaikh_e_gw_from_extrema(om_p, om_a)
        self.assertAlmostEqual(e_out, 0.02, delta=1.5e-3)

        u = np.linspace(0.0, 950.0, 1901)
        om0, wr = 0.022, 0.017
        phi_orb = om0 * u - (2.0 * 0.015 * om0 / wr) * np.cos(wr * u)
        h22 = 0.2 * np.exp(-2j * phi_orb)
        n22 = -2j * om0 * h22
        bdata = {'u_B': u, 'news_modes': {(2, 2): n22}, 'strain_modes': {(2, 2): h22}}
        res = analyze_bondi_waveform_eccentricity(bdata, u_min=100.0, u_max=900.0)
        self.assertTrue(res['available'])
        self.assertAlmostEqual(res['omega_r_news'], wr, delta=8.0e-4)
        self.assertIsNotNone(res['e_gw_strain'])
        self.assertAlmostEqual(res['e_gw_strain'], 0.015, delta=3.0e-3)

    def test_archived_four_orbit_gw150914_regression(self):
        traj_path = ROOT.parent / 'foz4_plots' / 'data' / 'gw150914_paper' / 'runs_v4_prod_c2_pre_v7' / 'mid' / 'traj.csv'
        bondi_path = ROOT.parent / 'foz4_plots' / 'data' / 'gw150914_paper' / 'bondi_mid_1104' / 'bondi_news.csv'
        if not traj_path.is_file():
            self.skipTest(f'archived trajectory not present: {traj_path}')
        traj = load_trajectory_csv(traj_path)
        bondi = load_bondi_news(bondi_path) if bondi_path.is_file() else None
        est = estimate_eccentricity_ensemble(
            traj, M=1.0, eta=0.2475, t_min=200.0, trim_right_M=60.0, bondi_data=bondi,
        )
        self.assertEqual(est['status'], 'ok')
        self.assertAlmostEqual(est['primary']['e_omega'], 0.014, delta=3.0e-3)
        self.assertAlmostEqual(est['primary']['omega_r'], 0.0172, delta=1.5e-3)
        if bondi is not None and est['bondi'] is not None and est['bondi']['available']:
            self.assertAlmostEqual(est['bondi']['omega_r_news'], est['primary']['omega_r'], delta=3.0e-3)
            self.assertIsNotNone(est['bondi']['e_gw_news'])
            self.assertGreaterEqual(est['bondi']['e_gw_news'], 0.010)
            self.assertLessEqual(est['bondi']['e_gw_news'], 0.015)
            self.assertIsNotNone(est['bondi']['e_gw_strain_detrended'])

    def test_bondi_news_lag_calibration_and_fixed_basis(self):
        # Synthetic delayed Bondi news (lag = 25 M) with 40 M echo/cavity line.
        traj = _make_synthetic_traj(t_end=1050.0, dt=1.0, om0=0.022, e_true=0.014, w_r=0.017, phi0=-1.1, cav_amp_om=0.0003)
        lag_true = 25.0
        u = np.arange(0.0, 1050.0, 0.5)
        t_ret = u - lag_true
        om0, wr, e_true, phi0 = 0.022, 0.017, 0.014, -1.1
        phi_orb = om0 * t_ret - (2.0 * e_true * om0 / wr) * np.cos(wr * t_ret + phi0) + (0.0001 / (2 * math.pi / 40.0)) * np.sin(2 * math.pi * t_ret / 40.0)
        n22 = -2j * om0 * 0.2 * np.exp(-2j * phi_orb)
        h22 = 0.2 * np.exp(-2j * phi_orb) + (0.08 + 0.03j) + (1e-5 - 2e-5j) * u
        bdata = {'u_B': u, 'news_modes': {(2, 2): n22}, 'strain_modes': {(2, 2): h22}}

        wf = analyze_bondi_waveform_eccentricity(bdata, u_min=140.0, u_max=990.0)
        self.assertTrue(wf['available'])
        self.assertIsNotNone(wf['e_gw_news'])
        self.assertAlmostEqual(wf['e_gw_news'], e_true, delta=3.0e-3)
        self.assertIsNotNone(wf['e_gw_strain_detrended'])

        est_b = estimate_bondi_news_eccentricity(bdata, traj=traj, M=1.0, eta=0.2475, t_prefix_end=1000.0)
        self.assertEqual(est_b['status'], 'ok')
        self.assertAlmostEqual(est_b['lag_diagnostics']['lag_M'], lag_true, delta=3.0)
        self.assertGreaterEqual(est_b['lag_diagnostics']['xcorr_peak'], 0.95)
        self.assertAlmostEqual(est_b['primary']['e_omega'], e_true, delta=2.0e-3)

        # Fixed-basis refit determinism
        spec = est_b['basis_spec']
        refit1 = estimate_bondi_news_eccentricity(bdata, traj=traj, M=1.0, eta=0.2475, basis_spec=spec)
        refit2 = estimate_bondi_news_eccentricity(bdata, traj=traj, M=1.0, eta=0.2475, basis_spec=spec)
        self.assertAlmostEqual(refit1['primary']['e_omega'], refit2['primary']['e_omega'], places=12)
        self.assertAlmostEqual(refit1['primary']['phi_ref'], refit2['primary']['phi_ref'], places=12)

        # Archived GW150914 MID check (when present locally)
        traj_path = ROOT.parent / 'foz4_plots' / 'data' / 'gw150914_paper' / 'runs_v4_prod_c2_pre_v7' / 'mid' / 'traj.csv'
        bondi_path = ROOT.parent / 'foz4_plots' / 'data' / 'gw150914_paper' / 'bondi_mid_1104' / 'bondi_news.csv'
        if traj_path.is_file() and bondi_path.is_file():
            tr_m = load_trajectory_csv(traj_path)
            bn_m = load_bondi_news(bondi_path)
            est_om = estimate_eccentricity_ensemble(tr_m, M=1.0, eta=0.2475, t_min=180.0, t_max=1000.0, t_prefix_end=1100.0, t_ref=590.0)
            est_bm = estimate_bondi_news_eccentricity(bn_m, traj=tr_m, M=1.0, eta=0.2475, t_prefix_end=1100.0, t_ref=590.0)
            self.assertEqual(est_bm['status'], 'ok')
            # Clock/lag fixed point is 32.5 M; the midpoint phase check below fails at 25 M (-5.6 deg).
            self.assertTrue(est_bm['lag_diagnostics']['lag_converged'])
            self.assertAlmostEqual(est_bm['lag_diagnostics']['lag_M'], 32.0, delta=4.0)
            self.assertGreaterEqual(est_bm['lag_diagnostics']['xcorr_peak'], 0.95)
            # Midpoint phase comparison eliminates wr lever-arm drift over 600 M
            po = est_om['primary']
            pb = est_bm['primary']
            dphi = ((pb['phi_ref'] - po['phi_ref'] + math.pi) % (2.0 * math.pi)) - math.pi
            self.assertLess(abs(math.degrees(dphi)), 5.0)

    def test_bondi_nonunit_clock_rate_dc_offset_and_chirp_back_rotation(self):
        # Realistic chirping BBH (M=1, eta=0.2475) with secular inspiral, 1PN periastron advance,
        # non-unit Bondi clock u_B = 0.990 * t_orb + 26.0, 1.5% complex DC offset on N22,
        # early junk transient (< 180 M), and 40 M cavity line.
        M, eta = 1.0, 0.2475
        om0, e_true, phi0 = 0.022, 0.014, -1.04
        c_true, b_true = 0.990, 26.0
        t_end = 1100.0
        t = np.arange(0.0, t_end + 1.0e-9, 1.0)
        tc = 6500.0
        a_sec = om0 * (tc ** (3.0 / 8.0))
        om_sec = a_sec * np.power(tc - t, -3.0 / 8.0)
        w_r_inst = om_sec * (1.0 - 3.0 * np.power(M * om_sec, 2.0 / 3.0))
        theta_r = np.zeros_like(t)
        theta_r[1:] = np.cumsum(0.5 * (w_r_inst[:-1] + w_r_inst[1:]) * np.diff(t))
        om_ecc = 2.0 * e_true * om_sec * np.sin(theta_r + phi0)
        om_cav = 0.0003 * np.exp(-t / 500.0) * np.sin(2.0 * math.pi * t / 40.0 + 0.4)
        om_traj = om_sec + om_ecc + om_cav
        phi_traj = np.zeros_like(t)
        phi_traj[1:] = np.cumsum(0.5 * (om_traj[:-1] + om_traj[1:]) * np.diff(t))
        d_phys = 12.25 * np.power(om_sec / om0, -2.0 / 3.0)
        k_scale = 0.033
        d_comp = k_scale * d_phys
        x1 = 0.5 * np.column_stack([d_comp * np.cos(phi_traj), d_comp * np.sin(phi_traj), np.zeros_like(t)])
        traj = {'t': t, 'x0': -x1, 'x1': x1, 'D_compact': d_comp, 'D_phys': d_phys, 'k_eff': k_scale}

        # Bondi grid u_B with non-unit clock u_B = c_true * t_orb + b_true.
        u = np.arange(0.0, t_end + 1.0e-9, 0.5)
        t_ret = (u - b_true) / c_true
        om_sec_u = a_sec * np.power(np.maximum(tc - t_ret, 100.0), -3.0 / 8.0)
        w_r_u = om_sec_u * (1.0 - 3.0 * np.power(M * om_sec_u, 2.0 / 3.0))
        theta_r_u = np.interp(t_ret, t, theta_r)
        phi_sec_u = np.interp(t_ret, t, np.cumsum(np.concatenate([[0.0], 0.5 * (om_sec[:-1] + om_sec[1:]) * np.diff(t)])))
        # Exact integrated eccentric phase: int 2 e om_sec sin(theta_r + phi0) dt = -2 e (om_sec / w_r) cos(theta_r + phi0)
        phi_gw_orb = phi_sec_u - (2.0 * e_true * om_sec_u / w_r_u) * np.cos(theta_r_u + phi0)
        # Mild early Bondi junk transient centered before u_pre_start=140 M + small 40 M ripple.
        phi_junk = 0.04 * np.exp(-((u - 90.0) / 20.0) ** 2)
        phi_cav_u = (0.0001 / (2.0 * math.pi / 40.0)) * np.exp(-u / 500.0) * np.sin(2.0 * math.pi * u / 40.0)
        amp_n = 0.0055 * np.power(om_sec_u / om0, 1.0)
        n22_clean = amp_n * np.exp(-2j * (phi_gw_orb + phi_junk + phi_cav_u))
        dc_offset = 0.015 * 0.0055 * np.exp(0.7j)
        n22_dirty = n22_clean + dc_offset
        bdata = {'u_B': u, 'news_modes': {(2, 2): n22_dirty}, 'strain_modes': {(2, 2): 0.2 * np.exp(-2j * phi_gw_orb)}}

        est_t = estimate_eccentricity_ensemble(traj, M=M, eta=eta, t_min=160.0, t_prefix_end=t_end, t_ref=0.0, window_scan=False)
        est_b = estimate_bondi_news_eccentricity(bdata, traj=traj, M=M, eta=eta, t_prefix_end=t_end, t_ref=0.0, window_scan=False)
        self.assertEqual(est_b['status'], 'ok')
        ld = est_b['lag_diagnostics']
        self.assertAlmostEqual(ld['clock_rate'], c_true, delta=2.0e-3)
        self.assertAlmostEqual(ld['lag_M'], b_true / c_true, delta=3.0)
        self.assertGreater(est_b['primary']['omega_dot'], 0.0)
        self.assertAlmostEqual(est_b['primary']['e_omega'], e_true, delta=2.0e-3)
        dphi_fixed = math.degrees(((est_b['primary']['phi_ref'] - est_t['primary']['phi_ref'] + math.pi) % (2.0 * math.pi)) - math.pi)
        self.assertLess(abs(dphi_fixed), 8.0)

        # Verify unpatched-style settings (c=1.0, dc=False, free chirp from u_pre+40) suffer much larger drift.
        est_bad = estimate_bondi_news_eccentricity(
            bdata, traj=traj, M=M, eta=eta, t_prefix_end=t_end, t_ref=0.0,
            clock_rate=1.0, remove_dc_offset=False, left_trim_M=40.0, window_scan=False,
        )
        dphi_bad = math.degrees(((est_bad['primary']['phi_ref'] - est_t['primary']['phi_ref'] + math.pi) % (2.0 * math.pi)) - math.pi)
        self.assertLess(abs(dphi_fixed), abs(dphi_bad))

        # Fixed-basis refit determinism.
        spec = est_b['basis_spec']
        r1 = estimate_bondi_news_eccentricity(bdata, traj=traj, M=M, eta=eta, basis_spec=spec)
        r2 = estimate_bondi_news_eccentricity(bdata, traj=traj, M=M, eta=eta, basis_spec=spec)
        self.assertAlmostEqual(r1['primary']['e_omega'], r2['primary']['e_omega'], places=12)
        self.assertAlmostEqual(r1['primary']['phi_ref'], r2['primary']['phi_ref'], places=12)

        # Shaikh e_gw_news invariance in Bondi time u_B (independent of clock_rate override).
        est_b_c1 = estimate_bondi_news_eccentricity(
            bdata, traj=traj, M=M, eta=eta, t_prefix_end=t_end, t_ref=0.0,
            clock_rate=1.0, window_scan=False,
        )
        self.assertIsNotNone(est_b['shaikh_e_gw_news'])
        self.assertIsNotNone(est_b_c1['shaikh_e_gw_news'])
        self.assertAlmostEqual(est_b['shaikh_e_gw_news'], est_b_c1['shaikh_e_gw_news'], delta=1.5e-3)

    def test_bondi_low_eccentricity_large_dc_offset_and_l2_lag(self):
        # Mimics GW150914 trial_001_iter1: low e=0.0035, c_true=0.993, lag_true=29.0 M,
        # 17% static complex DC offset + 0.8% slowly drifting near-DC offset on N22, t_end=850 M.
        M, eta = 1.0, 0.2475
        om0, e_true, phi0 = 0.022, 0.0035, -0.85
        c_true, lag_true = 0.993, 29.0
        b_true = c_true * lag_true
        t_end = 850.0
        t = np.arange(0.0, t_end + 1.0e-9, 1.0)
        tc = 6500.0
        a_sec = om0 * (tc ** (3.0 / 8.0))
        om_sec = a_sec * np.power(tc - t, -3.0 / 8.0)
        w_r_inst = om_sec * (1.0 - 3.0 * np.power(M * om_sec, 2.0 / 3.0))
        theta_r = np.zeros_like(t)
        theta_r[1:] = np.cumsum(0.5 * (w_r_inst[:-1] + w_r_inst[1:]) * np.diff(t))
        om_ecc = 2.0 * e_true * om_sec * np.sin(theta_r + phi0)
        om_cav = 0.0002 * np.exp(-t / 500.0) * np.sin(2.0 * math.pi * t / 40.0 + 0.4)
        om_traj = om_sec + om_ecc + om_cav
        phi_traj = np.zeros_like(t)
        phi_traj[1:] = np.cumsum(0.5 * (om_traj[:-1] + om_traj[1:]) * np.diff(t))
        d_phys = 12.25 * np.power(om_sec / om0, -2.0 / 3.0)
        k_scale = 0.033
        d_comp = k_scale * d_phys
        x1 = 0.5 * np.column_stack([d_comp * np.cos(phi_traj), d_comp * np.sin(phi_traj), np.zeros_like(t)])
        traj = {'t': t, 'x0': -x1, 'x1': x1, 'D_compact': d_comp, 'D_phys': d_phys, 'k_eff': k_scale}

        u = np.arange(0.0, t_end + 1.0e-9, 0.5)
        t_ret = (u - b_true) / c_true
        om_sec_u = a_sec * np.power(np.maximum(tc - t_ret, 100.0), -3.0 / 8.0)
        w_r_u = om_sec_u * (1.0 - 3.0 * np.power(M * om_sec_u, 2.0 / 3.0))
        theta_r_u = np.interp(t_ret, t, theta_r)
        phi_sec_u = np.interp(t_ret, t, np.cumsum(np.concatenate([[0.0], 0.5 * (om_sec[:-1] + om_sec[1:]) * np.diff(t)])))
        phi_gw_orb = phi_sec_u - (2.0 * e_true * om_sec_u / w_r_u) * np.cos(theta_r_u + phi0)
        phi_junk = 0.03 * np.exp(-((u - 95.0) / 20.0) ** 2)
        amp_n = 0.0055 * (om_sec_u / om0)
        n22_clean = amp_n * np.exp(-2j * (phi_gw_orb + phi_junk))
        dc_static = 0.17 * 0.0055 * np.exp(0.1j)
        dc_drift = 0.008 * 0.0055 * ((u - 450.0) / 400.0) * np.exp(-0.5j)
        n22_dirty = n22_clean + dc_static + dc_drift
        bdata = {'u_B': u, 'news_modes': {(2, 2): n22_dirty}, 'strain_modes': {(2, 2): 0.2 * np.exp(-2j * phi_gw_orb)}}

        est_t = estimate_eccentricity_ensemble(traj, M=M, eta=eta, t_min=160.0, t_prefix_end=t_end, t_ref=0.0, window_scan=False)
        # This toy signal has a 1PN periastron ratio, 2% above 3.5PN, and e is too low for the trajectory
        # to calibrate the omega_r anchor. Supply the scale a campaign would have locked at high e.
        toy_scale = float(w_r_inst[425]) / pn_radial_frequency(float(om_sec[425]), M=M, eta=eta)[0]
        est_b = estimate_bondi_news_eccentricity(
            bdata, traj=traj, M=M, eta=eta, t_prefix_end=t_end, t_ref=0.0, window_scan=False,
            omega_r_anchor_scale=toy_scale,
        )
        self.assertEqual(est_b['status'], 'ok')
        ld = est_b['lag_diagnostics']
        self.assertAlmostEqual(ld['clock_rate'], c_true, delta=2.0e-3)
        self.assertEqual(ld['lag_source'], 'l2_omega_filt')
        self.assertAlmostEqual(ld['lag_M'], lag_true, delta=3.0)
        self.assertAlmostEqual(est_b['primary']['e_omega'], e_true, delta=1.0e-3)
        self.assertLess(est_b['primary']['res_over_amp'], 0.35)
        dphi = math.degrees(((est_b['primary']['phi_ref'] - est_t['primary']['phi_ref'] + math.pi) % (2.0 * math.pi)) - math.pi)
        self.assertLess(abs(dphi), 10.0)

    @staticmethod
    def _np11_like_signal(*, e_true, phi0, t_end=750.0, lag=32.0, c_clock=0.993, dc_rel=0.125, line_om=0.0, line_phase=0.0):
        """Trajectory and news with the systematics seen in np = 11 SXS:BBH:0305 output.

        The news carries a static complex DC offset and a grid-locked phase modulation at the
        orbital frequency (fractional amplitude ``line_om`` in ``omega_N``).
        """
        M, eta, om0, tc = 1.0, 0.2475, 0.0238, 4500.0
        tt = np.arange(-60.0, t_end + 1.0e-9, 0.5)
        om_sec = om0 * np.power(1.0 - tt / tc, -3.0 / 8.0)
        om_nodes = np.linspace(om_sec[0], om_sec[-1], 9)
        wr = np.interp(om_sec, om_nodes, [pn_radial_frequency(w, M=M, eta=eta)[0] for w in om_nodes])

        def cumint(y):
            out = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(tt))])
            return out - np.interp(0.0, tt, out)

        om = om_sec * (1.0 + 2.0 * e_true * np.sin(cumint(wr) + phi0))
        phi = cumint(om)
        t = np.arange(0.0, t_end + 1.0e-9, 1.0)
        ph_t = np.interp(t, tt, phi)
        r = 0.19 * np.column_stack([np.cos(ph_t), np.sin(ph_t), np.zeros_like(t)])
        traj = {'t': t, 'x0': -r, 'x1': r, 'D_phys': np.full_like(t, 11.5), 'D_compact': np.full_like(t, 0.38), 'k_eff': 0.033}
        u = np.arange(0.0, c_clock * t_end, 0.5)
        ph_u = np.interp(u / c_clock - lag, tt, phi)
        n22 = 6.5e-3 * np.exp(-2j * (ph_u + line_om * np.sin(ph_u + line_phase))) + dc_rel * 6.5e-3 * np.exp(0.18j)
        bdata = {'u_B': u, 'news_modes': {(2, 2): n22}, 'strain_modes': {(2, 2): n22}}
        wr_of_t = lambda x: float(np.interp(x, tt, wr))
        return bdata, traj, wr_of_t, {'M': M, 'eta': eta}

    def test_anchored_omega_r_keeps_phase_side_under_static_dc_bias(self):
        # phi_ref sits 8 deg from the -90 deg crossing where dP_r changes sign.
        phi0 = math.radians(-82.0)
        # DC bias alone, then with a grid-locked Omega line of the observed size at two phases.
        for line in ({}, {'line_om': 3.0e-3, 'line_phase': 0.785}, {'line_om': 3.0e-3, 'line_phase': 3.14}):
            with self.subTest(**line):
                bdata, traj, wr_of_t, kw = self._np11_like_signal(e_true=0.0115, phi0=phi0, **line)
                free = estimate_bondi_news_eccentricity(bdata, traj=traj, omega_r_anchor='free', window_scan=False, **kw)
                self.assertGreater(free['lag_diagnostics']['dc_offset_rel'], 0.10)
                if not line:
                    # Residual DC leakage biases the free omega_r high and flips the sign of dP_r.
                    self.assertGreater(free['primary']['omega_r'] / wr_of_t(free['primary']['t_m']) - 1.0, 0.02)
                    self.assertLess(free['primary']['phi_ref'], -0.5 * math.pi)
                for mode, source in (('auto', 'trajectory'), ('pn', 'adm-3p5pn')):
                    est = estimate_bondi_news_eccentricity(
                        bdata, traj=traj, omega_r_anchor=mode, window_scan=False, **kw)
                    p = est['primary']
                    self.assertEqual(est['omega_r_anchor']['source'], source)
                    self.assertTrue(p['omega_r_anchored'])
                    self.assertLess(abs(p['omega_r'] / wr_of_t(p['t_m']) - 1.0), 5.0e-3)
                    self.assertAlmostEqual(p['phi_ref'], phi0, delta=math.radians(5.0))
                    self.assertGreater(p['phi_ref'], -0.5 * math.pi)
                    self.assertLess(p['residual_vec'][1], 0.0)  # C_c > 0 => dP_r > 0
                    # The Omega line still leaks into the amplitude at the 10% level on 750 M.
                    self.assertAlmostEqual(p['e_omega'], 0.0115, delta=0.12 * 0.0115)

    def test_anchor_source_selection_and_fixed_basis_lock(self):
        # Well-resolved trajectory calibrates the anchor; a low-e one must defer to 3.5PN.
        bdata, traj, _, kw = self._np11_like_signal(e_true=0.0115, phi0=-1.3)
        hi = estimate_bondi_news_eccentricity(bdata, traj=traj, window_scan=False, **kw)
        self.assertEqual(hi['omega_r_anchor']['source'], 'trajectory')
        self.assertAlmostEqual(hi['omega_r_anchor']['scale'], 1.0, delta=5.0e-3)
        b_lo, t_lo, _, _ = self._np11_like_signal(e_true=0.001, phi0=-1.3)
        lo = estimate_bondi_news_eccentricity(b_lo, traj=t_lo, window_scan=False, **kw)
        self.assertEqual(lo['omega_r_anchor']['source'], 'adm-3p5pn')
        self.assertFalse(lo['omega_r_anchor']['trajectory']['well_resolved'])
        with self.assertRaisesRegex(ValueError, 'not well resolved'):
            estimate_bondi_news_eccentricity(b_lo, traj=t_lo, omega_r_anchor='trajectory', window_scan=False, **kw)
        # No trajectory at all: default lag, 3.5PN anchor.
        solo = estimate_bondi_news_eccentricity(bdata, omega_r_anchor='auto', window_scan=False, **kw)
        self.assertEqual(solo['omega_r_anchor']['source'], 'adm-3p5pn')
        self.assertEqual(solo['lag_diagnostics']['lag_source'], 'default_25M_no_traj')

        # A truncated fixed-basis refit keeps omega_r(t) on the anchored law instead of refitting it.
        spec = dict(hi['basis_spec'])
        spec['t_max'] -= 80.0
        refit = estimate_bondi_news_eccentricity(bdata, traj=traj, basis_spec=spec, **kw)['primary']
        expect = spec['omega_r_anchor'] + spec['omega_dot_fixed'] * (refit['t_m'] - spec['omega_r_anchor_t'])
        self.assertAlmostEqual(refit['omega_r'], expect, places=12)

    def test_locked_lag_is_used_and_free_lag_still_reported(self):
        bdata, traj, _, kw = self._np11_like_signal(e_true=0.0115, phi0=-1.3)
        free = estimate_bondi_news_eccentricity(bdata, traj=traj, window_scan=False, **kw)
        self.assertTrue(free['lag_diagnostics']['lag_converged'])
        self.assertAlmostEqual(free['lag_diagnostics']['lag_M'], 32.0, delta=1.5)
        b_lo, t_lo, _, _ = self._np11_like_signal(e_true=0.001, phi0=-1.3)
        lock = estimate_bondi_news_eccentricity(
            b_lo, traj=t_lo, window_scan=False, lag_M=free['lag_diagnostics']['lag_M'], lag_source='locked', **kw,
        )
        ld = lock['lag_diagnostics']
        self.assertEqual((ld['lag_M'], ld['lag_source']), (free['lag_diagnostics']['lag_M'], 'locked'))
        self.assertEqual(lock['basis_spec']['bondi_lag_M'], ld['lag_M'])
        self.assertIsNotNone(ld['lag_measured_M'])
        self.assertEqual(ld['clock_source'], 'phase_match_traj')
        self.assertAlmostEqual(ld['clock_rate'], 0.993, delta=5.0e-4)

    def test_anchored_varpro_free_chirp_jacobian_and_midpoint_shift(self):
        # Anchor given away from the window midpoint, with the chirp still fitted.
        t = np.linspace(150.0, 850.0, 1401)
        w0, t0, wd = 0.0183, 400.0, 1.5e-6
        psi = w0 * (t - t0) + 0.5 * wd * (t - t0) ** 2
        y = 0.4 * np.power(4500.0 - t, -11.0 / 8.0) + 1.0e-5 * np.cos(psi + 0.7)
        fit = fit_omega_dot_varpro(t, y, 0.025, eta=0.2475, include_chirp=True, omega_r_anchor=(w0, t0), t_ref=t0)
        self.assertAlmostEqual(fit['omega_dot'], wd, delta=2.0e-8)
        self.assertAlmostEqual(fit['omega_r'], w0 + wd * (500.0 - t0), delta=5.0e-6)
        self.assertAlmostEqual(fit['phi_ref'], 0.7, delta=5.0e-3)


if __name__ == '__main__':
    unittest.main()
