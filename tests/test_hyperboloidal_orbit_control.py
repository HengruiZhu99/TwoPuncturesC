"""Unit and closed-loop tests for hyperboloidal_orbit_control."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))

from hyperboloidal_eccentricity import estimate_eccentricity_ensemble, fit_omega_dot_varpro
from hyperboloidal_hispid import _pn_hamiltonian_total, general_quasicircular
from hyperboloidal_orbit_control import (
    OrbitEccentricityController,
    apply_orbital_momenta,
    compute_adm_3p5pn_response,
    compute_analytic_response_jacobian,
    extract_binary_momentum_frame,
)


def _integrate_3p5pn(m1, m2, c1, c2, r0, pt, pr, t_end=900.0, dt=2.0):
    M = m1 + m2
    mu1, mu2 = m1 / M, m2 / M
    def H(r, pr_out, L):
        return float(_pn_hamiltonian_total(mu1, mu2, c1, c2, L / r, -pr_out, r, cubic_spin_fix=True))
    def rhs(y):
        r, phi, pr_o, L = y
        e = 1.0e-6
        dr = (H(r, pr_o + e, L) - H(r, pr_o - e, L)) / (2.0 * e)
        dphi = (H(r, pr_o, L + e) - H(r, pr_o, L - e)) / (2.0 * e)
        dHr = (H(r + e, pr_o, L) - H(r - e, pr_o, L)) / (2.0 * e)
        return np.array([dr, dphi, -dHr, 0.0], dtype=np.float64)
    y = np.array([r0 / M, 0.0, pr / M, (r0 / M) * (pt / M)], dtype=np.float64)
    n = int(t_end / dt) + 1
    ts = np.arange(n, dtype=np.float64) * dt
    oms = np.empty(n, dtype=np.float64)
    for i in range(n):
        oms[i] = rhs(y)[1] / M
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return ts, oms


class OrbitControlTests(unittest.TestCase):
    def test_adm_3p5pn_response_beats_lower_order_priors(self):
        m1, m2, r0 = 0.5494, 0.4505, 12.25
        c1, c2 = (0.0, 0.0, 0.33), (0.0, 0.0, -0.44)
        _, orb = general_quasicircular(m1=m1, m2=m2, separation_over_mass=r0,
                                       dimensionless_spins=[c1, c2], radial_order='3.5pn')
        pt_g = orb['tangential_momentum']
        M = m1 + m2
        def dH_dr_circ(pt):
            e = 1.0e-6
            L = (r0 / M) * (pt / M)
            h1 = float(_pn_hamiltonian_total(m1/M, m2/M, c1, c2, L/(r0/M + e), 0.0, r0/M + e, cubic_spin_fix=True))
            h2 = float(_pn_hamiltonian_total(m1/M, m2/M, c1, c2, L/(r0/M - e), 0.0, r0/M - e, cubic_spin_fix=True))
            return (h1 - h2) / (2.0 * e)
        pt_c = brentq(dH_dr_circ, 0.9 * pt_g, 1.1 * pt_g)
        resp = compute_adm_3p5pn_response(m1, m2, c1, c2, r0)
        J0 = np.asarray(resp['J0'], dtype=np.float64)
        p_star = resp['P_star']

        for dpt, dpr in [(-4.0e-4, 0.0), (0.0, -4.0e-4)]:
            ts, oms = _integrate_3p5pn(m1, m2, c1, c2, r0, pt_c + dpt, dpr, t_end=900.0, dt=2.0)
            dom = np.gradient(oms, ts)
            mw = (ts >= 50.0) & (ts <= 850.0)
            fit = fit_omega_dot_varpro(
                ts[mw], dom[mw], float(np.mean(oms[mw])),
                M=M, eta=m1 * m2 / M**2, t_ref=0.0,
                omega_scale=resp['Omega_star'], omega_r_scale=resp['omega_r_star'],
            )
            f = np.asarray(fit['residual_vec'], dtype=np.float64)
            step = np.linalg.solve(J0, -f) * p_star
            if abs(dpt) > 0.0:
                rel_err = abs(step[0] + dpt) / abs(dpt)
                self.assertLess(rel_err, 0.04)
                # Confirm adm-3p5pn beats ramos-1pn and sxs-improved
                for alt in ('ramos-1pn', 'sxs-improved'):
                    fr = {'masses_ref': [m1, m2], 'mu': m1 * m2 / M, 'eta': m1 * m2 / M**2,
                          'D0': r0, 'chi_ref_triad': [c1, c2], 'P_t': pt_c + dpt}
                    alt_r = compute_analytic_response_jacobian(
                        alt, fr, omega_star=resp['Omega_star'], omega_r_star=resp['omega_r_star'],
                        allow_fallback=False,
                    )
                    st_alt = np.linalg.solve(np.asarray(alt_r['J0']), -f) * alt_r['P_star']
                    self.assertLess(rel_err, abs(st_alt[0] + dpt) / abs(dpt))
            else:
                rel_err = abs(step[1] + dpr) / abs(dpr)
                self.assertLess(rel_err, 0.02)

    def test_apply_orbital_momenta_preserves_gw150914_metadata(self):
        cfg_path = ROOT / 'validation' / 'hyperboloidal' / 'configurations' / 'gw150914_by_ID.json'
        cfg = json.loads(cfg_path.read_text())
        target_m = [0.549428, 0.450473]
        frame = extract_binary_momentum_frame(cfg, target_masses=target_m)
        self.assertAlmostEqual(frame['P_t'], 0.083116, places=10)
        self.assertAlmostEqual(frame['P_r'], -0.00049, places=10)
        upd = apply_orbital_momenta(cfg, 0.0835, -0.0003, target_masses=target_m)
        self.assertEqual(upd['seed_parameters']['masses'], cfg['seed_parameters']['masses'])
        self.assertEqual(upd['seed_parameters']['spins'], cfg['seed_parameters']['spins'])
        self.assertEqual(upd['free_data'], cfg['free_data'])
        self.assertEqual(upd['core'], cfg['core'])
        self.assertEqual(upd['shell'], cfg['shell'])
        frame2 = extract_binary_momentum_frame(upd, target_masses=target_m)
        self.assertAlmostEqual(frame2['P_t'], 0.0835, places=12)
        self.assertAlmostEqual(frame2['P_r'], -0.0003, places=12)

    def test_closed_loop_broyden_cross_coupled_and_guards(self):
        # Cross-coupled non-diagonal linear response: F(x) = J_true @ (x - x_star)
        x_star = np.array([1.005, -0.006])
        J_true = np.array([[1.8, 0.45], [-0.35, 1.1]])
        P_star = 0.06
        om_s, wr_s = 0.022, 0.017

        def eval_f(pt, pr):
            xv = np.array([pt / P_star, pr / P_star])
            fv = J_true @ (xv - x_star)
            return fv, float(np.linalg.norm(fv))

        pt0, pr0 = 0.995 * P_star, -0.015 * P_star
        f0, e0 = eval_f(pt0, pr0)
        spec = {'t_min': 120.0, 't_max': 740.0, 'omega_scale': om_s, 'omega_r_scale': wr_s}
        ctrl = OrbitEccentricityController(
            P_t=pt0, P_r=pr0, P_star=P_star, omega_star=om_s, omega_r_star=wr_s,
            jacobian=np.diag([2.0, 1.0]), residual=f0, e_est=e0, sigma_eff=1.0e-5,
            target_eccentricity=1.0e-4, initial_damping=0.9, max_accepted=6, max_trials=10,
        )
        # Fixed-basis mismatch must be rejected loudly!
        with self.assertRaisesRegex(ValueError, 'fixed-basis'):
            ctrl.update_from_trial(
                trial_id='bad', P_t=pt0, P_r=pr0, e_est=e0, sigma_eff=1e-5,
                f_prev_common=f0, f_curr_common=f0,
                basis_spec_prev=spec, basis_spec_curr={'t_min': 140.0, 't_max': 740.0},
            )

        for k in range(1, 7):
            if ctrl.terminal_status == 'converged':
                break
            prop = ctrl.propose()
            self.assertEqual(prop['status'], 'ok')
            f_prev = ctrl.f
            fk, ek = eval_f(prop['P_t'], prop['P_r'])
            ev = ctrl.update_from_trial(
                trial_id=f't{k}', P_t=prop['P_t'], P_r=prop['P_r'],
                e_est=ek, sigma_eff=1.0e-5,
                f_prev_common=f_prev, f_curr_common=fk,
                basis_spec_prev=spec, basis_spec_curr=spec,
                df_predicted=prop['df_predicted'],
            )
            self.assertTrue(ev['accepted'])

        self.assertEqual(ctrl.terminal_status, 'converged')
        self.assertLess(ctrl.e_est, 1.0e-4)

        # JSON state round-trip
        roundtrip = OrbitEccentricityController.from_dict(json.loads(json.dumps(ctrl.to_dict())))
        np.testing.assert_allclose(roundtrip.J, ctrl.J)
        np.testing.assert_allclose(roundtrip.x, ctrl.x)
        self.assertEqual(roundtrip.terminal_status, 'converged')

        # Phase-mismatch (> 35 deg) guard recommends orthogonal probe
        ctrl2 = OrbitEccentricityController(
            P_t=pt0, P_r=pr0, P_star=P_star, omega_star=om_s, omega_r_star=wr_s,
            jacobian=np.diag([2.0, 1.0]), residual=[0.01, 0.0], e_est=0.01, sigma_eff=1.0e-4,
        )
        prop2 = ctrl2.propose()
        # Orthogonal residual change (90 deg from prediction)
        ev_mis = ctrl2.update_from_trial(
            trial_id='mis', P_t=prop2['P_t'], P_r=prop2['P_r'],
            e_est=0.009, sigma_eff=1.0e-4,
            f_prev_common=[0.01, 0.0], f_curr_common=[0.009, 0.008],
            basis_spec_prev=spec, basis_spec_curr=spec,
            df_predicted=[-0.0085, 0.0],
        )
        self.assertTrue(ev_mis['probe_recommended'])
        self.assertGreater(ev_mis['phase_angle_deg'], 35.0)

        # Rejected step halves damping and leaves J untouched
        J_before = ctrl2.J.copy()
        d_before = ctrl2.current_damping
        ev_rej = ctrl2.update_from_trial(
            trial_id='rej', P_t=prop2['P_t'], P_r=prop2['P_r'],
            e_est=0.02, sigma_eff=1.0e-4,
            f_prev_common=ctrl2.f, f_curr_common=[0.02, 0.0],
            basis_spec_prev=spec, basis_spec_curr=spec,
        )
        self.assertFalse(ev_rej['accepted'])
        self.assertAlmostEqual(ctrl2.current_damping, 0.5 * d_before)
        np.testing.assert_allclose(ctrl2.J, J_before)

    @staticmethod
    def _sxs0305_controller(**kw):
        """Controller state of the SXS:BBH:0305 Bondi campaign after iter0 (750 M)."""
        om_s, wr_s = 0.025109477165476436, 0.019337544749720256
        J0 = [[1.6985486675266204, 0.0], [0.0, 0.7417530253407192]]
        args = dict(
            P_t=0.08672, P_r=-6.12e-4, P_star=0.07147387211934465, omega_star=om_s, omega_r_star=wr_s,
            jacobian=J0, residual=[-0.0111451, 0.0016605], e_est=0.01127, sigma_eff=2.1e-4,
            prior_info={'J0': J0},
        )
        args.update(kw)
        return OrbitEccentricityController(**args)

    def test_window_lengthening_reanchors_to_full_window_residual(self):
        # Recorded iter0 -> iter1 update: the 750 M common refit gives f_1 = +2.64e-3, whereas the
        # 950 M primary fit of the same trial gives f_1 = -2.01e-3.
        common = {'t_min': 173.58, 't_max': 664.58, 'omega_scale': 0.025109477165476436, 'omega_r_scale': 0.019337544749720256}
        full = {'t_min': 173.58, 't_max': 866.4, 'omega_scale': 0.0253912, 'omega_r_scale': 0.0171618}
        f_star = np.array([5.461573e-3, -2.007591e-3])
        ctl0 = self._sxs0305_controller()
        rescale = full['omega_scale'] * full['omega_r_scale'] / (ctl0.omega_star * ctl0.omega_r_star)
        trial = dict(
            trial_id='iter1', P_t=0.08711862665141132, P_r=-7.480037930202903e-4, e_est=6.4527e-3, sigma_eff=1.4e-4,
            f_prev_common=[-0.010957946064518094, 0.0027228544573495894],
            f_curr_common=[0.005463139528213622, 0.002644357579673723],
            basis_spec_prev=common, basis_spec_curr=common,
        )
        stale, fixed = self._sxs0305_controller(), self._sxs0305_controller()
        ev_s = stale.update_from_trial(**trial)
        ev_f = fixed.update_from_trial(**trial, f_curr_primary=f_star / rescale, basis_spec_primary=full)
        # Secant information is identical; only the anchor residual differs.
        np.testing.assert_allclose(stale.J, fixed.J)
        np.testing.assert_allclose(stale.f, trial['f_curr_common'])
        np.testing.assert_allclose(fixed.f, f_star, rtol=1.0e-12)
        self.assertEqual((ev_s['anchor_source'], ev_f['anchor_source']), ('common_basis', 'full_window_primary'))
        self.assertEqual(stale.basis_spec, common)
        self.assertEqual(fixed.basis_spec['t_max'], full['t_max'])
        self.assertEqual(fixed.basis_spec['omega_r_scale'], fixed.omega_r_star)
        self.assertLess(stale.propose()['dP_r'], 0.0)   # what the campaign did (-7.48e-4 -> -9.42e-4)
        self.assertGreater(fixed.propose()['dP_r'], 0.0)
        with self.assertRaisesRegex(ValueError, 'basis_spec_primary'):
            self._sxs0305_controller().update_from_trial(**trial, f_curr_primary=f_star)

    def test_directional_guard_falls_back_to_reference_jacobian(self):
        ctrl = self._sxs0305_controller()
        J0, f0 = ctrl.J, ctrl.f
        ref = ctrl.propose()
        self.assertEqual(ref['jacobian_source'], 'broyden')
        # Rotate the step by 60 deg: J = J0 R^T has -J^-1 f = R (-J0^-1 f).
        a = math.radians(60.0)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        ctrl._broyden.J = J0 @ rot.T
        prop = ctrl.propose()
        self.assertEqual(prop['jacobian_source'], 'reference_fallback')
        self.assertAlmostEqual(prop['directional_guard']['angle_deg'], 60.0, places=6)
        self.assertIn('rotated', prop['directional_guard']['reason'])
        np.testing.assert_allclose(prop['step_x'], ref['step_x'])
        np.testing.assert_allclose(prop['df_predicted'], ref['df_predicted'])
        np.testing.assert_allclose(ctrl.J, J0 @ rot.T)  # accepted state is not mutated
        self.assertFalse(prop['probe_recommended'])
        ctrl.guard_trips_consecutive = 2
        self.assertTrue(ctrl.propose()['probe_recommended'])
        # A 30 deg rotation is tolerated; step inflation and a determinant flip are not.
        a = math.radians(30.0)
        ctrl._broyden.J = J0 @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        self.assertEqual(ctrl.propose()['jacobian_source'], 'broyden')
        ctrl._broyden.J = J0 / 4.0
        self.assertIn('inflated', ctrl.propose()['directional_guard']['reason'])
        ctrl._broyden.J = J0 @ np.diag([1.0, -1.0])
        self.assertIn('determinant', ctrl.propose()['directional_guard']['reason'])
        np.testing.assert_allclose(ctrl.f, f0)

    def test_directional_guard_damps_corrupted_secant_and_flags_repeats(self):
        spec = {'t_min': 170.0, 't_max': 860.0, 'omega_scale': 0.0251, 'omega_r_scale': 0.0193}
        ctrl = self._sxs0305_controller()
        for k, expect_probe in ((1, False), (2, True)):
            J_before, prop = ctrl.J, ctrl.propose()
            f_prev = ctrl.f
            # Residual change nearly orthogonal to the prediction although e itself drops.
            pred = np.asarray(prop['df_predicted'])
            f_curr = 0.6 * float(np.linalg.norm(f_prev)) * np.array([-pred[1], pred[0]]) / np.linalg.norm(pred)
            ev = ctrl.update_from_trial(
                trial_id=f't{k}', P_t=prop['P_t'], P_r=prop['P_r'], e_est=0.6 * ctrl.e_est, sigma_eff=1.0e-5,
                f_prev_common=f_curr - 3.0 * np.array([-pred[1], pred[0]]), f_curr_common=f_curr,
                basis_spec_prev=spec, basis_spec_curr=spec, df_predicted=-3.0 * pred[::-1] * [1, -1],
            )
            self.assertTrue(ev['accepted'])
            self.assertFalse(ev['directional_guard']['ok'])
            self.assertEqual(ctrl.guard_trips_consecutive, k)
            self.assertEqual(ev['probe_recommended'], expect_probe)
            if ev['jacobian_updated']:
                self.assertLess(ev['secant_weight'], 1.0)
            else:
                self.assertEqual(ev['jacobian_update_skipped'], 'directional_guard')
                np.testing.assert_allclose(ctrl.J, J_before)
        # Guard state survives the JSON round trip, and pre-guard state files still load.
        data = json.loads(json.dumps(ctrl.to_dict()))
        back = OrbitEccentricityController.from_dict(data)
        self.assertEqual(back.guard_trips_consecutive, 2)
        self.assertEqual(back.to_dict(), ctrl.to_dict())
        for key in ('guard_angle_deg', 'guard_step_ratio', 'guard_trips_consecutive', 'jacobian_reference', 'estimator_locks'):
            data.pop(key)
        legacy = OrbitEccentricityController.from_dict(data)
        np.testing.assert_allclose(legacy._J_ref, data['prior_info']['J0'])

    @staticmethod
    def _write_cli_trial(tdir, *, e_true, lag, t_end):
        import csv

        b0 = tdir / 'bondi'
        b0.mkdir(parents=True)
        t = np.arange(0.0, t_end, 1.0)
        om0, wr, phi0 = 0.022, 0.017, -1.1
        phi_t = om0 * t - (2.0 * e_true * om0 / wr) * np.cos(wr * t + phi0)
        with (tdir / 'diag.csv').open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['step', 't', 'phase', 'dt', 'max_H_out', 'min_alpha', 'min_W', 'D_phys'])
            for i, ti in enumerate(t):
                w.writerow([i * 100, f'{ti:.6f}', 1, 0.01, 1e-3, 3.2e-4, 5e-4, f'{12.25 - 0.0005 * ti:.6f}'])
        with (tdir / 'traj.csv').open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['step', 't', 'phase', 'x0', 'y0', 'z0', 'x1', 'y1', 'z1', 'D_compact', 'D_phys', 'phi', 'expansion'])
            for i, (ti, ph) in enumerate(zip(t, phi_t)):
                r = 0.2 * (1.0 - e_true * math.cos(wr * ti + phi0))
                c, s = math.cos(ph), math.sin(ph)
                w.writerow([i * 100, f'{ti:.6f}', 1, -r * c, -r * s, 0.0, r * c, r * s, 0.0, f'{2.0 * r:.6f}', f'{(2.0 * r) / 0.033:.6f}', f'{ph:.6f}', '0.0'])
        u = np.arange(0.0, t_end, 0.5)
        t_ret = u - lag
        phi_b = om0 * t_ret - (2.0 * e_true * om0 / wr) * np.cos(wr * t_ret + phi0)
        n22 = -2j * om0 * 0.2 * np.exp(-2j * phi_b)
        h22 = 0.2 * np.exp(-2j * phi_b)
        np.savez(
            b0 / 'bondi_news.npz',
            bondi_time=u,
            ell_m=np.array([[2, 2]]),
            news_modes=n22[:, None],
            strain_modes=h22[:, None],
        )
        with (b0 / 'bondi_news.csv').open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['u_B', 'N22_re', 'N22_im', 'h22_re', 'h22_im'])
            for ui, ni, hi in zip(u, n22, h22):
                w.writerow([f'{ui:.6f}', f'{ni.real:.12e}', f'{ni.imag:.12e}', f'{hi.real:.12e}', f'{hi.imag:.12e}'])

    def test_cli_init_defaults_to_bondi_news(self):
        import subprocess
        import tempfile

        cli = ROOT / 'validation' / 'hyperboloidal' / 'control_binary_orbit.py'
        cfgs = ROOT / 'validation' / 'hyperboloidal' / 'configurations'
        campaign = json.loads((cfgs / 'eccentricity_gw150914_mid.json').read_text())
        campaign['base_id_configuration'] = str(cfgs / campaign['base_id_configuration'])
        for given, expected in ((None, 'bondi-news'), ('trajectory', 'trajectory')):
            with self.subTest(given=given), tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                campaign.pop('observable', None)
                if given is not None:
                    campaign['observable'] = given
                (td / 'c.json').write_text(json.dumps(campaign))
                subprocess.run([sys.executable, str(cli), 'init', '--campaign', str(td / 'c.json'),
                                '--work-dir', str(td / 'w')], check=True, stdout=subprocess.DEVNULL)
                manifest = json.loads((td / 'w' / 'manifest.json').read_text())
                self.assertEqual(manifest['campaign']['observable'], expected)

    def test_cli_bondi_news_observable_roundtrip(self):
        import subprocess
        import tempfile

        cli = ROOT / 'validation' / 'hyperboloidal' / 'control_binary_orbit.py'
        campaign_cfg = ROOT / 'validation' / 'hyperboloidal' / 'configurations' / 'eccentricity_gw150914_mid.json'
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            wd = td / 'work'

            # (e_true, lag, t_end) of a high-e first trial and a longer, lower-e second trial whose
            # free lag would come out differently.
            def write_trial(tdir, e_true, lag, t_end):
                self._write_cli_trial(tdir, e_true=e_true, lag=lag, t_end=t_end)
                return tdir, tdir / 'bondi'

            def analyze(tid, tdir, bdir, cfg, *extra):
                subprocess.run([
                    sys.executable, str(cli), 'analyze-trial', '--work-dir', str(wd), '--trial-id', tid,
                    '--trial-dir', str(tdir), '--configuration', str(cfg), '--bondi-dir', str(bdir),
                    '--observable', 'bondi-news', *extra,
                ], check=True, stdout=subprocess.DEVNULL)
                rep = json.loads((tdir / 'eccentricity_report.json').read_text())
                return rep, json.loads((wd / 'controller_state.json').read_text())

            t0, b0 = write_trial(td / 't0', 0.014, 25.0, 950.0)
            subprocess.run([sys.executable, str(cli), 'init', '--campaign', str(campaign_cfg), '--work-dir', str(wd)], check=True)
            rep, ctrl = analyze('trial_000', t0, b0, wd / 'base_configuration.json')
            self.assertEqual(rep['observable'], 'bondi-news')
            self.assertIsNotNone(rep['observable_comparison'])
            self.assertAlmostEqual(rep['observable_comparison']['bondi_news']['lag_M'], 25.0, delta=3.0)
            self.assertGreaterEqual(rep['observable_comparison']['bondi_news']['xcorr_peak'], 0.95)
            self.assertEqual(ctrl['basis_spec']['observable'], 'bondi-news')
            self.assertIn('bondi_lag_M', ctrl['basis_spec'])

            # The first trial's lag is locked and reused, although this trial's own lag is 31 M.
            locked = ctrl['estimator_locks']['locked_bondi_lag_M']
            self.assertEqual(locked, rep['bondi_eccentricity']['lag_diagnostics']['lag_M'])
            subprocess.run([sys.executable, str(cli), 'propose', '--work-dir', str(wd), '--trial-id', 'trial_001'],
                           check=True, stdout=subprocess.DEVNULL)
            cfg1 = wd / 'trial_001' / 'configuration.json'
            t1, b1 = write_trial(td / 't1', 0.006, 31.0, 1150.0)
            rep1, ctrl1 = analyze('trial_001', t1, b1, cfg1)
            ld1 = rep1['bondi_eccentricity']['lag_diagnostics']
            self.assertEqual((ld1['lag_M'], ld1['lag_source']), (locked, 'locked'))
            self.assertGreater(ld1['lag_measured_M'], locked + 2.0)
            self.assertEqual(ctrl1['estimator_locks']['locked_bondi_lag_M'], locked)
            manifest = json.loads((wd / 'manifest.json').read_text())
            self.assertEqual(manifest['estimator_locks'], ctrl1['estimator_locks'])
            ev = ctrl1['history'][-1]
            self.assertTrue(ev['accepted'])
            self.assertEqual(ev['basis_spec']['bondi_lag_M'], locked)
            self.assertLess(ev['basis_spec']['t_max'], ctrl1['basis_spec']['t_max'])
            # Residual that drives the next step is this trial's full-window fit in controller units.
            p1 = rep1['bondi_eccentricity']['primary']
            np.testing.assert_allclose(
                ctrl1['broyden']['residual'],
                [-p1[c] / (2.0 * ctrl1['omega_star'] * ctrl1['omega_r_star']) for c in ('C_s', 'C_c')],
            )

            # An explicit override wins and replaces the lock.
            t2, b2 = write_trial(td / 't2', 0.003, 31.0, 1150.0)
            rep2, ctrl2 = analyze('trial_002', t2, b2, cfg1, '--bondi-lag-M', '31')
            self.assertEqual(rep2['bondi_eccentricity']['lag_diagnostics']['lag_source'], 'cli_override')
            self.assertEqual(ctrl2['estimator_locks']['locked_bondi_lag_M'], 31.0)


if __name__ == '__main__':
    unittest.main()
