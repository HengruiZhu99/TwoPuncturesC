"""Unit and regression tests for hyperboloidal_evolution_diagnostics."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))

from hyperboloidal_evolution_diagnostics import (
    evaluate_evolution_gates,
    extract_initial_horizon_charges,
    load_ah_akv_csv,
    load_ah_csv,
    load_bondi_news,
    load_diag_csv,
    load_trajectory_csv,
)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


class EvolutionDiagnosticsTests(unittest.TestCase):
    def test_restart_deduplication_and_irregular_cadence(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'traj.csv'
            header = ['step', 't', 'x0', 'y0', 'z0', 'x1', 'y1', 'z1', 'D_compact', 'D_phys', 'phi', 'expansion']
            k = 0.04
            rows = []
            # Early 5 M cadence, then overlapping restart at t=10 with 1 M cadence
            for step, t, phi in [(0, 0.0, 0.0), (10, 5.0, 0.1), (20, 10.0, 0.2), (30, 15.0, 0.3),
                                 (20, 10.0, 0.21), (22, 11.0, 0.23), (24, 12.0, 0.25), (26, 13.0, 0.27)]:
                d_phys = 12.0
                d_comp = k * d_phys
                x0 = [-0.5 * d_comp, 0.0, 0.0]
                x1 = [+0.5 * d_comp, 0.0, 0.0]
                rows.append([step, t, *x0, *x1, d_comp, d_phys, phi, 1.0])
            _write_csv(p, header, rows)
            traj = load_trajectory_csv(p)
            self.assertEqual(traj['restart_rows_dropped'], 2)
            np.testing.assert_allclose(traj['t'], [0.0, 5.0, 10.0, 11.0, 12.0, 13.0])
            # Kept latest branch at t=10.0 (phi_frame=0.21, not 0.20)
            self.assertAlmostEqual(float(traj['phi_frame'][2]), 0.21)
            self.assertAlmostEqual(traj['k_eff'], k, places=12)

    def test_rejects_bad_ordering_and_nonfinite_and_k_drift(self):
        header = ['step', 't', 'x0', 'y0', 'z0', 'x1', 'y1', 'z1', 'D_compact', 'D_phys', 'phi', 'expansion']
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'traj_bad_order.csv'
            _write_csv(p, header, [[0, 0.0, 0.2, 0.0, 0.0, -0.2, 0.0, 0.0, 0.4, 12.0, 0.0, 1.0]])
            with self.assertRaisesRegex(ValueError, 'ordering'):
                load_trajectory_csv(p)

            p_nan = Path(tmp) / 'traj_nan.csv'
            _write_csv(p_nan, header, [[0, 0.0, -0.2, 0.0, 0.0, float('nan'), 0.0, 0.0, 0.4, 12.0, 0.0, 1.0]])
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                load_trajectory_csv(p_nan)

            p_k = Path(tmp) / 'traj_k.csv'
            _write_csv(p_k, header, [
                [0, 0.0, -0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.4, 12.0, 0.0, 1.0],
                [1, 1.0, -0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.4, 12.5, 0.0, 1.0],
            ])
            with self.assertRaisesRegex(ValueError, 'compact-to-physical'):
                load_trajectory_csv(p_k)

    def test_phase2_handoff_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            dp = Path(tmp) / 'diag.csv'
            tp = Path(tmp) / 'traj.csv'
            _write_csv(dp, ['step', 't', 'phase', 'dt', 'max_H_out', 'min_alpha', 'D_phys'], [
                [0, 0.0, 1, 0.01, 1e-4, 3e-4, 12.0],
                [10, 10.0, 1, 0.01, 1e-4, 3e-4, 11.5],
                [20, 20.0, 2, 0.01, 1e-4, 3e-4, 1.1],
            ])
            _write_csv(tp, ['step', 't', 'x0', 'y0', 'z0', 'x1', 'y1', 'z1', 'D_compact', 'D_phys', 'phi', 'expansion'], [
                [0, 0.0, -0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.4, 12.0, 0.0, 1.0],
                [10, 10.0, -0.19, 0.0, 0.0, 0.19, 0.0, 0.0, 0.38, 11.4, 0.1, 1.0],
                [20, 20.0, -0.02, 0.0, 0.0, 0.02, 0.0, 0.0, 0.04, 1.2, 0.2, 1.0],
            ])
            diag = load_diag_csv(dp)
            traj = load_trajectory_csv(tp, diag=diag, require_phase1=True)
            self.assertTrue(traj['phase_handoff_detected'])
            self.assertAlmostEqual(traj['phase_cutoff_t'], 20.0)
            np.testing.assert_allclose(traj['t'], [0.0, 10.0])

    def test_signed_cw_akv_spin_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            ah_p = Path(tmp) / 'ah.csv'
            akv_p = Path(tmp) / 'ah_akv.csv'
            dp = Path(tmp) / 'diag.csv'
            tp = Path(tmp) / 'traj.csv'
            ah_hdr = [
                'step', 't', 'phase', 'id', 'found', 'cx', 'cy', 'cz', 'cx_phys', 'cy_phys', 'cz_phys',
                'area', 'm_irr', 'm_chr_ih', 'chi_ih', 'spin_z', 'm_christodoulou', 'max_exp', 'converged',
            ]
            akv_hdr = [
                'step', 't', 'phase', 'id', 'found', 'akv_ok', 'Sx', 'Sy', 'Sz', 'S_mag', 'm_chr_akv',
                'chix', 'chiy', 'chiz', 'chi_mag', 'S_cw', 'chi_cw', 'pole_x', 'pole_y', 'pole_z',
            ]
            _write_csv(ah_p, ah_hdr, [
                [0, 0.0, 1, 'ah0', 1, -0.2, 0.0, 0.0, -6.125, 0.0, 0.0, 9.68, 0.4388, 0.4505, -0.4402, -0.0893, 0.4401, 7e-7, 1],
                [0, 0.0, 1, 'ah1', 1, +0.2, 0.0, 0.0, +6.125, 0.0, 0.0, 14.75, 0.5417, 0.5494, +0.3300, +0.0996, 0.5425, 6e-7, 1],
            ])
            # Native S_cw/chi_cw are nonnegative even when pole_z = -1 (ah0)!
            _write_csv(akv_p, akv_hdr, [
                [0, 0.0, 1, 'ah0', 1, 1, 0.0, 0.0, -0.08932, 0.08932, 0.45047, 0.0, 0.0, -0.44017, 0.44017, 0.08932, 0.44017, 0.0, 0.0, -1.0],
                [0, 0.0, 1, 'ah1', 1, 1, 0.0, 0.0, +0.09963, 0.09963, 0.54943, 0.0, 0.0, +0.33004, 0.33004, 0.09963, 0.33004, 0.0, 0.0, +1.0],
            ])
            charges = extract_initial_horizon_charges(load_ah_csv(ah_p), load_ah_akv_csv(akv_p), require_akv=True)
            self.assertTrue(charges['passed'])
            self.assertAlmostEqual(charges['horizons']['ah0']['chi_cw_signed'], -0.44017, places=6)
            self.assertAlmostEqual(charges['horizons']['ah0']['S_cw_signed'], -0.08932, places=6)
            self.assertAlmostEqual(charges['horizons']['ah1']['chi_cw_signed'], +0.33004, places=6)
            self.assertNotAlmostEqual(charges['horizons']['ah0']['m_chr_cw'], charges['horizons']['ah0']['m_irr'])

            # Reject unconverged ah0 and low min_alpha
            _write_csv(ah_p, ah_hdr, [
                [0, 0.0, 1, 'ah0', 1, -0.2, 0.0, 0.0, -6.125, 0.0, 0.0, 9.68, 0.4388, 0.4505, -0.4402, -0.0893, 0.4401, 1e-2, 0],
                [0, 0.0, 1, 'ah1', 1, +0.2, 0.0, 0.0, +6.125, 0.0, 0.0, 14.75, 0.5417, 0.5494, +0.3300, +0.0996, 0.5425, 6e-7, 1],
            ])
            _write_csv(dp, ['step', 't', 'phase', 'dt', 'max_H_out', 'min_alpha', 'D_phys'], [
                [0, 0.0, 1, 0.01, 1e-4, 5e-5, 12.0],
            ])
            _write_csv(tp, ['step', 't', 'x0', 'y0', 'z0', 'x1', 'y1', 'z1', 'D_compact', 'D_phys', 'phi', 'expansion'], [
                [0, 0.0, -0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.4, 12.0, 0.0, 1.0],
            ])
            g = evaluate_evolution_gates(load_diag_csv(dp), load_trajectory_csv(tp), ah_tables=load_ah_csv(ah_p))
            self.assertFalse(g['passed'])
            self.assertEqual(g['terminal_status'], 'invalid_evolution')

    def test_load_bondi_news_npz_native_times_and_clock_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / 'bondi'
            bdir.mkdir()
            # Mimic scri_bondi_news.py: uniform bondi_time alongside nonuniform-startup native_times.
            t_nat = np.concatenate([
                np.linspace(0.75, 10.0, 38),
                np.linspace(11.0, 1000.0, 990),
            ])
            c_true = 0.993
            u_end = c_true * (t_nat[-1] - t_nat[0]) + t_nat[0]
            u = np.linspace(t_nat[0], u_end, t_nat.size)
            n22 = 5e-3 * np.exp(-0.045j * u)
            h22 = 0.2 * np.exp(-0.045j * u)
            np.savez(
                bdir / 'bondi_news.npz',
                bondi_time=u,
                native_times=t_nat,
                ell_m=np.array([[2, 2]]),
                news_modes=n22[:, None],
                strain_modes=h22[:, None],
            )
            data = load_bondi_news(bdir)
            self.assertIsNotNone(data['native_times'])
            self.assertIsNone(data['native_time_of_u'])
            self.assertAlmostEqual(data['global_clock_rate'], c_true, places=10)
            self.assertEqual(data['native_times'].shape, u.shape)

            # Corrupt length mismatch must raise ValueError.
            np.savez(
                bdir / 'bondi_news.npz',
                bondi_time=u,
                native_times=t_nat[:-1],
                ell_m=np.array([[2, 2]]),
                news_modes=n22[:, None],
                strain_modes=h22[:, None],
            )
            with self.assertRaisesRegex(ValueError, 'native_times'):
                load_bondi_news(bdir)

            # Non-monotonic native_times must raise ValueError.
            t_bad = t_nat.copy()
            t_bad[50] = t_bad[49]
            np.savez(
                bdir / 'bondi_news.npz',
                bondi_time=u,
                native_times=t_bad,
                ell_m=np.array([[2, 2]]),
                news_modes=n22[:, None],
                strain_modes=h22[:, None],
            )
            with self.assertRaisesRegex(ValueError, 'native_times'):
                load_bondi_news(bdir)


if __name__ == '__main__':
    unittest.main()
