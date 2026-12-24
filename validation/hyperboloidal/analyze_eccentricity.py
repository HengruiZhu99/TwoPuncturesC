#!/usr/bin/env python3
"""Analyze hyperboloidal BBH trajectory and optional Bondi news for orbital eccentricity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))

from hyperboloidal_eccentricity import (
    OMEGA_R_ANCHOR_MODES,
    estimate_bondi_news_eccentricity,
    estimate_eccentricity_ensemble,
)
from hyperboloidal_evolution_diagnostics import (
    evaluate_evolution_gates,
    load_ah_akv_csv,
    load_ah_csv,
    load_bondi_news,
    load_diag_csv,
    load_trajectory_csv,
)
from hyperboloidal_orbit_control import (
    apply_orbital_momenta,
    compute_analytic_response_jacobian,
    extract_binary_momentum_frame,
)


def _json_default(obj):
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    if hasattr(obj, 'item'):
        return obj.item()
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, required=True, help='Evolution directory containing traj.csv (and diag.csv, ah.csv, ah_akv.csv)')
    ap.add_argument('--configuration', type=Path, required=True, help='TwoPuncturesC-hyp binary JSON configuration')
    ap.add_argument('--bondi-dir', type=Path, default=None, help='Optional directory/file containing bondi_news.npz or bondi_news.csv')
    ap.add_argument('--target-masses', type=str, default=None, help='Optional calibrated horizon masses mA,mB in ID hole order')
    ap.add_argument('--t-min', type=float, default=None)
    ap.add_argument('--t-max', type=float, default=None)
    ap.add_argument('--t-pre-start', type=float, default=None)
    ap.add_argument('--prefix-t-end', type=float, default=None, help='Truncate prefix BEFORE detrending/filtering (pilot simulation test)')
    ap.add_argument('--trim-right-M', type=float, default=60.0)
    ap.add_argument('--t-ref', type=float, default=0.0)
    ap.add_argument('--prior', choices=('adm-3p5pn', 'ramos-1pn', 'sxs-improved'), default='adm-3p5pn')
    ap.add_argument('--omega-mode', choices=('hamiltonian', 'measured'), default='hamiltonian')
    ap.add_argument('--damping', type=float, default=0.85)
    ap.add_argument('--min-alpha-floor', type=float, default=1.0e-4)
    ap.add_argument('--observable', choices=('trajectory', 'bondi-news'), default='trajectory')
    ap.add_argument('--bondi-lag-M', type=float, default=None, help='Optional override for retarded lag u_B - t_orb in M')
    ap.add_argument('--omega-r-anchor', choices=OMEGA_R_ANCHOR_MODES, default='auto',
                    help='Radial-frequency anchor: resolved trajectory else 3.5PN (auto), either one alone, or free')
    ap.add_argument('--omega-r-scale', type=float, default=None,
                    help='Locked omega_r / omega_r(3.5PN) ratio from an earlier trial (overrides --omega-r-anchor source)')
    ap.add_argument('--basis-spec', type=Path, default=None, help='Optional JSON file with fixed basis_spec for matched refit')
    ap.add_argument('--no-window-scan', action='store_true')
    ap.add_argument('--output', type=Path, required=True, help='Output JSON report path')
    args = ap.parse_args()

    cfg = json.loads(args.configuration.read_text())
    target_masses = None
    if args.target_masses:
        parts = [float(s.strip()) for s in args.target_masses.split(',')]
        if len(parts) != 2:
            raise ValueError('--target-masses requires two comma-separated floats')
        target_masses = parts
    frame = extract_binary_momentum_frame(cfg, target_masses=target_masses)

    diag_path = args.run_dir / 'diag.csv'
    diag = load_diag_csv(diag_path) if diag_path.is_file() else None
    traj = load_trajectory_csv(args.run_dir / 'traj.csv', diag=diag)
    ah_path = args.run_dir / 'ah.csv'
    akv_path = args.run_dir / 'ah_akv.csv'
    ah = load_ah_csv(ah_path) if ah_path.is_file() else None
    akv = load_ah_akv_csv(akv_path) if akv_path.is_file() else None
    bondi = load_bondi_news(args.bondi_dir) if args.bondi_dir is not None else None

    gates = None
    if diag is not None:
        gates = evaluate_evolution_gates(
            diag, traj, ah_tables=ah, ah_akv_tables=akv,
            min_alpha_floor=args.min_alpha_floor,
        )

    basis_spec = json.loads(args.basis_spec.read_text()) if args.basis_spec is not None else None
    traj_est = estimate_eccentricity_ensemble(
        traj,
        M=frame['M'],
        eta=frame['eta'],
        spins=frame['chi_ref_lab'],
        masses=frame['masses_ref'],
        t_min=args.t_min,
        t_max=args.t_max,
        t_pre_start=args.t_pre_start,
        t_prefix_end=args.prefix_t_end,
        t_ref=args.t_ref,
        trim_right_M=args.trim_right_M,
        basis_spec=basis_spec if args.observable == 'trajectory' else None,
        bondi_data=bondi,
        window_scan=not args.no_window_scan,
        omega_r_anchor=args.omega_r_anchor,
        omega_r_anchor_scale=args.omega_r_scale,
    )
    bondi_est = None
    if bondi is not None:
        bondi_est = estimate_bondi_news_eccentricity(
            bondi,
            traj=traj,
            M=frame['M'],
            eta=frame['eta'],
            t_prefix_end=args.prefix_t_end,
            lag_M=args.bondi_lag_M,
            trim_right_M=args.trim_right_M,
            t_ref=args.t_ref,
            basis_spec=basis_spec if args.observable == 'bondi-news' else None,
            window_scan=not args.no_window_scan,
            omega_r_anchor=args.omega_r_anchor,
            omega_r_anchor_scale=args.omega_r_scale,
            masses=frame['masses_ref'],
            spins=frame['chi_ref_triad'],
        )
    if args.observable == 'bondi-news':
        if bondi_est is None:
            raise ValueError('--observable bondi-news requires --bondi-dir')
        est = bondi_est
    else:
        est = traj_est

    proposal = None
    if 'primary' in est and est.get('status') in ('ok', 'measurement_floor'):
        prim = est['primary']
        prior_res = compute_analytic_response_jacobian(
            args.prior, frame,
            omega_star=prim['omega_scale'],
            omega_r_star=prim['omega_r_scale'],
            omega_mode=args.omega_mode,
            omega_measured=prim['omega_r'],
        )
        import numpy as np
        J0 = np.asarray(prior_res['J0'], dtype=np.float64)
        f0 = np.asarray(prim['residual_vec'], dtype=np.float64)
        step_x = np.linalg.solve(J0, -f0) * float(args.damping)
        p_star = float(prior_res['P_star'])
        pt_new = frame['P_t'] + float(step_x[0]) * p_star
        pr_new = frame['P_r'] + float(step_x[1]) * p_star
        proposal = {
            'prior': prior_res,
            'damping': float(args.damping),
            'P_t_old': frame['P_t'],
            'P_r_old': frame['P_r'],
            'dP_t': float(step_x[0]) * p_star,
            'dP_r': float(step_x[1]) * p_star,
            'P_t_new': pt_new,
            'P_r_new': pr_new,
            'updated_orbital_momenta': apply_orbital_momenta(cfg, pt_new, pr_new, target_masses=target_masses)['seed_parameters']['orbital_momenta'],
        }

    report = {
        'run_dir': str(args.run_dir),
        'configuration': str(args.configuration),
        'observable': args.observable,
        'frame': frame,
        'gates': gates,
        'eccentricity': est,
        'trajectory_eccentricity': traj_est,
        'bondi_eccentricity': bondi_est,
        'proposal': proposal,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=_json_default) + '\n')

    if 'primary' in est:
        p = est['primary']
        u = est.get('uncertainty', {})
        print(
            f"[ecc] status={est['status']} e={p['e_omega']:.5f} "
            f"(sigma_eff={u.get('sigma_eff', p['e_sigma_fit']):.2e}) "
            f"w_r={p['omega_r']:.5f} (w_r/Om={p['periastron_ratio']:.3f}) "
            f"phi_ref={p['phi_ref']:+.3f} res/amp={p['res_over_amp']:.3f}"
        )
        if proposal is not None:
            print(
                f"[ecc] proposal ({proposal['prior']['prior']}, damp={args.damping}): "
                f"P_t: {proposal['P_t_old']:.6f} -> {proposal['P_t_new']:.6f} (dP_t={proposal['dP_t']:+.3e}), "
                f"P_r: {proposal['P_r_old']:.6f} -> {proposal['P_r_new']:.6f} (dP_r={proposal['dP_r']:+.3e})"
            )
    else:
        print(f"[ecc] status={est['status']} reason={est.get('reason', '')}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
