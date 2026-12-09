"""Spatial constraint-error localization and spectral-tail auditor for hyperboloidal binary ID.

Evaluates independent off-grid Cartesian ADM constraints (H, |M|) across 11 localized
physical zones, computes core/shell Chebyshev and azimuthal/spherical-harmonic modal tails,
checks overlap mismatch and scri+ regularity, and ranks the dominant error zones.

Usage:
  PYTHONPATH=python:validation/hyperboloidal python3 validation/hyperboloidal/audit_id_convergence.py \
      --archive RUN/solution.npz --output RUN/audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.fft import dct

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from validate_binary import directions, overlap_diagnostics, scri_diagnostics


def _cheb_tail_ratio_open(arr, axis):
    """Chebyshev-T tail ratio (max of last 2 modes / max mode) on open Gauss-Chebyshev roots."""
    moved = np.moveaxis(arr, axis, 0)
    n = moved.shape[0]
    # Open Chebyshev roots x_k = cos((k+0.5)*pi/n) -> DCT-II gives exact T_j coefficients!
    c = dct(moved, type=2, axis=0, norm='ortho')
    peak = float(np.max(np.abs(c)))
    if peak == 0.0:
        return 0.0
    tail = float(np.max(np.abs(c[max(0, n - 2):])))
    return tail / peak


def _cheb_tail_ratio_lobatto(arr, axis):
    """Chebyshev-T tail ratio on Chebyshev-Lobatto points via DCT-I."""
    moved = np.moveaxis(arr, axis, 0)
    n = moved.shape[0]
    if n < 3:
        return 0.0
    c = dct(moved, type=1, axis=0) / (n - 1)
    c[0] *= 0.5
    c[-1] *= 0.5
    peak = float(np.max(np.abs(c)))
    if peak == 0.0:
        return 0.0
    tail = float(np.max(np.abs(c[max(0, n - 2):])))
    return tail / peak


def build_localized_zones(sampler):
    """Construct deterministic off-grid probes across 11 localized physical zones."""
    n6 = directions(6)
    zones = []
    k_iso = float(sampler.free_data.k)
    ref = sampler.free_data.reference
    b = float(sampler.core.b)
    r_b = float(getattr(sampler.free_data, 'boost_blend_radius', 0.0))

    throat_pts, blend_pts, hor_pts, near_pts, comp_pts = [], [], [], [], []
    for h_idx, (hole, punc) in enumerate(zip(sampler.free_data.holes, sampler.free_data.punctures)):
        c = np.asarray(punc['center'], dtype=float)
        r_H = k_iso * float(hole.liu_coefficient)
        for frac in (0.25, 0.50):
            throat_pts.append(c + (frac * r_H) * n6)
        if r_b > 0.0:
            for frac in (0.75, 1.0, 1.30):
                blend_pts.append(c + (frac * r_b) * n6)
        for frac in (0.95, 1.05):
            hor_pts.append(c + (frac * r_H) * n6)
        for frac in (1.5, 2.5, 4.0):
            near_pts.append(c + (frac * r_H) * n6)
        for rad in (0.017, 0.025, 0.035):
            comp_pts.append(c + rad * n6)

    zones.append(('Z01_throat_interior', np.concatenate(throat_pts, axis=0)))
    if blend_pts:
        zones.append(('Z02_boost_blend', np.concatenate(blend_pts, axis=0)))
    zones.append(('Z03_horizon_shell', np.concatenate(hor_pts, axis=0)))
    zones.append(('Z04_near_horizon_ext', np.concatenate(near_pts, axis=0)))
    zones.append(('Z05_companion_zone', np.concatenate(comp_pts, axis=0)))

    # Z06: Inter-hole bridge & narrow prolate ordinary-axis layer (x-axis)
    bridge = []
    for x0 in (-0.5 * b, 0.0, 0.5 * b):
        for rp in (0.002, 0.010, 0.050):
            for ang in (0.31, 1.87, 3.73):
                bridge.append([x0, rp * np.cos(ang), rp * np.sin(ang)])
    for x0 in (-0.43, 0.43):
        for rp in (0.003, 0.010):
            for ang in (0.41, 2.13, 4.29):
                bridge.append([x0, rp * np.cos(ang), rp * np.sin(ang)])
    zones.append(('Z06_bridge_and_axis', np.asarray(bridge, dtype=float)))

    # Z07..Z11: Outer radial zones
    zones.append(('Z07_overlap_band', np.concatenate([r * n6 for r in (0.42, 0.45, 0.48)], axis=0)))
    zones.append(('Z08_metric_cutoff', np.concatenate([r * n6 for r in (0.50, 0.55, 0.59)], axis=0)))
    r0, rom = float(ref.r0), float(ref.r_omega)
    zones.append(('Z09_omega_transition',
                  np.concatenate([r * n6 for r in (r0 + 0.01, 0.5 * (r0 + rom), rom + 0.01)], axis=0)))
    zones.append(('Z10_slicing_transition',
                  np.concatenate([r * n6 for r in (0.84, 0.91, 0.955)], axis=0)))
    zones.append(('Z11_scri_collar',
                  np.concatenate([r * n6 for r in (0.978, 0.988, 0.995)], axis=0)))

    points = np.concatenate([pts for _, pts in zones], axis=0)
    labels = np.concatenate([np.repeat(name, len(pts)) for name, pts in zones])
    return points, labels


def spectral_tail_diagnostics(archive_path, sampler):
    """Compute core (s, z, |m|) and shell (subdomain Chebyshev, ell) modal tails."""
    with np.load(archive_path, allow_pickle=False) as data:
        core_c = np.asarray(data['core_coefficients'], dtype=float)   # (nt, ne, nm, 4)
        shell_c = np.asarray(data['shell_coefficients'], dtype=float)  # (nr_tot, nh, 4)

    # Core radial (s) and polar (z) Chebyshev tails
    core_tails = dict(
        radial_s_u=_cheb_tail_ratio_open(core_c[..., 0], axis=0),
        radial_s_W=_cheb_tail_ratio_open(core_c[..., 1:], axis=0),
        polar_z_u=_cheb_tail_ratio_open(core_c[..., 0], axis=1),
        polar_z_W=_cheb_tail_ratio_open(core_c[..., 1:], axis=1),
    )

    # Core azimuthal |m| spectrum
    modes = sampler.core.modes
    mmax = max(abs(m) for m in modes)
    m_spec_u, m_spec_W = [], []
    for am in range(mmax + 1):
        idxs = [k for k, m in enumerate(modes) if abs(m) == am]
        m_spec_u.append(float(np.max(np.abs(core_c[:, :, idxs, 0]))))
        m_spec_W.append(float(np.max(np.abs(core_c[:, :, idxs, 1:]))))
    m_tail_u = m_spec_u[-1] / max(max(m_spec_u), 1e-300)
    m_tail_W = m_spec_W[-1] / max(max(m_spec_W), 1e-300)
    core_tails['azimuth_m_u'] = m_tail_u
    core_tails['azimuth_m_W'] = m_tail_W
    core_tails['azimuth_spectrum_u'] = m_spec_u
    core_tails['azimuth_spectrum_W'] = m_spec_W

    # Shell per-subdomain Chebyshev tails
    ext = sampler.exterior
    sub_tails = []
    for dom_idx, sl in enumerate(ext.domains):
        rL = float(ext.radial_bounds[dom_idx])
        rR = float(ext.radial_bounds[dom_idx + 1])
        n_pts = int(ext.radial_points[dom_idx])
        sub_tails.append(dict(
            domain=dom_idx, r_bounds=[rL, rR], n_pts=n_pts,
            tail_u=_cheb_tail_ratio_lobatto(shell_c[sl, :, 0], axis=0),
            tail_W=_cheb_tail_ratio_lobatto(shell_c[sl, :, 1:], axis=0),
        ))

    # Shell spherical-harmonic ell spectrum (global max over all radial nodes)
    ell_arr = np.asarray(ext.ell)
    lmax = int(ext.lmax)
    ell_spec_u, ell_spec_W = [], []
    for ell in range(lmax + 1):
        mask = (ell_arr == ell)
        ell_spec_u.append(float(np.max(np.abs(shell_c[:, mask, 0]))))
        ell_spec_W.append(float(np.max(np.abs(shell_c[:, mask, 1:]))))
    ell_tail_u = ell_spec_u[-1] / max(max(ell_spec_u), 1e-300)
    ell_tail_W = ell_spec_W[-1] / max(max(ell_spec_W), 1e-300)

    return dict(
        core=core_tails,
        shell_subdomains=sub_tails,
        shell_ell_tail_u=ell_tail_u,
        shell_ell_tail_W=ell_tail_W,
        shell_ell_spectrum_u=ell_spec_u,
        shell_ell_spectrum_W=ell_spec_W,
    )


def audit_archive(archive_path: Path, output_path: Path | None = None, base_step: float = 2.5e-5):
    t0 = time.monotonic()
    sampler = BinaryCTTSampler.from_archive(archive_path, chunk_size=2048)

    # Read sibling report.json if present
    rep_path = archive_path.parent / 'report.json'
    solver_meta = {}
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        for k in ('status', 'seconds', 'unknowns', 'core_points', 'shell_points',
                  'native_weighted_linf', 'minimum_phi', 'physical_residuals'):
            if k in rep:
                solver_meta[k] = rep[k]
        solver_meta['n_newton'] = len(rep.get('history', []))

    points, labels = build_localized_zones(sampler)
    nearest_punc = np.min(
        np.stack([np.linalg.norm(points - p['center'], axis=-1) for p in sampler.free_data.punctures]),
        axis=0,
    )
    dist_scri = np.maximum(1.0 - np.linalg.norm(points, axis=-1), 1e-12)
    h_fine = np.minimum(base_step, 0.02 * np.minimum(nearest_punc, dist_scri))
    h_coarse = 2.0 * h_fine

    res_coarse = cartesian_adm_constraints(sampler, points, h_coarse)
    res_fine = cartesian_adm_constraints(sampler, points, h_fine)

    zone_stats = {}
    for zname in dict.fromkeys(labels):
        m = (labels == zname)
        H_vals = np.abs(res_fine['H'][m])
        M_vals = np.abs(res_fine['M_norm'][m])
        dH = np.max(np.abs(res_fine['H'][m] - res_coarse['H'][m]))
        dM = np.max(np.abs(res_fine['M_norm'][m] - res_coarse['M_norm'][m]))
        zone_stats[zname] = dict(
            count=int(np.sum(m)),
            H_linf=float(np.max(H_vals)),
            H_l2=float(np.sqrt(np.mean(H_vals**2))),
            M_linf=float(np.max(M_vals)),
            M_l2=float(np.sqrt(np.mean(M_vals**2))),
            fd_diff_H=float(dH),
            fd_diff_M=float(dM),
        )

    # Also separate core vs shell inside Z07_overlap_band
    ov_mask = (labels == 'Z07_overlap_band')
    ov_pts = points[ov_mask]
    ov_h = h_fine[ov_mask]
    ov_core = cartesian_adm_constraints(lambda x: sampler.physical(x, patch='core'), ov_pts, ov_h)
    ov_shell = cartesian_adm_constraints(lambda x: sampler.physical(x, patch='shell'), ov_pts, ov_h)
    zone_stats['Z07_overlap_core_only'] = dict(
        count=len(ov_pts), H_linf=float(np.max(np.abs(ov_core['H']))),
        M_linf=float(np.max(np.abs(ov_core['M_norm']))))
    zone_stats['Z07_overlap_shell_only'] = dict(
        count=len(ov_pts), H_linf=float(np.max(np.abs(ov_shell['H']))),
        M_linf=float(np.max(np.abs(ov_shell['M_norm']))))

    # Rank worst zones (excluding the core/shell-only sub-entries)
    primary_zones = [z for z in zone_stats if not z.endswith('_only')]
    top3_H = sorted(((zone_stats[z]['H_linf'], z) for z in primary_zones), reverse=True)[:3]
    top3_M = sorted(((zone_stats[z]['M_linf'], z) for z in primary_zones), reverse=True)[:3]

    overlap_rep, _ = overlap_diagnostics(sampler)
    scri_rep, _ = scri_diagnostics(sampler)
    tails = spectral_tail_diagnostics(archive_path, sampler)

    audit = dict(
        archive=str(archive_path.resolve()),
        configuration=sampler.archive_config,
        solver=solver_meta,
        global_H_linf=float(np.max(np.abs(res_fine['H']))),
        global_M_linf=float(np.max(np.abs(res_fine['M_norm']))),
        top3_H=[[z, v] for v, z in top3_H],
        top3_M=[[z, v] for v, z in top3_M],
        zones=zone_stats,
        overlap=overlap_rep,
        scri=scri_rep,
        spectral_tails=tails,
        audit_seconds=time.monotonic() - t0,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(audit, indent=2) + '\n')

    # Print concise human-readable summary
    print(f"=== AUDIT: {archive_path} ({audit['audit_seconds']:.1f}s) ===")
    if solver_meta:
        print(f"  solver: status={solver_meta.get('status')} sec={solver_meta.get('seconds', 0):.1f} "
              f"N={solver_meta.get('unknowns')} newt={solver_meta.get('n_newton')} "
              f"res={solver_meta.get('native_weighted_linf', 0):.2e}")
    print(f"  GLOBAL: max|H|={audit['global_H_linf']:.3e} (worst: {top3_H[0][1]}={top3_H[0][0]:.2e}, {top3_H[1][1]}={top3_H[1][0]:.2e})")
    print(f"          max|M|={audit['global_M_linf']:.3e} (worst: {top3_M[0][1]}={top3_M[0][0]:.2e}, {top3_M[1][1]}={top3_M[1][0]:.2e})")
    print(f"  OVERLAP: dphi={overlap_rep['phi_linf']:.2e} dW={overlap_rep['W_linf']:.2e} dAhat={overlap_rep['Ahat_linf']:.2e}")
    print(f"  SCRI+:   robin={scri_rep['outer_robin_linf']:.2e} null={scri_rep['null_normal_linf']:.2e} shear={scri_rep['leading_umbilic_shear_linf']:.2e}")
    ct = tails['core']
    print(f"  CORE TAILS: s(u={ct['radial_s_u']:.2e}, W={ct['radial_s_W']:.2e}) "
          f"z(u={ct['polar_z_u']:.2e}, W={ct['polar_z_W']:.2e}) "
          f"m(u={ct['azimuth_m_u']:.2e}, W={ct['azimuth_m_W']:.2e})")
    print(f"  SHELL TAILS: ell(u={tails['shell_ell_tail_u']:.2e}, W={tails['shell_ell_tail_W']:.2e}) "
          f"max_sub_u={max(d['tail_u'] for d in tails['shell_subdomains']):.2e} "
          f"max_sub_W={max(d['tail_W'] for d in tails['shell_subdomains']):.2e}")
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--base-step', type=float, default=2.5e-5)
    args = parser.parse_args()
    audit_archive(args.archive, args.output, args.base_step)
