"""Export TwoPuncturesC-hyp binary archives (native M0=1, L=3) to bbhk 24-field binary format.

24-double field order per point:
  0..5:   gt_xx, gt_xy, gt_xz, gt_yy, gt_yz, gt_zz
  6:      Wbar
  7..12:  Abar_xx, Abar_xy, Abar_xz, Abar_yy, Abar_yz, Abar_zz
  13:     Khat
  14..16: GamHat_x, GamHat_y, GamHat_z
  17:     alpha_bar
  18..20: beta_x, beta_y, beta_z
  21..23: D_x, D_y, D_z
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
from scipy.special import betainc

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from hyperboloidal_evolution_export import conformal_evolution_fields

N_FIELDS = 24
COORDS_MAGIC = b'BBHK_XYZ'
FIELDS_MAGIC = b'BBHK_HYP'


def smooth_cinf_step(z):
    """Formally C^infinity compactly supported transition from 0 (z<=0) to 1 (z>=1)."""
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros_like(z)
    out[z >= 1.0] = 1.0
    m = (z > 0.0) & (z < 1.0)
    if np.any(m):
        zm = z[m]
        a = np.exp(-1.0 / zm)
        b = np.exp(-1.0 / (1.0 - zm))
        out[m] = a / (a + b)
    return out


def evaluate_bbhk_fields(sampler, points, gauge='precollapsed-core', gauge_window=(0.45, 0.60),
                         gauge_begin_fraction=0.25, smooth_cinf=False, com_offset=None):
    """Evaluate the 24 bbhk (native M0=1, L=3) evolution fields at Cartesian compact points (..., 3)."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[-1:] != (3,):
        raise ValueError('points must have shape (..., 3)')
    if com_offset is not None:
        off = np.asarray(com_offset, dtype=float)
        if off.shape != (3,):
            raise ValueError('com_offset must have shape (3,)')
        if np.linalg.norm(off) > 0.0:
            raise ValueError(
                'Nonzero --com-offset is unsupported in rigid coordinate export: shifting '
                'compact coordinates breaks the r=1 scri+ boundary and Omega(|x|) map. '
                'Solve the initial data with shifted puncture centers instead.'
            )
    r = np.linalg.norm(pts, axis=-1)
    if np.any(~np.isfinite(r)) or np.any(r > 1.0 + 2e-14):
        raise ValueError('points lie outside compact unit ball')

    data = sampler.conformal(pts)
    geom = conformal_evolution_fields(data)
    ref = sampler.reference
    if gauge_begin_fraction is not None:
        frac = float(gauge_begin_fraction)
        if not (0.0 < frac < 1.0):
            raise ValueError('gauge_begin_fraction must lie in (0, 1)')
        ref.gauge_begin_fraction = frac
        ref.gauge_begin = ref.r0 + frac * (1.0 - ref.r0)
    gauge_ref = ref.sample(np.minimum(r, 1.0), include_vector=False)
    alpha = gauge_ref['lapse']
    direction = np.divide(pts, r[..., None], out=np.zeros_like(pts), where=r[..., None] != 0.0)
    beta = gauge_ref['shift'][..., None] * direction

    if gauge == 'precollapsed-core':
        lo, hi = gauge_window
        z = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
        F = 1.0 - (smooth_cinf_step(z) if smooth_cinf else betainc(7, 7, z))
        central = np.asarray(data['omega'])**2 / (ref.k * np.asarray(data['phi'])**2)
        alpha = alpha + F * (central - alpha)
    elif gauge != 'native':
        raise ValueError(f'unknown gauge: {gauge}')

    ti, tj = np.triu_indices(3)
    out = np.empty(pts.shape[:-1] + (N_FIELDS,), dtype=np.float64)
    out[..., 0:6] = geom['metric'][..., ti, tj]
    out[..., 6] = np.sqrt(geom['bar_chi'])
    out[..., 7:13] = geom['bar_A'][..., ti, tj]
    out[..., 13] = geom['K']
    out[..., 14:17] = geom['Lambda']
    out[..., 17] = alpha
    out[..., 18:21] = beta
    out[..., 21:24] = geom['Lambda']

    if not np.all(np.isfinite(out)) or np.any(out[..., 6] <= 0.0) or np.any(out[..., 17] <= 0.0):
        raise ValueError('nonfinite or nonpositive exported bbhk fields')
    return out


def verify_archive_convergence(archive_path):
    """Require a converged sibling report.json whose archive_sha256 matches archive_path."""
    resolved = Path(archive_path).resolve()
    if resolved.name == 'last_iterate.npz':
        raise ValueError(
            f'Refusing to export failed-solve archive {resolved} (last_iterate.npz). '
            'Pass --allow-unverified-archive only for diagnostic inspection.'
        )
    report_path = resolved.parent / 'report.json'
    if not report_path.is_file():
        raise ValueError(
            f'Missing sibling report.json next to {resolved}; cannot verify solve convergence. '
            'Pass --allow-unverified-archive only for diagnostic inspection.'
        )
    report = json.loads(report_path.read_text())
    status = report.get('status')
    if status != 'converged':
        raise ValueError(
            f'Archive {resolved} has report.json status={status!r} (failure={report.get("failure")!r}); '
            'refusing to export non-converged initial data.'
        )
    expected_name = report.get('archive_file', 'solution.npz')
    if resolved.name != expected_name:
        raise ValueError(
            f'Archive filename mismatch: {resolved.name!r} != report archive_file {expected_name!r}'
        )
    expected_sha = report.get('archive_sha256')
    if not expected_sha:
        raise ValueError(
            f'report.json next to {resolved} lacks archive_sha256 digest; cannot certify archive provenance.'
        )
    actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f'Archive SHA-256 mismatch for {resolved}: actual={actual_sha} != report={expected_sha}'
        )
    return report


def export_binary_table(archive_path, coords_in, fields_out, gauge='precollapsed-core',
                        chunk_size=32768, gauge_begin_fraction=0.25, smooth_cinf=False,
                        com_offset=None, allow_unverified_archive=False):
    if not allow_unverified_archive:
        verify_archive_convergence(archive_path)
    raw_bytes = Path(coords_in).read_bytes()
    header_size = struct.calcsize('<8sIIQ')
    magic, version, _reserved, n_points = struct.unpack('<8sIIQ', raw_bytes[:header_size])
    if magic != COORDS_MAGIC or version != 1:
        raise ValueError(f'invalid coords file header: magic={magic!r}, version={version}')
    payload = raw_bytes[header_size:]
    expected_bytes = n_points * 3 * 8
    if len(payload) != expected_bytes:
        raise ValueError(f'coords payload size mismatch: {len(payload)} != {expected_bytes}')
    coords_sha = hashlib.sha256(payload).digest()
    pts = np.frombuffer(payload, dtype='<f8').reshape(n_points, 3)

    sampler = BinaryCTTSampler.from_archive(archive_path)
    b_compact = float(abs(sampler.free_data.holes[0].center[0]) * sampler.free_data.k)
    m0 = float(sampler.reference.mass)
    L_curv = float(sampler.reference.L)

    out_arr = np.empty((n_points, N_FIELDS), dtype='<f8')
    t0 = time.monotonic()
    for start in range(0, n_points, chunk_size):
        stop = min(start + chunk_size, n_points)
        out_arr[start:stop] = evaluate_bbhk_fields(
            sampler, pts[start:stop], gauge=gauge, gauge_begin_fraction=gauge_begin_fraction,
            smooth_cinf=smooth_cinf, com_offset=com_offset)
    elapsed = time.monotonic() - t0

    header = struct.pack('<8sIIQddd32s', FIELDS_MAGIC, 1, N_FIELDS, n_points,
                         b_compact, m0, L_curv, coords_sha)
    out_path = Path(fields_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('wb') as fh:
        fh.write(header)
        out_arr.tofile(fh)
    return dict(n_points=int(n_points), b_compact=b_compact, mass=m0, curvature_radius=L_curv,
                elapsed_seconds=elapsed, coords_sha256=coords_sha.hex(),
                fields_out=str(out_path.resolve()))


def _sym6_to_3x3(v):
    mat = np.empty(v.shape[:-1] + (3, 3), dtype=np.float64)
    mat[..., 0, 0] = v[..., 0]
    mat[..., 0, 1] = mat[..., 1, 0] = v[..., 1]
    mat[..., 0, 2] = mat[..., 2, 0] = v[..., 2]
    mat[..., 1, 1] = v[..., 3]
    mat[..., 1, 2] = mat[..., 2, 1] = v[..., 4]
    mat[..., 2, 2] = v[..., 5]
    return mat


def verify_bbhk_units(archive_path):
    sampler = BinaryCTTSampler.from_archive(archive_path)
    ref = sampler.reference
    c0 = sampler.free_data.punctures[0]['center']

    # 1. Algebraic & scri+ checks across radial zones
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                     [1.0, 1.0, 1.0], [-0.4, 0.7, -0.5916079783099616]])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    interior_pts = np.vstack([
        c0 + np.array([[0.004, 0.002, -0.001], [0.009, -0.004, 0.003], [0.025, 0.015, -0.010]]),
        np.array([[0.0, 0.05, 0.02], [0.35, -0.12, 0.08], [0.45, 0.10, -0.05],
                  [0.55, 0.0, 0.0], [ref.r0, 0.0, 0.0], [ref.r_omega, 0.0, 0.0], [0.90, 0.0, 0.0]])
    ])
    scri_pts = dirs.copy()
    all_pts = np.vstack([interior_pts, scri_pts])
    f = evaluate_bbhk_fields(sampler, all_pts)

    gt = _sym6_to_3x3(f[:, 0:6])
    Wbar = f[:, 6]
    Abar = _sym6_to_3x3(f[:, 7:13])
    Khat = f[:, 13]
    alpha_bar = f[:, 17]
    beta = f[:, 18:21]

    det_err = float(np.max(np.abs(np.linalg.det(gt) - 1.0)))
    tr_err = float(np.max(np.abs(np.einsum('nij,nij->n', np.linalg.inv(gt), Abar))))
    assert det_err < 1e-14, f'det(gt) error too large: {det_err}'
    assert tr_err < 1e-13, f'tr_gt(Abar) error too large: {tr_err}'

    # Exact scri+ checks in native (M0=1, L=3) units
    L = float(ref.L)
    n_int = len(interior_pts)
    scri_W_err = float(np.max(np.abs(Wbar[n_int:] - 1.0)))
    scri_gt_err = float(np.max(np.abs(gt[n_int:] - np.eye(3))))
    scri_K_err = float(np.max(np.abs(Khat[n_int:] + 3.0 / L)))
    scri_a_err = float(np.max(np.abs(alpha_bar[n_int:] - 1.0 / L)))
    scri_b_err = float(np.max(np.abs(beta[n_int:] + scri_pts / L)))
    for name, val in [('scri_W', scri_W_err), ('scri_gt', scri_gt_err), ('scri_K', scri_K_err),
                      ('scri_alpha', scri_a_err), ('scri_beta', scri_b_err)]:
        assert val < 1e-12, f'{name} mismatch at scri+: {val}'

    # 2. Independent FD4 physical ADM constraint check on exported bbhk (M0=1, L=3) fields
    probe_pts = np.array([
        c0 + np.array([0.018, 0.008, -0.005]),
        c0 + np.array([-0.030, 0.022, 0.011]),
        np.array([0.02, 0.08, -0.04]),
        np.array([0.32, -0.18, 0.12]),
        np.array([0.52, 0.14, -0.09]),
        np.array([0.78, -0.25, 0.18]),
        np.array([0.92, 0.12, -0.08]),
    ])

    def bbhk_physical_from_export(pts):
        arr = evaluate_bbhk_fields(sampler, pts)
        r = np.linalg.norm(pts, axis=-1)
        om, _, _ = ref.omega_jets(r)
        gt_m = _sym6_to_3x3(arr[..., 0:6])
        Wb = arr[..., 6]
        Ab = _sym6_to_3x3(arr[..., 7:13])
        Kh = arr[..., 13]
        gamma = gt_m / (om * Wb)[..., None, None]**2
        K_cov = Ab / (Wb**2 * om)[..., None, None] + (1.0 / 3.0) * gamma * Kh[..., None, None]
        return dict(gamma=gamma, K_cov=K_cov)

    step = 2e-5
    obs_bbhk = cartesian_adm_constraints(bbhk_physical_from_export, probe_pts, step)
    obs_tp = cartesian_adm_constraints(sampler, probe_pts, step)
    H_diff = float(np.max(np.abs(obs_bbhk['H'] - obs_tp['H'])))
    M_diff = float(np.max(np.abs(obs_bbhk['M_norm'] - obs_tp['M_norm'])))
    max_H = float(np.max(np.abs(obs_bbhk['H'])))
    max_M = float(np.max(obs_bbhk['M_norm']))
    assert H_diff <= 1e-6 * max(1.0, max_H), f'H unit mismatch: {H_diff}'
    assert M_diff <= 1e-6 * max(1.0, max_M), f'M unit mismatch: {M_diff}'

    # 3. 200,000-point throughput benchmark
    rng = np.random.default_rng(42)
    n_bench = 200000
    raw = rng.normal(size=(n_bench, 3))
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    radii = rng.uniform(0.05, 0.999, size=(n_bench, 1))
    bench_pts = raw * radii
    # Avoid landing right on a puncture
    for p in sampler.free_data.punctures:
        d = np.linalg.norm(bench_pts - p['center'], axis=-1)
        bad = d < 0.005
        if np.any(bad):
            bench_pts[bad] += np.array([0.0, 0.02, 0.0])
    t0 = time.monotonic()
    _ = evaluate_bbhk_fields(sampler, bench_pts)
    bench_s = time.monotonic() - t0

    report = dict(
        archive=str(Path(archive_path).resolve()),
        det_gt_err=det_err,
        tr_gt_Abar_err=tr_err,
        scri_errors=dict(W=scri_W_err, gt=scri_gt_err, Khat=scri_K_err, alpha=scri_a_err, beta=scri_b_err),
        probe_max_H_bbhk=max_H,
        probe_max_M_bbhk=max_M,
        unit_parity_H_abs_diff=H_diff,
        unit_parity_M_abs_diff=M_diff,
        benchmark_200k_seconds=bench_s,
        status='PASS',
    )
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--coords-in', type=Path)
    parser.add_argument('--fields-out', type=Path)
    parser.add_argument('--gauge', choices=('precollapsed-core', 'native'), default='precollapsed-core')
    parser.add_argument('--gauge-begin-fraction', type=float, default=0.25)
    parser.add_argument('--smooth-cinf', action='store_true',
                        help='Use formally C^infinity compact transition instead of betainc(7,7)')
    parser.add_argument('--com-offset', type=str, default=None,
                        help='Optional comma-separated x,y,z compact-coordinate COM shift')
    parser.add_argument('--allow-unverified-archive', action='store_true',
                        help='Diagnostic override: allow exporting failed or unverified archives')
    parser.add_argument('--verify-bbhk-units', action='store_true')
    args = parser.parse_args()

    com_off = None
    if args.com_offset is not None:
        com_off = [float(x) for x in args.com_offset.split(',')]

    if args.verify_bbhk_units:
        verify_bbhk_units(args.archive)
    elif args.coords_in and args.fields_out:
        res = export_binary_table(
            args.archive, args.coords_in, args.fields_out,
            gauge=args.gauge, gauge_begin_fraction=args.gauge_begin_fraction,
            smooth_cinf=args.smooth_cinf, com_offset=com_off,
            allow_unverified_archive=args.allow_unverified_archive)
        print(json.dumps(res, indent=2))
    else:
        parser.error('specify either --verify-bbhk-units or both --coords-in and --fields-out')


if __name__ == '__main__':
    main()
