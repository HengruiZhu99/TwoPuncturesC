"""Strict evolution-output readers, quality gates, and hyperboloidal diagnostics.

Consumes existing CSV/JSON/NPZ outputs produced by ``iris_foz4_hyp_bbh`` and
``tools/scri_bondi_news.py`` without modifying the evolution repository.

Coordinate and convention notes:
- ``traj.csv`` columns ``x0..z1`` are ALREADY inertial compact puncture
  positions (``x = k * X``). ``phi`` stores the dual-frame rotation angle and
  must NOT be applied again when reconstructing the orbital trajectory.
- In ``bbhk_perf_opt`` outputs, hole ``0`` / ``ah0`` starts on ``-x`` and hole
  ``1`` / ``ah1`` starts on ``+x``. This is opposite to the ``+x`` / ``-x``
  ordering used in ``TwoPuncturesC-hyp`` configuration files.
- In ``ah_akv.csv``, ``S_cw`` and ``chi_cw`` are nonnegative magnitudes. The
  aligned signed Cook--Whiting spin is recovered via ``sign(pole_z) * chi_cw``
  (or ``dot(pole, axis) * chi_cw``), kept strictly distinct from the vector
  AKV spin ``(chix, chiy, chiz)`` and ``m_chr_akv``.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


_TRAJ_COLUMNS = (
    'step', 't', 'x0', 'y0', 'z0', 'x1', 'y1', 'z1',
    'D_compact', 'D_phys', 'phi', 'expansion',
)
_DIAG_REQUIRED = ('step', 't', 'phase', 'dt', 'max_H_out', 'min_alpha', 'D_phys')
_AH_REQUIRED = (
    'step', 't', 'phase', 'id', 'found',
    'cx', 'cy', 'cz', 'cx_phys', 'cy_phys', 'cz_phys',
    'area', 'm_irr', 'm_chr_ih', 'chi_ih', 'spin_z',
    'm_christodoulou', 'max_exp', 'converged',
)
_AKV_REQUIRED = (
    'step', 't', 'phase', 'id', 'found', 'akv_ok',
    'Sx', 'Sy', 'Sz', 'S_mag', 'm_chr_akv',
    'chix', 'chiy', 'chiz', 'chi_mag',
    'S_cw', 'chi_cw', 'pole_x', 'pole_y', 'pole_z',
)


def _read_csv_rows(path: Path | str, required_cols: Sequence[str]) -> list[dict[str, str]]:
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f'Missing required CSV file: {csv_path}')
    with csv_path.open('r', newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f'Empty CSV file (no header): {csv_path}')
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise ValueError(f'CSV {csv_path} missing required columns: {missing}')
        rows = [row for row in reader if row and any(v not in (None, '') for v in row.values())]
    if not rows:
        raise ValueError(f'CSV {csv_path} contains no data rows')
    return rows


def _parse_float(row: Mapping[str, str], col: str, label: str) -> float:
    raw = row.get(col)
    if raw is None or raw == '':
        raise ValueError(f'{label}: missing value for column {col!r}')
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f'{label}: nonfinite value {raw!r} in column {col!r}')
    return val


def _parse_int(row: Mapping[str, str], col: str, label: str) -> int:
    raw = row.get(col)
    if raw is None or raw == '':
        raise ValueError(f'{label}: missing value for column {col!r}')
    return int(float(raw))


def _deduplicate_monotonic_by_time(
    times: np.ndarray,
    dt_min: float = 1.0e-9,
) -> np.ndarray:
    """Keep the latest occurrence of duplicate/overlapping restart timestamps.

    Walks backward keeping rows strictly earlier than the earliest accepted
    future time minus ``dt_min``, preserving the most recent restart branch.
    """
    if times.ndim != 1 or times.size == 0:
        raise ValueError('times must be a nonempty 1D array')
    if not np.all(np.isfinite(times)):
        raise ValueError('times contain nonfinite values')
    keep = np.zeros(times.size, dtype=bool)
    last_kept = math.inf
    for i in range(times.size - 1, -1, -1):
        ti = float(times[i])
        if ti < last_kept - dt_min:
            keep[i] = True
            last_kept = ti
    return keep


def load_diag_csv(
    path: Path | str,
    *,
    deduplicate: bool = True,
    dt_min: float = 1.0e-9,
) -> dict[str, np.ndarray]:
    """Load and validate ``diag.csv``."""
    label = str(path)
    rows = _read_csv_rows(path, _DIAG_REQUIRED)
    cols = list(rows[0].keys())
    step = np.array([_parse_int(r, 'step', label) for r in rows], dtype=np.int64)
    t = np.array([_parse_float(r, 't', label) for r in rows], dtype=np.float64)
    phase = np.array([_parse_int(r, 'phase', label) for r in rows], dtype=np.int64)
    data: dict[str, np.ndarray] = {'step': step, 't': t, 'phase': phase}
    for col in cols:
        if col in ('step', 't', 'phase'):
            continue
        vals = []
        ok = True
        for r in rows:
            raw = r.get(col)
            if raw is None or raw == '':
                ok = False
                break
            vals.append(float(raw))
        if ok:
            arr = np.asarray(vals, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f'{label}: nonfinite value detected in column {col!r}')
            data[col] = arr
    if deduplicate:
        keep = _deduplicate_monotonic_by_time(t, dt_min=dt_min)
        n_dropped = int(t.size - np.sum(keep))
        data = {k: v[keep] for k, v in data.items()}
        data['_restart_rows_dropped'] = np.array([n_dropped], dtype=np.int64)
    else:
        data['_restart_rows_dropped'] = np.array([0], dtype=np.int64)
    return data


def load_trajectory_csv(
    path: Path | str,
    *,
    require_phase1: bool = True,
    diag: Mapping[str, np.ndarray] | None = None,
    k_rel_tol: float = 1.0e-5,
    dt_min: float = 1.0e-9,
    verify_initial_ordering: bool = True,
) -> dict[str, Any]:
    """Load, deduplicate, and validate inertial puncture trajectories from ``traj.csv``.

    Returns a dictionary containing numpy arrays ``step, t, x0, x1, D_compact,
    D_phys, phi, expansion``, effective scale ``k_eff``, and metadata about
    restart deduplication and phase filtering.
    """
    label = str(path)
    rows = _read_csv_rows(path, _TRAJ_COLUMNS)
    step = np.array([_parse_int(r, 'step', label) for r in rows], dtype=np.int64)
    t = np.array([_parse_float(r, 't', label) for r in rows], dtype=np.float64)
    x0 = np.column_stack([
        [_parse_float(r, 'x0', label) for r in rows],
        [_parse_float(r, 'y0', label) for r in rows],
        [_parse_float(r, 'z0', label) for r in rows],
    ]).astype(np.float64)
    x1 = np.column_stack([
        [_parse_float(r, 'x1', label) for r in rows],
        [_parse_float(r, 'y1', label) for r in rows],
        [_parse_float(r, 'z1', label) for r in rows],
    ]).astype(np.float64)
    d_compact = np.array([_parse_float(r, 'D_compact', label) for r in rows], dtype=np.float64)
    d_phys = np.array([_parse_float(r, 'D_phys', label) for r in rows], dtype=np.float64)
    phi = np.array([_parse_float(r, 'phi', label) for r in rows], dtype=np.float64)
    expansion = np.array([_parse_float(r, 'expansion', label) for r in rows], dtype=np.float64)

    keep = _deduplicate_monotonic_by_time(t, dt_min=dt_min)
    n_dropped = int(t.size - np.sum(keep))
    step, t = step[keep], t[keep]
    x0, x1 = x0[keep], x1[keep]
    d_compact, d_phys = d_compact[keep], d_phys[keep]
    phi, expansion = phi[keep], expansion[keep]

    phase_handoff_detected = False
    phase_cutoff_t = None
    if diag is not None and 'phase' in diag and 't' in diag:
        d_phase = np.asarray(diag['phase'])
        d_t = np.asarray(diag['t'], dtype=np.float64)
        non_p1 = np.where(d_phase != 1)[0]
        if non_p1.size > 0:
            phase_handoff_detected = True
            phase_cutoff_t = float(d_t[non_p1[0]])
            if require_phase1:
                m = t < phase_cutoff_t - 1.0e-12
                if not np.any(m):
                    raise ValueError(f'{label}: no phase-1 rows remain before handoff at t={phase_cutoff_t}')
                step, t = step[m], t[m]
                x0, x1 = x0[m], x1[m]
                d_compact, d_phys = d_compact[m], d_phys[m]
                phi, expansion = phi[m], expansion[m]

    if np.any(d_phys <= 0.0) or np.any(d_compact <= 0.0):
        raise ValueError(f'{label}: nonpositive binary separation encountered')

    sep_norm = np.linalg.norm(x1 - x0, axis=1)
    d_rel_err = float(np.max(np.abs(sep_norm - d_compact) / np.maximum(d_compact, 1.0e-30)))
    if d_rel_err > max(1.0e-4, k_rel_tol):
        raise ValueError(
            f'{label}: |x1-x0| disagrees with D_compact (max rel err {d_rel_err:.3e}); '
            'positions must be inertial compact coordinates'
        )

    k_series = d_compact / d_phys
    k_eff = float(np.median(k_series))
    k_rel_spread = float(np.max(np.abs(k_series - k_eff)) / k_eff)
    if k_rel_spread > k_rel_tol:
        raise ValueError(
            f'{label}: compact-to-physical scale k=D_compact/D_phys varies by {k_rel_spread:.3e} (> {k_rel_tol:.1e})'
        )

    if verify_initial_ordering and abs(float(t[0])) <= 1.0e-6:
        if not (float(x0[0, 0]) < float(x1[0, 0])):
            raise ValueError(
                f'{label}: expected bbhk hole ordering x0[0] < x1[0] (-x / +x), '
                f'got x0={x0[0, 0]:.6g}, x1={x1[0, 0]:.6g}'
            )

    dts = np.diff(t) if t.size > 1 else np.array([], dtype=np.float64)
    return {
        'source': str(Path(path)),
        'step': step,
        't': t,
        'x0': x0,
        'x1': x1,
        'D_compact': d_compact,
        'D_phys': d_phys,
        'phi_frame': phi,
        'expansion': expansion,
        'k_eff': k_eff,
        'k_rel_spread': k_rel_spread,
        'd_compact_rel_err': d_rel_err,
        'restart_rows_dropped': n_dropped,
        'phase_handoff_detected': phase_handoff_detected,
        'phase_cutoff_t': phase_cutoff_t,
        'dt_min': float(np.min(dts)) if dts.size else 0.0,
        'dt_median': float(np.median(dts)) if dts.size else 0.0,
        'dt_max': float(np.max(dts)) if dts.size else 0.0,
    }


def _load_horizon_table(path: Path | str, required_cols: Sequence[str], flag_col: str) -> dict[str, dict[str, np.ndarray]]:
    label = str(path)
    rows = _read_csv_rows(path, required_cols)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        hid = (row.get('id') or '').strip()
        if not hid:
            raise ValueError(f'{label}: empty horizon id')
        grouped.setdefault(hid, []).append(row)

    out: dict[str, dict[str, np.ndarray]] = {}
    float_cols = [c for c in rows[0].keys() if c not in ('step', 'phase', 'id', 'found', flag_col, 'fd_box_contained')]
    for hid, hrows in sorted(grouped.items()):
        t = np.array([_parse_float(r, 't', label) for r in hrows], dtype=np.float64)
        keep = _deduplicate_monotonic_by_time(t)
        hrows = [r for r, k in zip(hrows, keep) if k]
        entry: dict[str, np.ndarray] = {
            'step': np.array([_parse_int(r, 'step', label) for r in hrows], dtype=np.int64),
            'phase': np.array([_parse_int(r, 'phase', label) for r in hrows], dtype=np.int64),
            'found': np.array([_parse_int(r, 'found', label) for r in hrows], dtype=np.int64),
            flag_col: np.array([_parse_int(r, flag_col, label) for r in hrows], dtype=np.int64),
        }
        if 'fd_box_contained' in hrows[0]:
            entry['fd_box_contained'] = np.array([_parse_int(r, 'fd_box_contained', label) for r in hrows], dtype=np.int64)
        for col in float_cols:
            if col == 't':
                entry['t'] = np.array([_parse_float(r, 't', label) for r in hrows], dtype=np.float64)
            else:
                vals = np.array([float(r[col]) if r.get(col) not in (None, '') else math.nan for r in hrows], dtype=np.float64)
                entry[col] = vals
        out[hid] = entry
    return out


def load_ah_csv(path: Path | str) -> dict[str, dict[str, np.ndarray]]:
    """Load and deduplicate ``ah.csv`` grouped by horizon id (``ah0``, ``ah1``, ...)."""
    return _load_horizon_table(path, _AH_REQUIRED, 'converged')


def load_ah_akv_csv(path: Path | str) -> dict[str, dict[str, np.ndarray]]:
    """Load and deduplicate ``ah_akv.csv`` grouped by horizon id."""
    return _load_horizon_table(path, _AKV_REQUIRED, 'akv_ok')


def load_bondi_news(bondi_dir_or_file: Path | str) -> dict[str, Any]:
    """Load Bondi-frame news and strain from ``bondi_news.npz`` or ``bondi_news.csv``."""
    target = Path(bondi_dir_or_file)
    if target.is_dir():
        npz_path = target / 'bondi_news.npz'
        csv_path = target / 'bondi_news.csv'
        summary_path = target / 'bondi_summary.json'
    elif target.suffix == '.npz':
        npz_path = target
        csv_path = target.with_name('bondi_news.csv')
        summary_path = target.with_name('bondi_summary.json')
    else:
        npz_path = target.with_name('bondi_news.npz')
        csv_path = target
        summary_path = target.with_name('bondi_summary.json')

    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as d:
            u = np.asarray(d['bondi_time'], dtype=np.float64)
            labels = [(int(ell), int(m)) for ell, m in np.asarray(d['ell_m'])]
            news = np.asarray(d['news_modes'], dtype=np.complex128)
            strain = np.asarray(d['strain_modes'], dtype=np.complex128)
            dnews = np.asarray(d['dnews_modes'], dtype=np.complex128) if 'dnews_modes' in d else None
            native_times = np.asarray(d['native_times'], dtype=np.float64) if 'native_times' in d else None
            native_time_of_u = (
                np.asarray(d['native_time_of_u'], dtype=np.float64) if 'native_time_of_u' in d else None
            )
        if u.ndim != 1 or not np.all(np.isfinite(u)) or np.any(np.diff(u) <= 0.0):
            raise ValueError(f'{npz_path}: bondi_time must be finite and strictly increasing')
        if native_times is not None:
            if (native_times.ndim != 1 or native_times.size != u.size
                    or not np.all(np.isfinite(native_times)) or np.any(np.diff(native_times) <= 0.0)):
                raise ValueError(
                    f'{npz_path}: native_times must be 1D finite, strictly increasing, and match bondi_time length'
                )
        if native_time_of_u is not None:
            if (native_time_of_u.ndim != 1 or native_time_of_u.size != u.size
                    or not np.all(np.isfinite(native_time_of_u)) or np.any(np.diff(native_time_of_u) <= 0.0)):
                raise ValueError(
                    f'{npz_path}: native_time_of_u must be 1D finite, strictly increasing, and match bondi_time length'
                )
        # Endpoint chord rate only: scri_bondi_news.py stores uniform bondi_time alongside
        # raw nonuniform native_times, so pointwise pairing u[i] vs native_times[i] is invalid.
        global_clock_rate: float | None = None
        if native_times is not None and native_times.size >= 2:
            span_nat = float(native_times[-1] - native_times[0])
            if span_nat > 0.0:
                global_clock_rate = float((u[-1] - u[0]) / span_nat)
        if global_clock_rate is None:
            n_rng = summary.get('native_time_range')
            b_rng = summary.get('bondi_time_range')
            if (isinstance(n_rng, (list, tuple)) and len(n_rng) == 2
                    and isinstance(b_rng, (list, tuple)) and len(b_rng) == 2):
                dn = float(n_rng[1]) - float(n_rng[0])
                db = float(b_rng[1]) - float(b_rng[0])
                if math.isfinite(dn) and math.isfinite(db) and dn > 0.0 and db > 0.0:
                    global_clock_rate = db / dn
        mode_N = {lm: news[:, idx] for idx, lm in enumerate(labels)}
        mode_h = {lm: strain[:, idx] for idx, lm in enumerate(labels)}
        mode_dN = {lm: dnews[:, idx] for idx, lm in enumerate(labels)} if dnews is not None else {}
        return {
            'source': str(npz_path),
            'u_B': u,
            'native_times': native_times,
            'native_time_of_u': native_time_of_u,
            'global_clock_rate': global_clock_rate,
            'news_modes': mode_N,
            'strain_modes': mode_h,
            'dnews_modes': mode_dN,
            'summary': summary,
        }

    rows = _read_csv_rows(csv_path, ('u_B', 'N22_re', 'N22_im', 'h22_re', 'h22_im'))
    u = np.array([_parse_float(r, 'u_B', str(csv_path)) for r in rows], dtype=np.float64)
    keep = _deduplicate_monotonic_by_time(u)
    rows = [r for r, k in zip(rows, keep) if k]
    u = u[keep]
    def _c(re_col: str, im_col: str) -> np.ndarray:
        return np.array([
            complex(_parse_float(r, re_col, str(csv_path)), _parse_float(r, im_col, str(csv_path)))
            for r in rows
        ], dtype=np.complex128)

    mode_N = {(2, 2): _c('N22_re', 'N22_im')}
    mode_h = {(2, 2): _c('h22_re', 'h22_im')}
    mode_dN: dict[tuple[int, int], np.ndarray] = {}
    for ell, m in ((2, 0), (4, 4)):
        if f'N{ell}{m}_re' in rows[0] and f'N{ell}{m}_im' in rows[0]:
            mode_N[(ell, m)] = _c(f'N{ell}{m}_re', f'N{ell}{m}_im')
        if f'h{ell}{m}_re' in rows[0] and f'h{ell}{m}_im' in rows[0]:
            mode_h[(ell, m)] = _c(f'h{ell}{m}_re', f'h{ell}{m}_im')
    if 'dN22_re' in rows[0] and 'dN22_im' in rows[0]:
        mode_dN[(2, 2)] = _c('dN22_re', 'dN22_im')
    global_clock_rate_csv: float | None = None
    n_rng = summary.get('native_time_range')
    b_rng = summary.get('bondi_time_range')
    if (isinstance(n_rng, (list, tuple)) and len(n_rng) == 2
            and isinstance(b_rng, (list, tuple)) and len(b_rng) == 2):
        dn = float(n_rng[1]) - float(n_rng[0])
        db = float(b_rng[1]) - float(b_rng[0])
        if math.isfinite(dn) and math.isfinite(db) and dn > 0.0 and db > 0.0:
            global_clock_rate_csv = db / dn
    return {
        'source': str(csv_path),
        'u_B': u,
        'native_times': None,
        'native_time_of_u': None,
        'global_clock_rate': global_clock_rate_csv,
        'news_modes': mode_N,
        'strain_modes': mode_h,
        'dnews_modes': mode_dN,
        'summary': summary,
    }


def extract_initial_horizon_charges(
    ah_tables: Mapping[str, Mapping[str, np.ndarray]],
    ah_akv_tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    t0_tol: float = 1.0e-6,
    axis: Sequence[float] = (0.0, 0.0, 1.0),
    require_akv: bool = False,
) -> dict[str, Any]:
    """Extract and validate step-zero (``t == 0``) charges for ``ah0`` and ``ah1``.

    Keeps spin conventions strictly separate:
    - ``chi_ih``, ``m_chr_ih``, ``m_irr`` from ``ah.csv`` (isolated-horizon coordinate rotation).
    - ``chi_cw_signed = sign(dot(pole, axis)) * chi_cw`` and ``S_cw_signed`` from ``ah_akv.csv``
      (recovering sign because native ``S_cw``/``chi_cw`` are nonnegative).
    - ``chi_akv_vec = (chix, chiy, chiz)``, ``chi_mag``, and ``m_chr_akv`` (built from vector |S|).
    """
    ref_axis = np.asarray(axis, dtype=np.float64)
    if ref_axis.shape != (3,) or not np.all(np.isfinite(ref_axis)) or np.linalg.norm(ref_axis) == 0.0:
        raise ValueError('axis must be a finite nonzero 3-vector')
    ref_axis = ref_axis / np.linalg.norm(ref_axis)

    errors: list[str] = []
    horizons: dict[str, dict[str, Any]] = {}
    if require_akv and ah_akv_tables is None:
        errors.append('ah_akv.csv is required but was not provided')

    for hid in ('ah0', 'ah1'):
        if hid not in ah_tables:
            errors.append(f'missing {hid} in ah.csv')
            continue
        tbl = ah_tables[hid]
        idx = int(np.argmin(np.abs(tbl['t'])))
        t0 = float(tbl['t'][idx])
        if abs(t0) > t0_tol:
            errors.append(f'{hid}: nearest ah.csv row is at t={t0:.6e} (> {t0_tol:.1e})')
            continue
        found = int(tbl['found'][idx])
        conv = int(tbl['converged'][idx])
        if found != 1 or conv != 1:
            errors.append(f'{hid}: ah.csv t=0 failed gate (found={found}, converged={conv})')
        cx_phys = float(tbl['cx_phys'][idx])
        cy_phys = float(tbl['cy_phys'][idx])
        cz_phys = float(tbl['cz_phys'][idx])
        m_irr = float(tbl['m_irr'][idx])
        m_chr_ih = float(tbl['m_chr_ih'][idx])
        chi_ih = float(tbl['chi_ih'][idx])
        spin_z = float(tbl['spin_z'][idx])
        area = float(tbl['area'][idx])
        max_exp = float(tbl['max_exp'][idx])
        if not all(math.isfinite(v) for v in (cx_phys, cy_phys, cz_phys, m_irr, m_chr_ih, chi_ih, spin_z, area, max_exp)):
            errors.append(f'{hid}: nonfinite ah.csv charge at t=0')
        if m_irr <= 0.0 or m_chr_ih <= 0.0 or area <= 0.0:
            errors.append(f'{hid}: nonpositive ah.csv mass/area at t=0')

        rec: dict[str, Any] = {
            'id': hid,
            't': t0,
            'step': int(tbl['step'][idx]),
            'found': found,
            'converged': conv,
            'center_phys': [cx_phys, cy_phys, cz_phys],
            'area': area,
            'm_irr': m_irr,
            'm_chr_ih': m_chr_ih,
            'chi_ih': chi_ih,
            'spin_z_ih': spin_z,
            'max_exp': max_exp,
            'akv_present': False,
        }

        if ah_akv_tables is not None:
            if hid not in ah_akv_tables:
                errors.append(f'missing {hid} in ah_akv.csv')
            else:
                at = ah_akv_tables[hid]
                aidx = int(np.argmin(np.abs(at['t'])))
                at0 = float(at['t'][aidx])
                if abs(at0) > t0_tol:
                    errors.append(f'{hid}: nearest ah_akv.csv row is at t={at0:.6e} (> {t0_tol:.1e})')
                else:
                    afound = int(at['found'][aidx])
                    akv_ok = int(at['akv_ok'][aidx])
                    if afound != 1 or akv_ok != 1:
                        errors.append(f'{hid}: ah_akv.csv t=0 failed gate (found={afound}, akv_ok={akv_ok})')
                    pole = np.array([float(at['pole_x'][aidx]), float(at['pole_y'][aidx]), float(at['pole_z'][aidx])])
                    chi_vec = np.array([float(at['chix'][aidx]), float(at['chiy'][aidx]), float(at['chiz'][aidx])])
                    S_vec = np.array([float(at['Sx'][aidx]), float(at['Sy'][aidx]), float(at['Sz'][aidx])])
                    S_cw_mag = float(at['S_cw'][aidx])
                    chi_cw_mag = float(at['chi_cw'][aidx])
                    m_chr_akv = float(at['m_chr_akv'][aidx])
                    if not (
                        np.all(np.isfinite(pole)) and np.all(np.isfinite(chi_vec))
                        and np.all(np.isfinite(S_vec))
                        and all(math.isfinite(v) for v in (S_cw_mag, chi_cw_mag, m_chr_akv))
                    ):
                        errors.append(f'{hid}: nonfinite ah_akv.csv charge at t=0')
                    pole_norm = float(np.linalg.norm(pole))
                    proj = float(np.dot(pole, ref_axis)) / pole_norm if pole_norm > 0.0 else 0.0
                    # Recover signed aligned Cook-Whiting scalar spin from pole orientation.
                    # If pole is nearly orthogonal to ref_axis, fall back to sign of dot(chi_vec, ref_axis).
                    if abs(proj) >= 1.0e-3:
                        sgn = 1.0 if proj >= 0.0 else -1.0
                    else:
                        cproj = float(np.dot(chi_vec, ref_axis))
                        sgn = 1.0 if cproj >= 0.0 else -1.0
                    S_cw_signed = sgn * S_cw_mag
                    chi_cw_signed = sgn * chi_cw_mag
                    # Separate Christodoulou mass computed consistently from CW scalar spin magnitude.
                    m_chr_cw = math.sqrt(m_irr * m_irr + (S_cw_mag * S_cw_mag) / (4.0 * m_irr * m_irr)) if m_irr > 0.0 else math.nan
                    rec.update({
                        'akv_present': True,
                        'akv_ok': akv_ok,
                        'akv_found': afound,
                        'pole': pole.tolist(),
                        'pole_dot_axis': proj,
                        'S_akv_vec': S_vec.tolist(),
                        'chi_akv_vec': chi_vec.tolist(),
                        'chi_akv_mag': float(at['chi_mag'][aidx]),
                        'm_chr_akv': m_chr_akv,
                        'S_cw_mag': S_cw_mag,
                        'chi_cw_mag': chi_cw_mag,
                        'S_cw_signed': S_cw_signed,
                        'chi_cw_signed': chi_cw_signed,
                        'm_chr_cw': m_chr_cw,
                        'gb_err': float(at['gb_err'][aidx]) if 'gb_err' in at else math.nan,
                        'eig_res': float(at['eig_res'][aidx]) if 'eig_res' in at else math.nan,
                    })
        horizons[hid] = rec

    if 'ah0' in horizons and 'ah1' in horizons:
        if not (horizons['ah0']['center_phys'][0] < horizons['ah1']['center_phys'][0]):
            errors.append(
                f'unexpected ah.csv hole ordering: ah0 x={horizons["ah0"]["center_phys"][0]:.6g} '
                f'>= ah1 x={horizons["ah1"]["center_phys"][0]:.6g}'
            )

    return {
        'passed': len(errors) == 0,
        'errors': errors,
        'reference_axis': ref_axis.tolist(),
        'horizons': horizons,
        'spin_conventions_note': (
            'chi_cw_signed uses sign(dot(pole, ref_axis))*chi_cw; m_chr_cw pairs with S_cw; '
            'm_chr_akv pairs with vector S_akv_vec; m_chr_ih/chi_ih come from ah.csv.'
        ),
    }


def evaluate_evolution_gates(
    diag: Mapping[str, np.ndarray],
    traj: Mapping[str, Any],
    *,
    ah_tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    ah_akv_tables: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    baseline_charges: Mapping[str, Any] | None = None,
    min_alpha_floor: float = 1.0e-4,
    max_H_out: float = 0.2,
    max_charge_drift: float = 5.0e-3,
    min_duration_M: float = 0.0,
    require_akv: bool = False,
) -> dict[str, Any]:
    """Evaluate numerical health, duration, and initial horizon-charge gates."""
    reasons: list[str] = []
    terminal_status = 'ok'

    t_diag = np.asarray(diag['t'], dtype=np.float64)
    t_traj = np.asarray(traj['t'], dtype=np.float64)
    min_alpha = float(np.min(diag['min_alpha']))
    max_h_out = float(np.max(diag['max_H_out']))
    t_end = float(t_traj[-1])
    min_d = float(np.min(traj['D_phys']))

    if min_alpha <= min_alpha_floor:
        terminal_status = 'invalid_evolution'
        reasons.append(f'min_alpha={min_alpha:.3e} <= floor {min_alpha_floor:.3e}')
    if max_h_out > max_H_out:
        terminal_status = 'invalid_evolution'
        reasons.append(f'max_H_out={max_h_out:.3e} > limit {max_H_out:.3e}')
    if 'min_W' in diag and float(np.min(diag['min_W'])) <= 0.0:
        terminal_status = 'invalid_evolution'
        reasons.append(f'nonpositive min_W={float(np.min(diag["min_W"])):.3e}')

    charge_report = None
    charge_drifts: dict[str, dict[str, float]] = {}
    if ah_tables is not None:
        charge_report = extract_initial_horizon_charges(
            ah_tables, ah_akv_tables, require_akv=require_akv,
        )
        if not charge_report['passed']:
            if terminal_status == 'ok':
                terminal_status = 'horizon_failure'
            reasons.extend(charge_report['errors'])
        elif baseline_charges is not None and baseline_charges.get('horizons'):
            for hid in ('ah0', 'ah1'):
                cur = charge_report['horizons'][hid]
                ref = baseline_charges['horizons'][hid]
                dm_ih = abs(cur['m_chr_ih'] - ref['m_chr_ih']) / ref['m_chr_ih']
                dc_ih = abs(cur['chi_ih'] - ref['chi_ih'])
                drift = {'rel_dm_chr_ih': dm_ih, 'abs_dchi_ih': dc_ih}
                if cur.get('akv_present') and ref.get('akv_present'):
                    dm_cw = abs(cur['m_chr_cw'] - ref['m_chr_cw']) / ref['m_chr_cw']
                    dc_cw = abs(cur['chi_cw_signed'] - ref['chi_cw_signed'])
                    drift['rel_dm_chr_cw'] = dm_cw
                    drift['abs_dchi_cw_signed'] = dc_cw
                    if dm_cw > max_charge_drift or dc_cw > max_charge_drift:
                        if terminal_status == 'ok':
                            terminal_status = 'horizon_failure'
                        reasons.append(
                            f'{hid}: AKV charge drift exceeds {max_charge_drift:.3e} '
                            f'(rel_dm_cw={dm_cw:.3e}, abs_dchi_cw={dc_cw:.3e})'
                        )
                elif dm_ih > max_charge_drift or dc_ih > max_charge_drift:
                    if terminal_status == 'ok':
                        terminal_status = 'horizon_failure'
                    reasons.append(
                        f'{hid}: IH charge drift exceeds {max_charge_drift:.3e} '
                        f'(rel_dm_ih={dm_ih:.3e}, abs_dchi_ih={dc_ih:.3e})'
                    )
                charge_drifts[hid] = drift

    if t_end < min_duration_M:
        if terminal_status == 'ok':
            terminal_status = 'insufficient_duration'
        reasons.append(f't_end={t_end:.2f} M < min_duration_M={min_duration_M:.2f} M')

    return {
        'passed': len(reasons) == 0,
        'terminal_status': terminal_status,
        'reasons': reasons,
        'metrics': {
            't_start_traj': float(t_traj[0]),
            't_end_traj': t_end,
            't_end_diag': float(t_diag[-1]),
            'n_traj_samples': int(t_traj.size),
            'min_alpha': min_alpha,
            'max_H_out': max_h_out,
            'min_D_phys': min_d,
            'phase_handoff_detected': bool(traj.get('phase_handoff_detected', False)),
            'restart_rows_dropped_traj': int(traj.get('restart_rows_dropped', 0)),
        },
        'initial_charges': charge_report,
        'charge_drifts': charge_drifts,
    }


def measure_interior_shear_diagnostic(
    sampler,
    *,
    radii: Sequence[float] = (0.25, 0.35),
    axis: Sequence[float] = (1.0, 0.0, 0.0),
    ntheta: int = 8,
    nphi: int = 16,
) -> dict[str, Any]:
    """Measure the physical interior trace-free shear projection ``S_nn``.

    Evaluates ``A_phys_ij = K_ij - (1/3) gamma_ij K = (Omega/phi^2) h_ik h_jl Ahat^{kl}``
    from a solved ``BinaryCTTSampler`` archive on spherical shells around the
    origin, projects along the ``gamma``-unit-normalized coordinate ``axis``, and
    returns summary statistics. This is a diagnostic only; no counterterm is
    applied to the initial data.
    """
    ax = np.asarray(axis, dtype=np.float64)
    if ax.shape != (3,) or not np.all(np.isfinite(ax)) or np.linalg.norm(ax) == 0.0:
        raise ValueError('axis must be a finite nonzero 3-vector')
    ax = ax / np.linalg.norm(ax)

    mu, w_mu = np.polynomial.legendre.leggauss(int(ntheta))
    phi = 2.0 * np.pi * (np.arange(int(nphi)) + 0.5) / float(nphi)
    zz, pp = np.meshgrid(mu, phi, indexing='ij')
    st = np.sqrt(np.maximum(0.0, 1.0 - zz * zz))
    dirs = np.stack((st * np.cos(pp), st * np.sin(pp), zz), axis=-1).reshape(-1, 3)
    weights = np.repeat(w_mu * (2.0 * np.pi / float(nphi)), int(nphi))
    weights = weights / np.sum(weights)

    per_radius: list[dict[str, float]] = []
    all_vals: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    for rad in radii:
        r_f = float(rad)
        if not (0.0 < r_f < 1.0):
            raise ValueError(f'sampling radius must lie in (0, 1), got {r_f}')
        pts = r_f * dirs
        data = sampler.conformal(pts)
        h = np.asarray(data['h'], dtype=np.float64)
        phi_c = np.asarray(data['phi'], dtype=np.float64)
        omega = np.asarray(data['omega'], dtype=np.float64)
        ahat_up = np.asarray(data['Ahat'], dtype=np.float64)
        ahat_cov = np.einsum('nik,njl,nkl->nij', h, h, ahat_up)
        # Physical unit vector n^i along coordinate axis: n^i = ax^i / sqrt(gamma_ab ax^a ax^b)
        # where gamma_ab = (phi^4 / omega^2) h_ab.
        h_nn = np.einsum('i,nij,j->n', ax, h, ax)
        if np.any(h_nn <= 0.0) or np.any(phi_c <= 0.0) or np.any(omega <= 0.0):
            raise ValueError(f'nonpositive metric/conformal fields encountered at r={r_f}')
        # S_nn = (Omega/phi^2) Ahat_cov_{ij} n^i n^j = (Omega^3 / phi^6) (Ahat_cov_nn / h_nn)
        a_nn_cov = np.einsum('i,nij,j->n', ax, ahat_cov, ax)
        s_nn = (omega ** 3 / phi_c ** 6) * (a_nn_cov / h_nn)
        mean_val = float(np.sum(weights * s_nn))
        rms_val = float(np.sqrt(np.sum(weights * s_nn * s_nn)))
        per_radius.append({
            'r_compact': r_f,
            'S_nn_mean': mean_val,
            'S_nn_rms': rms_val,
            'S_nn_min': float(np.min(s_nn)),
            'S_nn_max': float(np.max(s_nn)),
        })
        all_vals.append(s_nn)
        all_w.append(weights / float(len(radii)))

    cat_vals = np.concatenate(all_vals)
    cat_w = np.concatenate(all_w)
    return {
        'axis': ax.tolist(),
        'radii_compact': [float(r) for r in radii],
        'ntheta': int(ntheta),
        'nphi': int(nphi),
        'S_nn_mean': float(np.sum(cat_w * cat_vals)),
        'S_nn_rms': float(np.sqrt(np.sum(cat_w * cat_vals * cat_vals))),
        'S_nn_min': float(np.min(cat_vals)),
        'S_nn_max': float(np.max(cat_vals)),
        'per_radius': per_radius,
        'note': (
            'S_nn = n^i n^j (K_ij - (1/3) gamma_ij K) in physical orthonormal basis '
            'along declared axis; diagnostic only (no initial-data counterterm applied).'
        ),
    }
