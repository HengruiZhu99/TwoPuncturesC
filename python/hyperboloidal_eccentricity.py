"""Hyperboloidal-aware BBH eccentricity estimation using Variable Projection.

Implements:
- Physical-time irregular-cadence orbital reconstruction ``(r, Omega, Phi)``.
- Filter-Omega-first hyperboloidal lapse-cavity suppression via zero-phase SOS
  Butterworth low-pass filtering with physical-time odd padding and passband
  gain protection (strictly prefix-only to prevent future-data leakage).
- Exact Golub--Pereyra Variable Projection (VarPro) for ``dOmega/dt``
  (Habib, Scheel & Teukolsky, PRD 111, 084059 / arXiv:2410.05531), with centered
  time parametrization, optional spin-spin 2*Omega harmonic, chirp regularization,
  full Gauss--Newton covariance propagation, and quadrature rotation to ``t_ref``.
- Secondary cross-check estimators: direct unfiltered ``Omega(t)`` VarPro,
  integrated orbital phase ``Phi(t)`` VarPro, and legacy separation fit wrapper.
- Direct ``scri+`` Bondi-frame waveform eccentricity diagnostics (Shaikh et al.,
  arXiv:2302.11257 & arXiv:2507.08345).
- Fixed-basis refitting (``basis_spec``) so quasi-Newton Broyden secants always
  compare matched windows, epochs, chirp models, and filter parameters.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.signal import butter, find_peaks, sosfiltfilt

OMEGA_R_ANCHOR_MODES = ('auto', 'trajectory', 'pn', 'free')
MEASURED_LAG_SOURCES = ('l2_omega_filt', 'xcorr_domega_filt')


def _quadrature_weights(t: np.ndarray) -> np.ndarray:
    """Trapezoidal time-spacing weights normalized to mean 1."""
    if t.size < 2:
        return np.ones_like(t, dtype=np.float64)
    w = np.empty_like(t, dtype=np.float64)
    dt = np.diff(t)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    if t.size > 2:
        w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    w = np.maximum(w, 0.0)
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 0.0 else np.ones_like(t, dtype=np.float64)


def _local_poly_eval_and_deriv(
    t: np.ndarray,
    y: np.ndarray,
    *,
    window_M: float = 12.0,
    poly_order: int = 5,
    deriv_order: int = 1,
) -> np.ndarray:
    """Evaluate local weighted polynomial derivative on possibly irregular samples.

    Supports 1D ``y[N]`` or 2D ``y[N, D]``. Uses tricube weights over a physical-time
    radius ``half_w = max(0.5 * window_M, ...)`` automatically widened when samples
    are sparse (e.g., 5 M cadence).
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    was_1d = (y.ndim == 1)
    if was_1d:
        y = y[:, None]
    n, d = y.shape
    if n < 3:
        raise ValueError('need at least 3 samples for local polynomial differentiation')
    p_base = min(int(poly_order), n - 1)
    if deriv_order < 0 or deriv_order > p_base:
        raise ValueError(f'deriv_order={deriv_order} incompatible with poly_order={p_base}')
    half_base = 0.5 * float(window_M)
    out = np.empty_like(y, dtype=np.float64)
    min_pts = max(p_base + 3, deriv_order + 4)

    for i in range(n):
        ti = float(t[i])
        dist = np.abs(t - ti)
        # Ensure sufficient support on sparse segments without crossing huge gaps unnecessarily.
        sorted_dist = np.sort(dist)
        k_req = min(n - 1, min_pts - 1)
        half = max(half_base, float(sorted_dist[k_req]) * 1.15)
        mask = dist <= half
        idx = np.where(mask)[0]
        if idx.size <= p_base:
            idx = np.argsort(dist)[: min(n, p_base + 2)]
        tau_raw = t[idx] - ti
        scale = max(float(np.max(np.abs(tau_raw))), 1.0e-12)
        tau = tau_raw / scale
        u = np.clip(dist[idx] / max(half, scale * 1.01), 0.0, 0.999999)
        w = (1.0 - u ** 3) ** 3
        sw = np.sqrt(np.maximum(w, 1.0e-12))
        deg = min(p_base, max(deriv_order, idx.size - 2))
        vander = np.vander(tau, N=deg + 1, increasing=True)
        coeffs, *_ = np.linalg.lstsq(vander * sw[:, None], y[idx] * sw[:, None], rcond=None)
        if deriv_order == 0:
            out[i] = coeffs[0]
        else:
            out[i] = coeffs[deriv_order] * (math.factorial(deriv_order) / (scale ** deriv_order))
    return out[:, 0] if was_1d else out


def butterworth_zero_phase_gain(omega: float | np.ndarray, omega_cut: float, order: int = 4) -> np.ndarray | float:
    """Amplitude response of zero-phase (forward-backward) Butterworth LP filter."""
    ratio = np.asarray(omega, dtype=np.float64) / float(omega_cut)
    gain = 1.0 / (1.0 + np.power(ratio, 2 * int(order)))
    return float(gain) if np.ndim(omega) == 0 else gain


def reconstruct_orbital_series(
    traj: Mapping[str, Any],
    *,
    deriv_window_M: float = 12.0,
    poly_order: int = 5,
) -> dict[str, np.ndarray]:
    """Reconstruct scale-invariant orbital separation, frequency, and phase from inertial ``traj``."""
    t = np.asarray(traj['t'], dtype=np.float64)
    x0 = np.asarray(traj['x0'], dtype=np.float64)
    x1 = np.asarray(traj['x1'], dtype=np.float64)
    if t.ndim != 1 or t.size < 6 or x0.shape != (t.size, 3) or x1.shape != (t.size, 3):
        raise ValueError('invalid trajectory shapes; require >= 6 samples')
    if np.any(np.diff(t) <= 0.0):
        raise ValueError('trajectory times must be strictly increasing')

    r_vec = x1 - x0
    r_mag = np.linalg.norm(r_vec, axis=1)
    if np.any(r_mag <= 0.0):
        raise ValueError('zero binary separation encountered')
    n_hat = r_vec / r_mag[:, None]

    # Choose polynomial derivative width adapted to median cadence when data are sparse.
    dt_med = float(np.median(np.diff(t)))
    eff_win = max(float(deriv_window_M), 6.0 * dt_med)
    v_vec = _local_poly_eval_and_deriv(t, r_vec, window_M=eff_win, poly_order=poly_order, deriv_order=1)
    omega_vec = np.cross(r_vec, v_vec) / (r_mag[:, None] ** 2)
    omega_mag = np.linalg.norm(omega_vec, axis=1)
    omega_norm_safe = np.maximum(omega_mag, 1.0e-30)
    L_hat = omega_vec / omega_norm_safe[:, None]
    lam_hat = np.cross(L_hat, n_hat)
    lam_norm = np.linalg.norm(lam_hat, axis=1)
    lam_hat = np.divide(lam_hat, lam_norm[:, None], out=np.zeros_like(lam_hat), where=lam_norm[:, None] > 0.0)

    # Check if orbit is nearly planar in xy; if so, unwrapped atan2 agrees closely with integral(Omega dt).
    phi_cum = np.zeros_like(t)
    dt = np.diff(t)
    phi_cum[1:] = np.cumsum(0.5 * (omega_mag[:-1] + omega_mag[1:]) * dt)
    phi_xy = np.unwrap(np.arctan2(r_vec[:, 1], r_vec[:, 0]))
    phi_xy = phi_xy - phi_xy[0]
    k_eff = float(traj.get('k_eff', 1.0))
    d_phys = np.asarray(traj['D_phys'], dtype=np.float64) if 'D_phys' in traj else r_mag / k_eff

    return {
        't': t,
        'r_vec': r_vec,
        'v_vec': v_vec,
        'r_compact': r_mag,
        'D_phys': d_phys,
        'n_hat': n_hat,
        'L_hat': L_hat,
        'lam_hat': lam_hat,
        'omega_vec': omega_vec,
        'omega': omega_mag,
        'phi_cum': phi_cum,
        'phi_xy': phi_xy,
        'deriv_window_M_used': np.array([eff_win], dtype=np.float64),
    }


def detect_relaxation_time(
    t: np.ndarray,
    omega: np.ndarray,
    *,
    default_pre_start: float = 40.0,
    default_min: float = 120.0,
    cap: float = 400.0,
) -> dict[str, float]:
    """Physical-time relaxation detector (never index-based).

    Identifies (1) ``t_pre_start`` after the sharp initial zero-shift frequency
    ramp so quadratic detrending for low-pass filtering is clean, and
    (2) ``t_min_suggested`` after the initial junk/gauge transient in smoothed
    ``|d^2 Omega / dt^2|``.
    """
    t = np.asarray(t, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    t_end = float(t[-1])
    t_pre = min(float(default_pre_start), max(float(t[0]), 0.1 * t_end))
    if t_end > 80.0:
        late_mask = t >= max(80.0, 0.4 * t_end)
        om_late = float(np.median(omega[late_mask])) if np.any(late_mask) else float(np.median(omega))
        settled = np.where((t >= 25.0) & (np.abs(omega - om_late) < 0.15 * om_late))[0]
        if settled.size > 0:
            t_pre = max(float(default_pre_start), float(t[settled[0]]))
        t_pre = min(t_pre, 80.0)

    t_min_sug = float(default_min)
    if t_end > 250.0:
        dt_u = 1.0
        tu = np.arange(max(float(t[0]), 10.0), t_end, dt_u)
        if tu.size >= 80:
            omu = np.interp(tu, t, omega)
            # Smooth out T~40M cavity before measuring secular junk decay
            om_ref = float(np.median(omu[tu >= 0.3 * t_end]))
            w_lp = min(0.05, max(0.02, 1.5 * om_ref))
            nyq = math.pi / dt_u
            if w_lp < 0.9 * nyq:
                sos = butter(4, w_lp / nyq, btype='low', output='sos')
                padlen = min(tu.size - 1, int(round(60.0 / dt_u)))
                om_s = sosfiltfilt(sos, omu, padtype='odd', padlen=padlen)
            else:
                om_s = omu
            ddom = np.abs(np.gradient(np.gradient(om_s, dt_u), dt_u))
            late = tu >= max(150.0, 0.55 * t_end)
            baseline = float(np.median(ddom[late])) if np.any(late) else float(np.median(ddom))
            thresh = max(4.0 * baseline, 1.0e-7)
            # Find last time in [0, cap] above threshold, then add small safety margin.
            early = (tu <= min(cap, 0.5 * t_end)) & (ddom > thresh)
            if np.any(early):
                t_last_bad = float(tu[np.where(early)[0][-1]])
                t_min_sug = max(float(default_min), min(float(cap), t_last_bad + 20.0))

    return {
        't_pre_start': float(t_pre),
        't_min_suggested': float(t_min_sug),
    }


def preprocess_hyperboloidal_omega(
    t: np.ndarray,
    omega: np.ndarray,
    *,
    t_pre_start: float = 40.0,
    t_prefix_end: float | None = None,
    dt_uniform: float = 0.5,
    cutoff_factor: float = 1.55,
    omega_cut_override: float | None = None,
    filter_order: int = 4,
    pad_M: float = 180.0,
    cavity_band: tuple[float, float] = (0.10, 0.25),
    omega_ref_override: float | None = None,
    deriv_window_M: float = 10.0,
    deriv_poly_order: int = 4,
) -> dict[str, Any]:
    """Filter ``Omega(t)`` BEFORE differentiating to reject hyperboloidal cavity lines.

    Strictly operates on the prefix ``[t_pre_start, t_prefix_end]`` so pilot
    truncation tests cannot leak future data.
    """
    t = np.asarray(t, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    t_hi = float(t[-1]) if t_prefix_end is None else min(float(t[-1]), float(t_prefix_end))
    mask = (t >= float(t_pre_start)) & (t <= t_hi)
    if np.sum(mask) < 20:
        raise ValueError(f'insufficient samples in prefix [{t_pre_start}, {t_hi}] for filtering')
    tp = t[mask]
    omp = omega[mask]

    dt_u = float(dt_uniform)
    n_u = int(math.floor((float(tp[-1]) - float(tp[0])) / dt_u)) + 1
    if n_u < 64:
        dt_u = max((float(tp[-1]) - float(tp[0])) / 256.0, 0.1)
        n_u = int(math.floor((float(tp[-1]) - float(tp[0])) / dt_u)) + 1
    tu = float(tp[0]) + np.arange(n_u, dtype=np.float64) * dt_u
    if tu[-1] > tp[-1]:
        tu[-1] = float(tp[-1])
    omu = np.interp(tu, tp, omp)

    # Estimate secular orbital frequency on settled portion of prefix.
    om_mask = tu >= min(max(100.0, float(tu[0])), float(tu[0]) + 0.5 * (float(tu[-1]) - float(tu[0])))
    om_bar = float(omega_ref_override) if omega_ref_override is not None else float(np.median(omu[om_mask]))
    if not math.isfinite(om_bar) or om_bar <= 0.0:
        raise ValueError('invalid mean orbital frequency during preprocessing')

    # Quadratic detrend on prefix only (prevents endpoint step before FFT and filtering).
    t_mid = 0.5 * (float(tu[0]) + float(tu[-1]))
    t_half = max(0.5 * (float(tu[-1]) - float(tu[0])), 1.0)
    tau = (tu - t_mid) / t_half
    p2 = np.polyfit(tau, omu, 2)
    trend = np.polyval(p2, tau)
    det = omu - trend

    # Spectral seeding and cavity-band diagnostic via Hamming-windowed zero-padded FFT.
    win = np.hamming(det.size)
    n_pad = 8192
    sig_pad = np.pad(det * win, (n_pad, n_pad))
    freqs = np.fft.rfftfreq(sig_pad.size, d=dt_u) * 2.0 * math.pi
    amp = np.abs(np.fft.rfft(sig_pad))
    # Normalize amplitude spectrum consistently for band RMS comparison.
    amp_norm = amp / max(float(np.sum(win)), 1.0)

    orb_band = (freqs >= 0.50 * om_bar) & (freqs <= 1.35 * om_bar)
    cav_band = (freqs >= float(cavity_band[0])) & (freqs <= float(cavity_band[1]))
    orb_rms = float(np.sqrt(np.mean(amp_norm[orb_band] ** 2))) if np.any(orb_band) else 0.0
    cav_rms = float(np.sqrt(np.mean(amp_norm[cav_band] ** 2))) if np.any(cav_band) else 0.0
    cav_peak = float(np.max(amp_norm[cav_band])) if np.any(cav_band) else 0.0
    orb_peak = float(np.max(amp_norm[orb_band])) if np.any(orb_band) else 0.0

    # Peak search for eccentricity frequency seed in [0.50, 1.35] * om_bar.
    b_idx = np.where(orb_band)[0]
    w_seed = None
    peak_idx = None
    if b_idx.size >= 5:
        pks, _ = find_peaks(amp_norm[b_idx])
        if pks.size > 0:
            global_max = float(np.max(amp_norm[1:])) if amp_norm.size > 1 else 0.0
            cand = b_idx[pks]
            # Pick strongest peak in the orbital band (even if cavity peak dominates globally).
            best_pk = int(cand[int(np.argmax(amp_norm[cand]))])
            if amp_norm[best_pk] >= 0.02 * max(global_max, 1.0e-30):
                w_seed = float(freqs[best_pk])
                peak_idx = best_pk

    # Passband-protected cutoff frequency selection.
    if omega_cut_override is not None:
        w_cut = float(omega_cut_override)
        w_cut_source = 'override'
    else:
        w_cut = float(cutoff_factor) * om_bar
        w_cut_source = 'default_factor'
        if peak_idx is not None and w_seed is not None:
            post = np.arange(peak_idx + 1, amp_norm.size - 1)
            mins = post[(amp_norm[post] < amp_norm[post - 1]) & (amp_norm[post] <= amp_norm[post + 1])]
            if mins.size > 0:
                w_min = float(freqs[int(mins[0])])
                if (1.20 * om_bar <= w_min <= 1.65 * om_bar
                        and butterworth_zero_phase_gain(w_seed, w_min, order=filter_order) > 0.98):
                    w_cut = w_min
                    w_cut_source = 'first_post_peak_min'

    nyq = math.pi / dt_u
    wn = min(0.95, max(1.0e-5, w_cut / nyq))
    sos = butter(int(filter_order), wn, btype='low', output='sos')
    padlen = min(det.size - 1, max(18, int(round(float(pad_M) / dt_u))))
    det_filt = sosfiltfilt(sos, det, padtype='odd', padlen=padlen)
    om_filt = det_filt + trend

    # Differentiate AFTER filtering using short local polynomial fit.
    dom_filt = _local_poly_eval_and_deriv(
        tu, om_filt, window_M=deriv_window_M, poly_order=deriv_poly_order, deriv_order=1,
    )
    # Also differentiate raw uniform omega strictly for cavity diagnostic reporting.
    dom_raw_rms = float(np.sqrt(np.mean(np.gradient(omu - trend, dt_u) ** 2)))
    dom_filt_rms = float(np.sqrt(np.mean(np.gradient(det_filt, dt_u) ** 2)))

    return {
        't': tu,
        'omega_raw': omu,
        'omega_filt': om_filt,
        'domega_filt': dom_filt,
        'dt_uniform': dt_u,
        't_pre_start': float(tu[0]),
        't_prefix_end': float(tu[-1]),
        'omega_bar': om_bar,
        'omega_seed': w_seed,
        'omega_cut': w_cut,
        'omega_cut_source': w_cut_source,
        'filter_order': int(filter_order),
        'pad_M': float(pad_M),
        'padlen_samples': int(padlen),
        'cavity_band': list(cavity_band),
        'cavity_rms': cav_rms,
        'orbital_rms': orb_rms,
        'cavity_to_orbital_rms': cav_rms / max(orb_rms, 1.0e-30),
        'cavity_to_orbital_peak': cav_peak / max(orb_peak, 1.0e-30),
        'domega_raw_detrend_rms': dom_raw_rms,
        'domega_filt_detrend_rms': dom_filt_rms,
        'gain_at_seed': (
            float(butterworth_zero_phase_gain(w_seed, w_cut, order=filter_order))
            if w_seed is not None else None
        ),
        'gain_at_2omega': float(butterworth_zero_phase_gain(2.0 * om_bar, w_cut, order=filter_order)),
        'gain_at_cavity_40M': float(butterworth_zero_phase_gain(2.0 * math.pi / 40.0, w_cut, order=filter_order)),
    }


def varpro_solve(
    t: np.ndarray,
    y: np.ndarray,
    basis_and_derivs_fn: Callable[[np.ndarray], tuple[np.ndarray, list[np.ndarray]]],
    x0: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]],
    *,
    weights: np.ndarray | None = None,
    rcond: float = 1.0e-11,
    max_nfev: int = 200,
    ftol: float = 1.0e-11,
    xtol: float = 1.0e-11,
    gtol: float = 1.0e-11,
) -> dict[str, Any]:
    """Exact Golub--Pereyra Variable Projection for separable nonlinear least squares.

    Minimizes ``|| W^{1/2} (Phi(q) beta - y) ||_2^2`` over ``q`` and ``beta`` by
    analytically eliminating ``beta`` via column-normalized thin SVD and supplying
    the exact Golub--Pereyra Jacobian to ``scipy.optimize.least_squares(..., method='trf')``.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t.ndim != 1 or y.shape != t.shape:
        raise ValueError('t and y must be matching 1D arrays')
    if weights is None:
        sw = np.ones_like(t, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != t.shape or np.any(~np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError('weights must be finite and nonnegative')
        sw = np.sqrt(w)
    yw = sw * y
    q0 = np.asarray(x0, dtype=np.float64)
    lb = np.asarray(bounds[0], dtype=np.float64)
    ub = np.asarray(bounds[1], dtype=np.float64)
    q0 = np.clip(q0, lb + 1.0e-12 * np.maximum(1.0, np.abs(lb)), ub - 1.0e-12 * np.maximum(1.0, np.abs(ub)))

    def _eval_state(q: np.ndarray):
        phi, dphis = basis_and_derivs_fn(q)
        phi_w = sw[:, None] * phi
        col_norms = np.linalg.norm(phi_w, axis=0)
        safe_norms = np.where(col_norms > 1.0e-30, col_norms, 1.0)
        phi_hat = phi_w / safe_norms[None, :]
        u, s, vt = np.linalg.svd(phi_hat, full_matrices=False)
        keep = s > rcond * max(float(s[0]), 1.0e-30)
        if not np.all(keep):
            s_inv = np.where(keep, 1.0 / np.maximum(s, 1.0e-30), 0.0)
        else:
            s_inv = 1.0 / s
        c_hat = vt.T @ (s_inv * (u.T @ yw))
        beta = c_hat / safe_norms
        resid = phi_w @ beta - yw
        return phi_w, dphis, safe_norms, u, s, vt, s_inv, keep, beta, resid

    def _residual(q: np.ndarray) -> np.ndarray:
        return _eval_state(q)[-1]

    def _jacobian(q: np.ndarray) -> np.ndarray:
        phi_w, dphis, safe_norms, u, _s, vt, s_inv, keep, beta, resid = _eval_state(q)
        u_k = u[:, keep]
        v_k = vt[keep, :].T
        s_inv_k = s_inv[keep]
        j_vp = np.empty((t.size, q.size), dtype=np.float64)
        for k, dphi in enumerate(dphis):
            dphi_w = sw[:, None] * dphi
            # Term 1: P^perp (dPhi_w beta)
            db = dphi_w @ beta
            term1 = db - u_k @ (u_k.T @ db)
            # Term 2: -(Phi_w^+)^T (dPhi_w^T resid) with resid = Phi_w beta - y_w
            g = (dphi_w.T @ resid) / safe_norms
            term2 = u_k @ (s_inv_k * (v_k.T @ g))
            j_vp[:, k] = term1 - term2
        return j_vp

    sol = least_squares(
        _residual,
        q0,
        jac=_jacobian,
        bounds=(lb, ub),
        method='trf',
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_nfev=max_nfev,
    )

    phi_w, dphis, safe_norms, _u, s, _vt, _s_inv, keep, beta, resid = _eval_state(sol.x)
    n_obs = t.size
    n_lin = beta.size
    n_nl = sol.x.size
    dof = max(1, n_obs - (n_lin + n_nl))
    rss = float(np.dot(resid, resid))
    s2 = rss / float(dof)

    # Full Gauss-Newton covariance over [beta, q] using column-scaled design for stability.
    dcols = [sw[:, None] * dphi @ beta for dphi in dphis]
    j_full = np.column_stack([phi_w] + dcols) if dcols else phi_w
    j_norms = np.linalg.norm(j_full, axis=0)
    j_safe = np.where(j_norms > 1.0e-30, j_norms, 1.0)
    j_hat = j_full / j_safe[None, :]
    _, sj, vtj = np.linalg.svd(j_hat, full_matrices=False)
    sj_inv = np.where(sj > 1.0e-12 * max(float(sj[0]), 1.0e-30), 1.0 / np.maximum(sj, 1.0e-30), 0.0)
    cov_hat = (vtj.T * (sj_inv * sj_inv)) @ vtj
    cov_full = s2 * cov_hat / np.outer(j_safe, j_safe)
    cond_phi = float(s[0] / s[-1]) if s[-1] > 0.0 else math.inf

    return {
        'q': sol.x.copy(),
        'beta': beta,
        'residual': resid,
        'rss': rss,
        'rms': float(np.sqrt(rss / max(1, n_obs))),
        'dof': dof,
        'cov_full': cov_full,
        'cov_beta': cov_full[:n_lin, :n_lin],
        'cond_phi': cond_phi,
        'rank_phi': int(np.sum(keep)),
        'success': bool(sol.success),
        'status': int(sol.status),
        'message': str(sol.message),
        'nfev': int(sol.nfev),
    }


def _rotate_quadratures(
    c_c_m: float,
    c_s_m: float,
    cov_m: np.ndarray,
    omega_m: float,
    omega_dot: float,
    t_m: float,
    t_ref: float,
    var_omega_m: float = 0.0,
) -> tuple[float, float, np.ndarray, float]:
    """Rotate centered quadratures ``C_c cos(theta_m) + C_s sin(theta_m)`` to ``t_ref``."""
    dt_ref = float(t_ref) - float(t_m)
    dtheta = float(omega_m) * dt_ref + 0.5 * float(omega_dot) * dt_ref * dt_ref
    cd, sd = math.cos(dtheta), math.sin(dtheta)
    R = np.array([[cd, sd], [-sd, cd]], dtype=np.float64)
    c_ref = R @ np.array([float(c_c_m), float(c_s_m)], dtype=np.float64)
    cov_ref = R @ np.asarray(cov_m, dtype=np.float64) @ R.T
    if var_omega_m > 0.0 and dt_ref != 0.0:
        # First-order phase-projection variance from uncertainty in omega_m.
        d_vec = dt_ref * np.array([c_ref[1], -c_ref[0]], dtype=np.float64)
        cov_ref = cov_ref + float(var_omega_m) * np.outer(d_vec, d_vec)
    omega_ref = float(omega_m) + float(omega_dot) * dt_ref
    return float(c_ref[0]), float(c_ref[1]), cov_ref, omega_ref


def _quadrature_amp_sigma(c_c: float, c_s: float, cov: np.ndarray) -> tuple[float, float, float]:
    """Return ``(amp, sigma_amp, phi_ref)`` for ``C_c cos(psi) + C_s sin(psi) = amp cos(psi + phi_ref)``."""
    amp = math.hypot(c_c, c_s)
    phi_ref = math.atan2(-c_s, c_c)
    if amp > 0.0:
        grad = np.array([c_c / amp, c_s / amp], dtype=np.float64)
        var = max(0.0, float(grad @ cov @ grad))
    else:
        var = max(0.0, 0.5 * float(np.trace(cov)))
    return amp, math.sqrt(var), phi_ref


def _domega_rr_pn(eta: float, M: float, omega_bar: float) -> float:
    return (96.0 / 5.0) * float(eta) * (float(M) ** (5.0 / 3.0)) * (float(omega_bar) ** (11.0 / 3.0))


def _domega_r_rr_pn(eta: float, M: float, omega_bar: float) -> float:
    """1PN radial-frequency chirp ``d(omega_r)/dt = d(Omega_sec)/dt * (1 - 5*(M*Omega)^(2/3))``."""
    x_pn = (float(M) * float(omega_bar)) ** (2.0 / 3.0)
    return _domega_rr_pn(eta, M, omega_bar) * max(0.15, 1.0 - 5.0 * x_pn)


def _remove_complex_dc_offset(
    u: np.ndarray,
    z: np.ndarray,
    *,
    u_lo: float = 120.0,
    u_hi: float | None = None,
    max_iter: int = 15,
) -> tuple[np.ndarray, complex, int]:
    """Iteratively subtract phase-weighted integer-cycle complex DC offset from ``N_{22}``.

    A single pass leaves ~50% of a constant offset ``c_0`` behind because weighting by
    ``d(-arg(A e^{-i theta} + c_0))`` correlates with the offset phase. Iterating converges
    to machine precision.
    """
    u = np.asarray(u, dtype=np.float64)
    z_cur = np.asarray(z, dtype=np.complex128).copy()
    hi = float(u[-1]) if u_hi is None else float(u_hi)
    m = (u >= float(u_lo)) & (u <= hi)
    if np.sum(m) < 10:
        return z_cur, 0.0 + 0.0j, 0
    c_tot = 0.0 + 0.0j
    n_cyc_last = 0
    for _ in range(max(1, int(max_iter))):
        zw = z_cur[m]
        ph = np.unwrap(-np.angle(zw))
        if abs(float(ph[-1]) - float(ph[0])) < 2.0 * math.pi:
            break
        if float(ph[-1]) < float(ph[0]):
            ph = -ph
        n_cyc = int(math.floor((float(ph[-1]) - float(ph[0])) / (2.0 * math.pi)))
        if n_cyc < 1:
            break
        n_cyc_last = n_cyc
        ph_end = float(ph[0]) + n_cyc * 2.0 * math.pi
        mc = ph <= ph_end + 1.0e-12
        if np.sum(mc) < 6:
            break
        dph = np.maximum(np.gradient(ph[mc]), 0.0)
        wsum = float(np.sum(dph))
        if not math.isfinite(wsum) or wsum <= 0.0:
            break
        c_step = complex(np.sum(zw[mc] * dph) / wsum)
        if not (math.isfinite(c_step.real) and math.isfinite(c_step.imag)):
            break
        z_cur -= c_step
        c_tot += c_step
        ref_scale = float(np.median(np.abs(z_cur[m])))
        if abs(c_step) <= 1.0e-12 * max(ref_scale, 1.0e-30):
            break
    return z_cur, c_tot, n_cyc_last


def _project_out_2omega_from_omega(
    t: np.ndarray,
    om: np.ndarray,
    phi_N: np.ndarray,
    *,
    t_lo: float,
    t_hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project out residual ``2*Omega_orb`` oscillation from ``omega_N`` using ``phi_N``.

    Jointly fits a quadratic secular baseline and ``[cos(phi_N), sin(phi_N),
    tau*cos(phi_N), tau*sin(phi_N)]`` on ``[t_lo, t_hi]``, then subtracts only the
    four ``2*Omega_orb`` harmonic columns for ``t >= t_lo`` (leaving ``t < t_lo``
    untouched to avoid polynomial extrapolation).
    """
    t = np.asarray(t, dtype=np.float64)
    om = np.asarray(om, dtype=np.float64)
    phi_N = np.asarray(phi_N, dtype=np.float64)
    mask = (t >= float(t_lo)) & (t <= float(t_hi))
    if np.sum(mask) < 24:
        return om.copy(), np.zeros(4, dtype=np.float64)
    if abs(float(phi_N[mask][-1]) - float(phi_N[mask][0])) < 4.0 * math.pi:
        return om.copy(), np.zeros(4, dtype=np.float64)
    t_mid = 0.5 * (float(t_lo) + float(t_hi))
    t_half = max(0.5 * (float(t_hi) - float(t_lo)), 1.0)
    tau_m = (t[mask] - t_mid) / t_half
    c_m = np.cos(phi_N[mask])
    s_m = np.sin(phi_N[mask])
    X_m = np.column_stack([
        np.ones_like(tau_m), tau_m, tau_m ** 2,
        c_m, s_m, tau_m * c_m, tau_m * s_m,
    ])
    beta, *_ = np.linalg.lstsq(X_m, om[mask], rcond=None)
    coef = np.asarray(beta[3:], dtype=np.float64)
    if not np.all(np.isfinite(coef)):
        return om.copy(), np.zeros(4, dtype=np.float64)
    out = om.copy()
    apply_mask = t >= float(t_lo)
    tau_a = (t[apply_mask] - t_mid) / t_half
    c_a = np.cos(phi_N[apply_mask])
    s_a = np.sin(phi_N[apply_mask])
    X_harm = np.column_stack([c_a, s_a, tau_a * c_a, tau_a * s_a])
    out[apply_mask] -= X_harm @ coef
    return out, coef


def _estimate_secular_omega_dot_r(
    t: np.ndarray,
    omega_filt: np.ndarray,
    om_bar: float,
    *,
    M: float = 1.0,
    eta: float = 0.25,
) -> float:
    """Estimate secular radial-frequency chirp from measured ``dOmega_sec/dt`` on the fit window.

    Uses ``[1, t - t_m, cos(w_pn*(t - t_m)), sin(w_pn*(t - t_m))]`` linear regression to
    separate secular inspiral slope from the eccentric oscillation, clamps to
    ``[0, 1.5 * _domega_rr_pn]``, and scales by the 1PN factor ``max(0.15, 1 - 5*(M*Omega)^(2/3))``.
    Returns ``0.0`` automatically for constant-frequency or conservative orbits.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(omega_filt, dtype=np.float64)
    if t.size < 16 or float(t[-1] - t[0]) <= 0.0:
        return 0.0
    t_m = 0.5 * (float(t[0]) + float(t[-1]))
    dt_m = t - t_m
    x_pn = (float(M) * float(om_bar)) ** (2.0 / 3.0)
    w_pn = float(om_bar) * max(0.55, min(1.0, 1.0 - 3.0 * x_pn))
    th = w_pn * dt_m
    span = float(t[-1] - t[0])
    T_r_est = 2.0 * math.pi / max(w_pn, 1.0e-30)
    if span >= 0.8 * T_r_est:
        X = np.column_stack([np.ones_like(dt_m), dt_m, np.cos(th), np.sin(th)])
    else:
        X = np.column_stack([np.ones_like(dt_m), dt_m])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    slope = float(coef[1]) if math.isfinite(float(coef[1])) else 0.0
    dom_rr = _domega_rr_pn(eta, M, om_bar)
    dom_sec = max(0.0, min(1.5 * dom_rr, slope))
    return float(dom_sec * max(0.15, 1.0 - 5.0 * x_pn))


def pn_radial_frequency(
    omega: float,
    *,
    M: float = 1.0,
    eta: float = 0.25,
    masses: Sequence[float] | None = None,
    spins: Sequence[Sequence[float]] | None = None,
) -> tuple[float, str]:
    """Radial epicyclic frequency of the 3.5PN ADM circular orbit whose orbital frequency is ``omega``.

    Evaluating the periastron ratio at the *measured* secular ``Omega`` (rather than at the
    coordinate separation ``D0``) keeps the result independent of the radial gauge.
    ``spins`` are dimensionless and expressed in the orbital triad ``(n, lam, L)``.
    Falls back to the 1PN ratio when the 3.5PN inversion has no root (e.g. unphysical input).
    """
    from hyperboloidal_orbit_control import compute_adm_3p5pn_response

    if masses is not None:
        m1, m2 = float(masses[0]), float(masses[1])
    else:
        delta = math.sqrt(max(0.0, 1.0 - 4.0 * float(eta)))
        m1, m2 = 0.5 * float(M) * (1.0 + delta), 0.5 * float(M) * (1.0 - delta)
    c1, c2 = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) if spins is None else (spins[0], spins[1])
    M_tot = m1 + m2
    m_om = M_tot * float(omega)
    x_pn = m_om ** (2.0 / 3.0)

    def _response(r0: float) -> dict[str, Any]:
        return compute_adm_3p5pn_response(m1, m2, c1, c2, r0 * M_tot)

    try:
        r_newt = 1.0 / x_pn
        r0 = brentq(lambda r: _response(r)['M_Omega_H'] - m_om, 0.75 * r_newt, 1.10 * r_newt, xtol=1.0e-6 * r_newt)
        return float(_response(r0)['M_omega_H']) / M_tot, 'adm-3p5pn'
    except ValueError:
        return float(omega) * max(0.55, min(1.0, 1.0 - 3.0 * x_pn)), '1pn'


def _secular_omega_and_pn_radial(
    t: np.ndarray,
    omega_filt: np.ndarray,
    om_bar: float,
    *,
    M: float,
    eta: float,
    masses: Sequence[float] | None,
    spins: Sequence[Sequence[float]] | None,
) -> tuple[float, float, str]:
    """Secular ``Omega`` at the window midpoint and its 3.5PN ``omega_r``.

    The eccentric oscillation is fitted jointly with the secular trend; over the
    ~1.4 radial periods of a 750 M pilot a bare polynomial would absorb part of it
    and bias ``Omega_sec`` by ~1%.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(omega_filt, dtype=np.float64)
    dt_m = t - 0.5 * (float(t[0]) + float(t[-1]))
    span = float(t[-1] - t[0])
    om_sec = float(om_bar)
    w_pn, src = pn_radial_frequency(om_sec, M=M, eta=eta, masses=masses, spins=spins)
    for _ in range(3):
        cols = [np.ones_like(dt_m), dt_m]
        if span * w_pn >= 0.8 * 2.0 * math.pi:
            cols.extend([np.cos(w_pn * dt_m), np.sin(w_pn * dt_m)])
        coef, *_ = np.linalg.lstsq(np.column_stack(cols), y, rcond=None)
        if not (math.isfinite(float(coef[0])) and 0.8 * om_bar <= float(coef[0]) <= 1.2 * om_bar):
            break
        converged = abs(float(coef[0]) - om_sec) < 1.0e-7 * om_bar
        om_sec = float(coef[0])
        w_pn, src = pn_radial_frequency(om_sec, M=M, eta=eta, masses=masses, spins=spins)
        if converged:
            break
    return om_sec, w_pn, src


def _trajectory_omega_r_scale(
    traj: Mapping[str, Any],
    *,
    t_prefix_end: float,
    M: float,
    eta: float,
    masses: Sequence[float] | None,
    spins: Sequence[Sequence[float]] | None,
    trim_right_M: float = 60.0,
    e_min: float = 5.0e-3,
    max_res_over_amp: float = 0.25,
    max_pn_deviation: float = 0.03,
) -> dict[str, Any]:
    """Ratio ``omega_r,traj / omega_r,3.5PN`` over the full settled trajectory, with a resolution gate.

    A ratio at the trajectory's own epoch transfers to any other window through the 3.5PN map,
    so the longest clean trajectory window is used rather than the (shorter) news window.

    ``well_resolved`` requires an eccentricity signal well above the lapse-cavity residual and
    consistency with 3.5PN. A trajectory ``omega_r`` that fails either test drifts by 2-20%
    between trials and is a worse anchor than 3.5PN itself.
    """
    try:
        orb = reconstruct_orbital_series(traj)
        m_pfx = orb['t'] <= float(t_prefix_end)
        relax = detect_relaxation_time(orb['t'][m_pfx], orb['omega'][m_pfx])
        pre = preprocess_hyperboloidal_omega(
            orb['t'], orb['omega'], t_pre_start=relax['t_pre_start'], t_prefix_end=t_prefix_end,
        )
        lo = max(relax['t_min_suggested'], float(pre['t'][0]) + 40.0)
        hi = float(pre['t'][-1]) - max(40.0, float(trim_right_M))
        m = (pre['t'] >= lo) & (pre['t'] <= hi)
        if np.sum(m) < 25:
            return {'well_resolved': False, 'reason': 'trajectory window too short'}
        tw = pre['t'][m]
        _, w_pn, _ = _secular_omega_and_pn_radial(
            tw, pre['omega_filt'][m], pre['omega_bar'], M=M, eta=eta, masses=masses, spins=spins,
        )
        wd = _estimate_secular_omega_dot_r(tw, pre['omega_filt'][m], pre['omega_bar'], M=M, eta=eta)
        fit = fit_omega_dot_varpro(
            tw, pre['domega_filt'][m], pre['omega_bar'], M=M, eta=eta, omega_seed=pre['omega_seed'],
            include_chirp=wd > 1.0e-8, omega_dot_fixed=(wd if wd > 1.0e-8 else None),
            filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        )
    except ValueError as exc:
        return {'well_resolved': False, 'reason': f'trajectory fit unavailable: {exc}'}
    scale = float(fit['omega_r']) / w_pn
    reasons = []
    if not fit['success']:
        reasons.append('fit_failed')
    if fit['n_radial_periods'] < 1.2:
        reasons.append(f'periods={fit["n_radial_periods"]:.2f}')
    if fit['e_omega'] < e_min:
        reasons.append(f'e={fit["e_omega"]:.2e}')
    if fit['res_over_amp'] > max_res_over_amp:
        reasons.append(f'res_over_amp={fit["res_over_amp"]:.2f}')
    if abs(scale - 1.0) > max_pn_deviation:
        reasons.append(f'pn_deviation={scale - 1.0:+.3f}')
    return {
        'well_resolved': not reasons,
        'reason': ', '.join(reasons) if reasons else None,
        'scale': scale,
        'omega_r': float(fit['omega_r']),
        'e_omega': float(fit['e_omega']),
        'res_over_amp': float(fit['res_over_amp']),
        't_min': float(tw[0]),
        't_max': float(tw[-1]),
    }


def _resolve_omega_r_anchor(
    t: np.ndarray,
    omega_filt: np.ndarray,
    om_bar: float,
    *,
    mode: str,
    scale: float | None,
    rel_sigma: float,
    traj: Mapping[str, Any] | None,
    t_prefix_end: float,
    M: float,
    eta: float,
    masses: Sequence[float] | None,
    spins: Sequence[Sequence[float]] | None,
) -> dict[str, Any] | None:
    """Build the ``omega_r`` anchor ``scale * omega_r,3.5PN(Omega_sec)`` at the window midpoint.

    ``scale`` (a value locked on an earlier high-eccentricity trial) takes precedence. Otherwise
    ``mode='auto'`` uses the trajectory calibration when it is well resolved and pure 3.5PN when
    it is not; ``'trajectory'`` requires the former and ``'pn'`` the latter. ``'free'`` returns ``None``.
    """
    if mode not in OMEGA_R_ANCHOR_MODES:
        raise ValueError(f'omega_r_anchor must be one of {OMEGA_R_ANCHOR_MODES}, got {mode!r}')
    if mode == 'free':
        return None
    t = np.asarray(t, dtype=np.float64)
    om_sec, w_pn, pn_src = _secular_omega_and_pn_radial(
        t, omega_filt, om_bar, M=M, eta=eta, masses=masses, spins=spins,
    )
    traj_diag = None
    if scale is not None:
        kappa, source = float(scale), 'locked_scale'
        if not (math.isfinite(kappa) and 0.8 <= kappa <= 1.2):
            raise ValueError(f'omega_r_anchor_scale must lie in [0.8, 1.2], got {scale}')
    else:
        kappa, source = 1.0, pn_src
        if mode in ('auto', 'trajectory'):
            if traj is not None:
                traj_diag = _trajectory_omega_r_scale(
                    traj, t_prefix_end=t_prefix_end, M=M, eta=eta, masses=masses, spins=spins,
                )
            if traj_diag is not None and traj_diag['well_resolved']:
                kappa, source = float(traj_diag['scale']), 'trajectory'
            elif mode == 'trajectory':
                why = traj_diag['reason'] if traj_diag is not None else 'no trajectory supplied'
                raise ValueError(f"omega_r_anchor='trajectory' requested but not well resolved: {why}")
    return {
        'omega_r': kappa * w_pn,
        't_anchor': 0.5 * (float(t[0]) + float(t[-1])),
        'scale': kappa,
        'source': source,
        'rel_sigma': float(rel_sigma),
        'omega_secular': om_sec,
        'omega_r_pn': w_pn,
        'pn_source': pn_src,
        'trajectory': traj_diag,
    }


def _anchor_kwargs(basis_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Translate the anchor stored in a fixed ``basis_spec`` into ``fit_omega_dot_varpro`` arguments."""
    if basis_spec.get('omega_r_anchor') is None:
        return {}
    return {
        'omega_r_anchor': (float(basis_spec['omega_r_anchor']), float(basis_spec['omega_r_anchor_t'])),
        'omega_r_anchor_sigma': float(basis_spec.get('omega_r_anchor_sigma', 0.0)),
    }


def _anchor_spec(anchor: Mapping[str, Any]) -> dict[str, float]:
    """``basis_spec`` entries that freeze ``omega_r(t)`` for matched-basis refits."""
    return {
        'omega_r_anchor': float(anchor['omega_r']),
        'omega_r_anchor_t': float(anchor['t_anchor']),
        'omega_r_anchor_sigma': float(anchor['rel_sigma'] * anchor['omega_r']),
    }


def _estimate_bondi_clock_rate(
    u_pfx: np.ndarray,
    phi_N: np.ndarray,
    traj: Mapping[str, Any] | None,
    bondi_data: Mapping[str, Any],
    *,
    t_prefix_end: float,
    lag_init: float = 25.0,
) -> tuple[float, str, dict[str, Any]]:
    """Estimate affine Bondi clock rate ``c_clock = du_B / dt_orb`` causally on the prefix.

    Priority:
      1. Exact unwrapped phase matching ``0.5 * phi_N(u_B) = phi_orb(t) + const`` against ``traj``.
      2. Pointwise ``native_time_of_u`` if present in ``bondi_data``.
      3. Endpoint chord ``global_clock_rate`` from ``bondi_news.npz`` / ``bondi_summary.json``.
      4. Unit clock fallback ``1.0``.
    Never pairs ``bondi_time[i]`` pointwise with raw nonuniform ``native_times[i]``.
    """
    if traj is not None:
        try:
            orb = reconstruct_orbital_series(traj)
            t_orb = orb['t']
            phi_orb = orb['phi_cum']
            t_cap = min(float(t_orb[-1]), float(t_prefix_end))
            m_orb = t_orb <= t_cap
            if np.sum(m_orb) >= 20:
                t_o = t_orb[m_orb]
                ph_o = phi_orb[m_orb]
                t_lo = max(140.0, float(t_o[0]) + 40.0, float(u_pfx[0]) - float(lag_init) + 40.0)
                t_hi = min(float(t_o[-1]) - 40.0, float(u_pfx[-1]) - float(lag_init) - 40.0)
                if t_hi - t_lo >= 180.0:
                    m_u = (
                        (u_pfx >= max(60.0, t_lo + float(lag_init) - 25.0))
                        & (u_pfx <= min(float(u_pfx[-1]), t_hi + float(lag_init) + 40.0))
                    )
                    if np.sum(m_u) >= 20:
                        u_sub = u_pfx[m_u]
                        ph_half = 0.5 * phi_N[m_u]
                        if np.any(np.diff(ph_half) <= 0.0):
                            ph_half = np.maximum.accumulate(ph_half) + np.arange(ph_half.size) * 1.0e-15
                        ts = np.linspace(t_lo, t_hi, 400, dtype=np.float64)
                        ph_t = np.interp(ts, t_o, ph_o)
                        u_anchor = t_lo + float(lag_init)
                        ph_n0 = float(np.interp(u_anchor, u_sub, ph_half))
                        target_ph = ph_n0 + (ph_t - float(ph_t[0]))
                        if target_ph[0] >= float(ph_half[0]) and target_ph[-1] <= float(ph_half[-1]):
                            u_m = np.interp(target_ph, ph_half, u_sub)
                            c_fit, b_fit = np.polyfit(ts, u_m, 1)
                            resid = u_m - (c_fit * ts + b_fit)
                            rms = float(np.sqrt(np.mean(resid ** 2)))
                            mid = ts.size // 2
                            c_first, _ = np.polyfit(ts[:mid], u_m[:mid], 1)
                            c_second, _ = np.polyfit(ts[mid:], u_m[mid:], 1)
                            half_diff = abs(float(c_first) - float(c_second))
                            if (math.isfinite(float(c_fit))
                                    and 0.85 <= float(c_fit) <= 1.15
                                    and rms <= 0.8
                                    and half_diff <= 0.015):
                                return float(c_fit), 'phase_match_traj', {
                                    't_lo': float(t_lo),
                                    't_hi': float(t_hi),
                                    'lag_init_M': float(lag_init),
                                    'intercept_M': float(b_fit),
                                    'lin_resid_rms_M': rms,
                                    'half_slope_diff': half_diff,
                                }
        except ValueError:
            pass

    nt_of_u = bondi_data.get('native_time_of_u')
    u_full = bondi_data.get('u_B')
    if nt_of_u is not None and u_full is not None:
        nt_arr = np.asarray(nt_of_u, dtype=np.float64)
        uf_arr = np.asarray(u_full, dtype=np.float64)
        m_nt = (uf_arr >= min(120.0, 0.3 * float(u_pfx[-1]))) & (uf_arr <= float(u_pfx[-1]))
        if np.sum(m_nt) >= 10:
            c_nt, b_nt = np.polyfit(nt_arr[m_nt], uf_arr[m_nt], 1)
            if math.isfinite(float(c_nt)) and 0.85 <= float(c_nt) <= 1.15:
                return float(c_nt), 'native_time_of_u', {'intercept_M': float(b_nt)}

    g_rate = bondi_data.get('global_clock_rate')
    if g_rate is not None and math.isfinite(float(g_rate)) and 0.85 <= float(g_rate) <= 1.15:
        return float(g_rate), 'npz_global_chord', {}

    return 1.0, 'default_unit_clock', {}


def _spin_spin_phase(t_win: np.ndarray, t_all: np.ndarray, orbital: Mapping[str, np.ndarray],
                     spins: Sequence[Sequence[float]] | None, masses: Sequence[float] | None) -> np.ndarray:
    """Compute spin-spin phase ``2 * bar_alpha(t)`` following Buonanno Eq. (50) / Habib Eq. (11)."""
    phi_w = np.interp(t_win, t_all, orbital['phi_cum'])
    if spins is None or masses is None:
        return 2.0 * phi_w
    s_arr = np.asarray(spins, dtype=np.float64)
    m_arr = np.asarray(masses, dtype=np.float64)
    if s_arr.shape != (2, 3) or m_arr.shape != (2,):
        return 2.0 * phi_w
    # Note: spins are dimensionless or physical; scale cancels inside S0_proj / |S0_proj|.
    s0 = (1.0 + m_arr[1] / m_arr[0]) * s_arr[0] + (1.0 + m_arr[0] / m_arr[1]) * s_arr[1]
    L_hat = np.column_stack([np.interp(t_win, t_all, orbital['L_hat'][:, i]) for i in range(3)])
    n_hat = np.column_stack([np.interp(t_win, t_all, orbital['n_hat'][:, i]) for i in range(3)])
    lam_hat = np.column_stack([np.interp(t_win, t_all, orbital['lam_hat'][:, i]) for i in range(3)])
    s_par = L_hat @ s0
    s_perp = s0[None, :] - s_par[:, None] * L_hat
    sn = np.linalg.norm(s_perp, axis=1)
    if np.all(sn < 1.0e-8 * max(float(np.linalg.norm(s0)), 1.0e-30)):
        return 2.0 * phi_w
    safe = np.maximum(sn, 1.0e-30)
    ca = np.sum(s_perp * n_hat, axis=1) / safe
    sa = np.sum(s_perp * lam_hat, axis=1) / safe
    alpha = np.unwrap(np.arctan2(sa, ca))
    return 2.0 * alpha


def fit_omega_dot_varpro(
    t: np.ndarray,
    domega: np.ndarray,
    omega_bar: float,
    *,
    M: float = 1.0,
    eta: float = 0.25,
    t_ref: float = 0.0,
    omega_seed: float | None = None,
    include_chirp: bool = False,
    omega_dot_fixed: float | None = None,
    include_13_8: bool = False,
    spin_spin_phase: np.ndarray | None = None,
    filter_order: int | None = None,
    omega_cut: float | None = None,
    compensate_filter_gain: bool = True,
    omega_scale: float | None = None,
    omega_r_scale: float | None = None,
    use_weights: bool = True,
    w_bounds_factor: tuple[float, float] = (0.50, 1.35),
    omega_r_anchor: tuple[float, float] | None = None,
    omega_r_anchor_sigma: float = 0.0,
) -> dict[str, Any]:
    """Fit ``dOmega/dt`` using exact centered Golub--Pereyra VarPro.

    ``omega_r_anchor = (w0, t0)`` freezes the radial frequency to ``w0`` at time ``t0``
    (advanced to the window midpoint by the model chirp) instead of fitting it, and
    ``omega_r_anchor_sigma`` is propagated through the ``t_ref`` rotation in its place.
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(domega, dtype=np.float64)
    if t.size < 20 or y.shape != t.shape:
        raise ValueError('require matching 1D arrays with >= 20 samples')
    om_bar = float(omega_bar)
    t_m = 0.5 * (float(t[0]) + float(t[-1]))
    dt_m = t - t_m
    dt_span = float(t[-1] - t[0])
    weights = _quadrature_weights(t) if use_weights else None

    # 1PN periastron-advance prior: omega_r ~ Omega * (1 - 3*(M*Omega)^(2/3))
    x_pn = (float(M) * om_bar) ** (2.0 / 3.0)
    w_pn = om_bar * max(0.55, min(1.0, 1.0 - 3.0 * x_pn))
    tc_guess = float(t[0]) + 5.0 * (float(M) ** 2) / max(256.0 * float(eta) * ((float(M) * om_bar) ** (8.0 / 3.0)), 1.0e-30)
    tc_lo = float(t[-1]) + max(80.0 * float(M), 0.1 * dt_span)
    tc_hi = float(t[-1]) + max(5.0e4 * float(M), 20.0 * dt_span)
    tc_guess = max(tc_lo + 10.0, min(tc_hi - 10.0, tc_guess))

    w_lo = float(w_bounds_factor[0]) * om_bar
    w_hi = float(w_bounds_factor[1]) * om_bar
    dom_r_pn = _domega_r_rr_pn(eta, M, om_bar)
    wd_hi = max(2.0 * dom_r_pn, 1.0e-6)
    has_ss = spin_spin_phase is not None
    use_fixed_chirp = bool(include_chirp and omega_dot_fixed is not None)
    use_free_chirp = bool(include_chirp and omega_dot_fixed is None)
    if use_fixed_chirp:
        wd_mode = 'fixed_secular_pn'
    elif use_free_chirp:
        wd_mode = 'free'
    else:
        wd_mode = 'none'

    # Scale Tc for well-conditioned nonlinear optimization.
    tc_scale = max(tc_guess - float(t[-1]), 500.0)
    w_scale = max(om_bar, 1.0e-4)
    wd_scale = max(wd_hi, 1.0e-7)

    if omega_r_anchor is not None:
        w_anchor, dt_anchor = float(omega_r_anchor[0]), t_m - float(omega_r_anchor[1])
        if not (math.isfinite(w_anchor) and w_anchor > 0.0 and math.isfinite(dt_anchor)):
            raise ValueError(f'invalid omega_r_anchor={omega_r_anchor}')
    else:
        w_anchor, dt_anchor = None, 0.0
    # Nonlinear parameters: T_c, then omega_r unless anchored, then the chirp when free.
    idx_wd = 1 if w_anchor is not None else 2

    def _unpack_q(q: np.ndarray) -> tuple[float, float, float]:
        tc = float(t[-1]) + float(q[0]) * tc_scale
        if use_fixed_chirp:
            assert omega_dot_fixed is not None
            wd_m = float(omega_dot_fixed)
        elif use_free_chirp:
            wd_m = float(q[idx_wd]) * wd_scale
        else:
            wd_m = 0.0
        w_m = float(q[1]) * w_scale if w_anchor is None else w_anchor + wd_m * dt_anchor
        return tc, w_m, wd_m

    def _basis_and_derivs(q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        tc, w_m, wd_m = _unpack_q(q)
        tau_c = tc - t
        b11 = np.power(tau_c, -11.0 / 8.0)
        db11_dtc = (-11.0 / 8.0) * np.power(tau_c, -19.0 / 8.0) * tc_scale
        theta = w_m * dt_m + 0.5 * wd_m * (dt_m ** 2)
        ct = np.cos(theta)
        st = np.sin(theta)
        cols = [b11]
        d_tc_cols = [db11_dtc]
        if include_13_8:
            b13 = np.power(tau_c, -13.0 / 8.0)
            db13_dtc = (-13.0 / 8.0) * np.power(tau_c, -21.0 / 8.0) * tc_scale
            cols.append(b13)
            d_tc_cols.append(db13_dtc)
        cols.extend([ct, st])
        d_tc_cols.extend([np.zeros_like(t), np.zeros_like(t)])
        if has_ss:
            assert spin_spin_phase is not None
            cols.extend([np.cos(spin_spin_phase), np.sin(spin_spin_phase)])
            d_tc_cols.extend([np.zeros_like(t), np.zeros_like(t)])
        phi = np.column_stack(cols)
        dphi_tc = np.column_stack(d_tc_cols)

        idx_c = 2 if include_13_8 else 1
        dphis = [dphi_tc]
        if w_anchor is None:
            dphi_w = np.zeros_like(phi)
            dtheta_dw = dt_m * w_scale
            dphi_w[:, idx_c] = -st * dtheta_dw
            dphi_w[:, idx_c + 1] = ct * dtheta_dw
            dphis.append(dphi_w)
        if use_free_chirp:
            dphi_wd = np.zeros_like(phi)
            dtheta_dwd = (0.5 * (dt_m ** 2) + dt_anchor * dt_m) * wd_scale
            dphi_wd[:, idx_c] = -st * dtheta_dwd
            dphi_wd[:, idx_c + 1] = ct * dtheta_dwd
            dphis.append(dphi_wd)
        return phi, dphis

    lb_list = [(tc_lo - float(t[-1])) / tc_scale]
    ub_list = [(tc_hi - float(t[-1])) / tc_scale]
    if w_anchor is None:
        lb_list.append(w_lo / w_scale)
        ub_list.append(w_hi / w_scale)
    if use_free_chirp:
        lb_list.append(0.0)
        ub_list.append(wd_hi / wd_scale)

    w_candidates = [w_pn, 0.72 * om_bar, 0.78 * om_bar, 0.86 * om_bar]
    if omega_seed is not None and w_lo < float(omega_seed) < w_hi:
        w_candidates.insert(0, float(omega_seed))
    if w_anchor is not None:
        w_candidates = [w_anchor]

    best = None
    for ws in w_candidates:
        x0 = [(tc_guess - float(t[-1])) / tc_scale]
        if w_anchor is None:
            x0.append(ws / w_scale)
        if use_free_chirp:
            x0.append(min(0.8 * dom_r_pn, 0.5 * wd_hi) / wd_scale)
        sol = varpro_solve(t, y, _basis_and_derivs, x0, (lb_list, ub_list), weights=weights)
        if best is None or sol['rss'] < best['rss']:
            best = sol
    assert best is not None

    tc_fit, w_fit, wd_fit = _unpack_q(best['q'])
    idx_c = 2 if include_13_8 else 1
    c_c_m = float(best['beta'][idx_c])
    c_s_m = float(best['beta'][idx_c + 1])
    cov_full = best['cov_full']
    cov_c_m = cov_full[idx_c : idx_c + 2, idx_c : idx_c + 2]
    n_lin = best['beta'].size
    if w_anchor is None:
        var_w = float(cov_full[n_lin + 1, n_lin + 1]) * (w_scale ** 2)
    else:
        var_w = float(omega_r_anchor_sigma) ** 2

    # Filter passband gain compensation (if fitted on filtered Omega).
    gain = 1.0
    gain_warning = False
    if filter_order is not None and omega_cut is not None:
        gain = float(butterworth_zero_phase_gain(w_fit, omega_cut, order=filter_order))
        if gain < 0.98:
            gain_warning = True
        if compensate_filter_gain and 0.2 < gain < 0.999:
            inv_g = 1.0 / gain
            c_c_m *= inv_g
            c_s_m *= inv_g
            cov_c_m = cov_c_m * (inv_g * inv_g)

    c_c_ref, c_s_ref, cov_ref, w_ref = _rotate_quadratures(
        c_c_m, c_s_m, cov_c_m, w_fit, wd_fit, t_m, t_ref, var_omega_m=var_w,
    )
    amp, sigma_amp, phi_ref = _quadrature_amp_sigma(c_c_ref, c_s_ref, cov_ref)

    om_norm = float(omega_scale) if omega_scale is not None else om_bar
    wr_norm = float(omega_r_scale) if omega_r_scale is not None else w_fit
    denom_e = max(2.0 * om_bar * w_fit, 1.0e-30)
    e_est = amp / denom_e
    sigma_e = sigma_amp / denom_e
    ratio = w_fit / om_bar

    return {
        'estimator': 'omega_dot_varpro',
        't_min': float(t[0]),
        't_max': float(t[-1]),
        't_m': t_m,
        't_ref': float(t_ref),
        'n_samples': int(t.size),
        'omega_bar': om_bar,
        'omega_r': w_fit,
        'omega_r_ref': w_ref,
        'omega_r_sigma': math.sqrt(max(0.0, var_w)),
        'omega_r_anchored': w_anchor is not None,
        'omega_dot': wd_fit,
        'omega_dot_mode': wd_mode,
        'T_c': tc_fit,
        'C_c_m': c_c_m,
        'C_s_m': c_s_m,
        'C_c': c_c_ref,
        'C_s': c_s_ref,
        'cov_C_ref': cov_ref.tolist(),
        'C_amp': amp,
        'C_amp_sigma': sigma_amp,
        'phi_ref': phi_ref,
        'e_omega': e_est,
        'e_sigma_fit': sigma_e,
        'residual_vec': [float(-c_s_ref / (2.0 * om_norm * wr_norm)), float(-c_c_ref / (2.0 * om_norm * wr_norm))],
        'omega_scale': om_norm,
        'omega_r_scale': wr_norm,
        'fit_rms': best['rms'],
        'res_over_amp': best['rms'] / max(amp, 1.0e-30),
        'periastron_ratio': ratio,
        'periastron_ok': bool(0.50 <= ratio <= 1.20),
        'filter_gain': gain,
        'filter_gain_warning': gain_warning,
        'include_chirp': bool(include_chirp),
        'include_13_8': bool(include_13_8),
        'include_spin_spin': bool(has_ss),
        'cond_phi': best['cond_phi'],
        'success': best['success'],
        'beta': best['beta'].tolist(),
        'n_radial_periods': float(dt_span * w_fit / (2.0 * math.pi)),
    }


def fit_omega_direct_varpro(
    t: np.ndarray,
    omega: np.ndarray,
    omega_bar: float,
    *,
    M: float = 1.0,
    eta: float = 0.25,
    t_ref: float = 0.0,
    omega_seed: float | None = None,
    include_chirp: bool = False,
    w_bounds_factor: tuple[float, float] = (0.50, 1.35),
) -> dict[str, Any]:
    """Direct unfiltered ``Omega(t)`` VarPro cross-check (avoids differentiation noise)."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(omega, dtype=np.float64)
    om_bar = float(omega_bar)
    t_m = 0.5 * (float(t[0]) + float(t[-1]))
    dt_m = t - t_m
    dt_span = float(t[-1] - t[0])
    weights = _quadrature_weights(t)

    tc_guess = float(t[0]) + 5.0 * (float(M) ** 2) / max(256.0 * float(eta) * ((float(M) * om_bar) ** (8.0 / 3.0)), 1.0e-30)
    tc_lo = float(t[-1]) + max(80.0 * float(M), 0.1 * dt_span)
    tc_hi = float(t[-1]) + max(5.0e4 * float(M), 20.0 * dt_span)
    tc_guess = max(tc_lo + 10.0, min(tc_hi - 10.0, tc_guess))
    tc_scale = max(tc_guess - float(t[-1]), 500.0)
    w_scale = max(om_bar, 1.0e-4)
    wd_hi = max(3.0 * _domega_rr_pn(eta, M, om_bar), 1.0e-6)
    wd_scale = max(wd_hi, 1.0e-7)

    def _basis(q: np.ndarray):
        tc = float(t[-1]) + float(q[0]) * tc_scale
        w_m = float(q[1]) * w_scale
        wd_m = float(q[2]) * wd_scale if include_chirp else 0.0
        tau_c = tc - t
        b0 = np.ones_like(t)
        b3 = np.power(tau_c, -3.0 / 8.0)
        db3 = (-3.0 / 8.0) * np.power(tau_c, -11.0 / 8.0) * tc_scale
        theta = w_m * dt_m + 0.5 * wd_m * (dt_m ** 2)
        ct, st = np.cos(theta), np.sin(theta)
        phi = np.column_stack([b0, b3, ct, st])
        d_tc = np.column_stack([np.zeros_like(t), db3, np.zeros_like(t), np.zeros_like(t)])
        d_w = np.column_stack([np.zeros_like(t), np.zeros_like(t), -st * dt_m * w_scale, ct * dt_m * w_scale])
        dphis = [d_tc, d_w]
        if include_chirp:
            d_wd = np.column_stack([
                np.zeros_like(t), np.zeros_like(t),
                -st * 0.5 * (dt_m ** 2) * wd_scale,
                ct * 0.5 * (dt_m ** 2) * wd_scale,
            ])
            dphis.append(d_wd)
        return phi, dphis

    w_lo, w_hi = float(w_bounds_factor[0]) * om_bar, float(w_bounds_factor[1]) * om_bar
    lb = [(tc_lo - float(t[-1])) / tc_scale, w_lo / w_scale] + ([0.0] if include_chirp else [])
    ub = [(tc_hi - float(t[-1])) / tc_scale, w_hi / w_scale] + ([wd_hi / wd_scale] if include_chirp else [])
    w_cands = [0.72 * om_bar, 0.76 * om_bar, 0.84 * om_bar]
    if omega_seed is not None and w_lo < float(omega_seed) < w_hi:
        w_cands.insert(0, float(omega_seed))

    best = None
    for ws in w_cands:
        x0 = [(tc_guess - float(t[-1])) / tc_scale, ws / w_scale] + ([0.5 * _domega_rr_pn(eta, M, om_bar) / wd_scale] if include_chirp else [])
        sol = varpro_solve(t, y, _basis, x0, (lb, ub), weights=weights)
        if best is None or sol['rss'] < best['rss']:
            best = sol
    assert best is not None

    w_fit = float(best['q'][1]) * w_scale
    wd_fit = float(best['q'][2]) * wd_scale if include_chirp else 0.0
    a_c_m, a_s_m = float(best['beta'][2]), float(best['beta'][3])
    cov_a = best['cov_full'][2:4, 2:4]
    a_c_ref, a_s_ref, cov_a_ref, w_ref = _rotate_quadratures(a_c_m, a_s_m, cov_a, w_fit, wd_fit, t_m, t_ref)
    # Differentiate delta_Omega = A_c cos(psi) + A_s sin(psi) -> C_c = +w_ref * A_s, C_s = -w_ref * A_c
    c_c_ref = +w_ref * a_s_ref
    c_s_ref = -w_ref * a_c_ref
    M_d = np.array([[0.0, w_ref], [-w_ref, 0.0]], dtype=np.float64)
    cov_c_ref = M_d @ cov_a_ref @ M_d.T
    amp_a, sig_a, _ = _quadrature_amp_sigma(a_c_ref, a_s_ref, cov_a_ref)
    _, _, phi_ref = _quadrature_amp_sigma(c_c_ref, c_s_ref, cov_c_ref)
    e_est = amp_a / max(2.0 * om_bar, 1.0e-30)
    return {
        'estimator': 'omega_direct_varpro',
        't_min': float(t[0]),
        't_max': float(t[-1]),
        't_ref': float(t_ref),
        'omega_bar': om_bar,
        'omega_r': w_fit,
        'omega_dot': wd_fit,
        'C_c': c_c_ref,
        'C_s': c_s_ref,
        'phi_ref': phi_ref,
        'e_omega': e_est,
        'e_sigma_fit': sig_a / max(2.0 * om_bar, 1.0e-30),
        'fit_rms': best['rms'],
        'res_over_amp': best['rms'] / max(amp_a, 1.0e-30),
        'periastron_ratio': w_fit / om_bar,
        'success': best['success'],
    }


def fit_phase_varpro(
    t: np.ndarray,
    phi_orb: np.ndarray,
    omega_bar: float,
    *,
    t_ref: float = 0.0,
    poly_deg: int = 2,
    w_bounds_factor: tuple[float, float] = (0.50, 1.35),
) -> dict[str, Any]:
    """Integrated orbital-phase ``Phi(t)`` VarPro cross-check."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(phi_orb, dtype=np.float64)
    om_bar = float(omega_bar)
    t_m = 0.5 * (float(t[0]) + float(t[-1]))
    t_half = max(0.5 * float(t[-1] - t[0]), 1.0)
    dt_m = t - t_m
    tau = dt_m / t_half
    w_scale = max(om_bar, 1.0e-4)
    weights = _quadrature_weights(t)

    def _basis(q: np.ndarray):
        w_m = float(q[0]) * w_scale
        theta = w_m * dt_m
        ct, st = np.cos(theta), np.sin(theta)
        polys = [np.power(tau, k) for k in range(poly_deg + 1)]
        phi = np.column_stack(polys + [ct, st])
        d_w = np.zeros_like(phi)
        d_w[:, poly_deg + 1] = -st * dt_m * w_scale
        d_w[:, poly_deg + 2] = ct * dt_m * w_scale
        return phi, [d_w]

    lb = [float(w_bounds_factor[0]) * om_bar / w_scale]
    ub = [float(w_bounds_factor[1]) * om_bar / w_scale]
    best = None
    for ws in (0.70 * om_bar, 0.76 * om_bar, 0.85 * om_bar, 0.95 * om_bar):
        sol = varpro_solve(t, y, _basis, [ws / w_scale], (lb, ub), weights=weights)
        if best is None or sol['rss'] < best['rss']:
            best = sol
    assert best is not None

    w_fit = float(best['q'][0]) * w_scale
    p_c_m = float(best['beta'][poly_deg + 1])
    p_s_m = float(best['beta'][poly_deg + 2])
    cov_p = best['cov_full'][poly_deg + 1 : poly_deg + 3, poly_deg + 1 : poly_deg + 3]
    p_c_ref, p_s_ref, cov_p_ref, w_ref = _rotate_quadratures(p_c_m, p_s_m, cov_p, w_fit, 0.0, t_m, t_ref)
    # delta_Phi = P_c cos + P_s sin -> delta_dOm = -w^2 (P_c cos + P_s sin)
    c_c_ref = -(w_ref ** 2) * p_c_ref
    c_s_ref = -(w_ref ** 2) * p_s_ref
    amp_p, sig_p, _ = _quadrature_amp_sigma(p_c_ref, p_s_ref, cov_p_ref)
    _, _, phi_ref = _quadrature_amp_sigma(c_c_ref, c_s_ref, (w_ref ** 4) * cov_p_ref)
    e_phi = w_fit * amp_p / max(2.0 * om_bar, 1.0e-30)
    return {
        'estimator': 'phase_varpro',
        't_min': float(t[0]),
        't_max': float(t[-1]),
        't_ref': float(t_ref),
        'omega_bar': om_bar,
        'omega_r': w_fit,
        'C_c': c_c_ref,
        'C_s': c_s_ref,
        'phi_ref': phi_ref,
        'e_omega': e_phi,
        'e_sigma_fit': w_fit * sig_p / max(2.0 * om_bar, 1.0e-30),
        'fit_rms': best['rms'],
        'res_over_amp': best['rms'] / max(amp_p, 1.0e-30),
        'periastron_ratio': w_fit / om_bar,
        'success': best['success'],
    }


def _shaikh_e_gw_from_extrema(omega_p: float, omega_a: float) -> float:
    """Shaikh et al. (arXiv:2302.11257) Eqs. (4)-(6) transformation from omega_{22} extrema."""
    if omega_p <= 0.0 or omega_a <= 0.0 or omega_p < omega_a:
        return math.nan
    sp, sa = math.sqrt(omega_p), math.sqrt(omega_a)
    e_om = (sp - sa) / (sp + sa)
    psi = math.atan2(1.0 - e_om * e_om, 2.0 * e_om)
    return float(math.cos(psi / 3.0) - math.sqrt(3.0) * math.sin(psi / 3.0))


def _detrend_complex_linear(u: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Remove complex linear drift ``c0 + c1 * u`` when it reduces amplitude scatter.

    Leaves clean offset-free waveforms untouched while eliminating DC/linear
    integration offsets in Bondi strain ``h_{lm}(u_B)``.
    """
    if u.size < 4:
        return z
    abs_raw = np.abs(z)
    m_raw = float(np.mean(abs_raw))
    if m_raw <= 0.0:
        return z
    r_raw = float(np.std(abs_raw)) / m_raw
    if r_raw <= 0.03:
        return z
    tau = u - float(np.mean(u))
    c_re = np.polyfit(tau, np.real(z), 1)
    c_im = np.polyfit(tau, np.imag(z), 1)
    z_lin = z - (np.polyval(c_re, tau) + 1j * np.polyval(c_im, tau))
    abs_lin = np.abs(z_lin)
    m_lin = float(np.mean(abs_lin))
    if m_lin <= 0.0:
        return z
    r_lin = float(np.std(abs_lin)) / m_lin
    return z_lin if r_lin < 0.75 * r_raw else z


def _shaikh_e_gw_from_series(t: np.ndarray, om_filt: np.ndarray, om_bar: float, dt_u: float) -> tuple[float, str]:
    """Evaluate Shaikh et al. (2023) ``e_gw`` from residual extrema of a filtered frequency series."""
    if t.size < 25 or om_bar <= 0.0:
        return math.nan, 'unavailable'
    trend = np.polyval(np.polyfit(t, om_filt, 2), t)
    res = om_filt - trend
    min_dist = max(1, int(round(0.45 * (2.0 * math.pi / om_bar) / max(dt_u, 1.0e-6))))
    pks_max, _ = find_peaks(res, distance=min_dist)
    pks_min, _ = find_peaks(-res, distance=min_dist)
    if pks_max.size >= 1 and pks_min.size >= 1:
        amp_p = float(np.median(res[pks_max]))
        amp_a = float(np.median(res[pks_min]))
        om_mid = float(np.median(trend))
        if amp_p > 0.0 and amp_a < 0.0 and (om_mid + amp_a) > 0.0:
            val = _shaikh_e_gw_from_extrema(2.0 * (om_mid + amp_p), 2.0 * (om_mid + amp_a))
            if math.isfinite(val):
                return val, 'shaikh_2023_residual_extrema'
    return math.nan, 'unavailable'


def analyze_bondi_waveform_eccentricity(
    bondi_data: Mapping[str, Any],
    *,
    u_min: float | None = None,
    u_max: float | None = None,
    M: float = 1.0,
    eta: float = 0.25,
) -> dict[str, Any]:
    """Independent ``scri+`` Bondi-frame waveform eccentricity diagnostic.

    Uses Bondi news ``N_{22}(u_B)`` and linearly detrended strain ``h_{22}(u_B)``
    (or combined ``(2, +/-2)`` modes when present). Computes Shaikh et al. (2023)
    ``e_gw`` from both filtered Bondi news frequency (immune to ``h_{22}`` DC
    integration offsets) and detrended strain frequency, plus a VarPro
    frequency-modulation estimate from ``omega_{22}^N / 2`` without assuming
    equality between Bondi time ``u_B`` and evolution coordinate time ``t``.
    """
    u = np.asarray(bondi_data['u_B'], dtype=np.float64)
    u0 = float(u_min) if u_min is not None else max(float(u[0]), min(150.0, float(u[0]) + 0.15 * float(u[-1] - u[0])))
    u1 = float(u_max) if u_max is not None else max(u0 + 10.0, float(u[-1]) - min(40.0, 0.05 * float(u[-1] - u[0])))
    mask = (u >= u0) & (u <= u1)
    if np.sum(mask) < 40:
        return {'available': False, 'reason': f'insufficient Bondi samples in [{u0:.1f}, {u1:.1f}]'}
    uw = u[mask]
    n_modes = bondi_data['news_modes']
    h_modes = bondi_data['strain_modes']
    if (2, 2) not in n_modes or (2, 2) not in h_modes:
        return {'available': False, 'reason': 'missing (2,2) mode in Bondi archive'}

    n22 = np.asarray(n_modes[(2, 2)], dtype=np.complex128)[mask]
    h22 = _detrend_complex_linear(uw, np.asarray(h_modes[(2, 2)], dtype=np.complex128)[mask])
    if (2, -2) in h_modes:
        hm22 = _detrend_complex_linear(uw, np.asarray(h_modes[(2, -2)], dtype=np.complex128)[mask])
        # For equatorial symmetry h_{2,-2} = conj(h_{2,2}), so arg(h_{2,-2}) = -arg(h_{2,2}).
        phi_gw = 0.5 * (np.unwrap(-np.angle(h22)) + np.unwrap(np.angle(hm22)))
        mode_note = 'combined_(2,+/-2)_strain_detrended'
    else:
        phi_gw = np.unwrap(-np.angle(h22))
        mode_note = '(2,2)_strain_detrended'

    # Compute orbital-frequency proxies from news phase and detrended strain phase.
    phi_N = np.unwrap(-np.angle(n22))
    om_N_raw = 0.5 * _local_poly_eval_and_deriv(uw, phi_N, window_M=10.0, poly_order=4, deriv_order=1)
    om_h_raw = 0.5 * _local_poly_eval_and_deriv(uw, phi_gw, window_M=10.0, poly_order=4, deriv_order=1)
    om_bar = float(np.median(om_N_raw))
    if not math.isfinite(om_bar) or om_bar <= 0.0:
        return {'available': False, 'reason': f'nonpositive mean Bondi news frequency {om_bar}'}

    # Filter Bondi frequency series to suppress high-frequency echo contamination before VarPro.
    pre_N = preprocess_hyperboloidal_omega(
        uw, om_N_raw, t_pre_start=uw[0], t_prefix_end=uw[-1],
        dt_uniform=min(1.0, max(0.25, float(np.median(np.diff(uw))))),
        omega_ref_override=om_bar,
    )
    trim = min(40.0, 0.1 * float(uw[-1] - uw[0]))
    mw = (pre_N['t'] >= pre_N['t'][0] + trim) & (pre_N['t'] <= pre_N['t'][-1] - trim)
    if np.sum(mw) < 25:
        return {'available': False, 'reason': 'insufficient interior Bondi samples after filter trim'}

    fit_N = fit_omega_dot_varpro(
        pre_N['t'][mw], pre_N['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=float(uw[0]), omega_seed=pre_N['omega_seed'],
        filter_order=pre_N['filter_order'], omega_cut=pre_N['omega_cut'],
    )
    fit_phi_N = fit_phase_varpro(uw, 0.5 * phi_N, om_bar, t_ref=float(uw[0]))

    # Shaikh e_gw from filtered Bondi news frequency (immune to h22 DC offset).
    e_gw_news, e_gw_news_method = _shaikh_e_gw_from_series(
        pre_N['t'][mw], pre_N['omega_filt'][mw], om_bar, pre_N['dt_uniform'],
    )

    # Residual-extrema Shaikh e_gw estimate from linearly detrended strain orbital frequency.
    pre_h = preprocess_hyperboloidal_omega(
        uw, om_h_raw, t_pre_start=uw[0], t_prefix_end=uw[-1],
        dt_uniform=pre_N['dt_uniform'], omega_ref_override=om_bar,
    )
    e_gw_strain, e_gw_method = _shaikh_e_gw_from_series(
        pre_h['t'][mw], pre_h['omega_filt'][mw], om_bar, pre_h['dt_uniform'],
    )

    return {
        'available': True,
        'mode_source': mode_note,
        'u_min': float(uw[0]),
        'u_max': float(uw[-1]),
        'omega_bar_news': om_bar,
        'omega_r_news': fit_N['omega_r'],
        'e_news_proxy': fit_N['e_omega'],
        'e_news_phase_proxy': fit_phi_N['e_omega'],
        'news_res_over_amp': fit_N['res_over_amp'],
        'e_gw_news': e_gw_news if math.isfinite(e_gw_news) else None,
        'e_gw_news_method': e_gw_news_method,
        'e_gw_strain': e_gw_strain if math.isfinite(e_gw_strain) else None,
        'e_gw_strain_detrended': e_gw_strain if math.isfinite(e_gw_strain) else None,
        'e_gw_method': e_gw_method,
        'note': (
            'News-frequency proxy has lower 40 M cavity coupling than coordinate trajectory '
            'and is immune to h22 DC integration offsets; use lag-calibrated VarPro for control.'
        ),
    }


def _estimate_bondi_retarded_lag(
    pre_bondi: Mapping[str, Any],
    traj: Mapping[str, Any] | None,
    *,
    t_prefix_end: float,
    t_min_overlap: float = 180.0,
    lag_range: tuple[float, float] = (-20.0, 80.0),
    dt_grid: float = 0.5,
    prefer_l2_omega: bool = False,
) -> tuple[float, float | None, str]:
    """Estimate retarded lag ``lag_M = t_em - t_orb`` by L2 ``omega_filt`` or ``dOmega/dt`` xcorr."""
    if traj is None:
        return 25.0, None, 'default_25M_no_traj'
    orb = reconstruct_orbital_series(traj)
    t_orb = orb['t']
    om_orb = orb['omega']
    t_hi = min(float(t_orb[-1]), float(t_prefix_end))
    if t_hi < 260.0:
        return 25.0, None, 'default_25M_short_traj'
    relax = detect_relaxation_time(t_orb[t_orb <= t_hi], om_orb[t_orb <= t_hi])
    pre_o = preprocess_hyperboloidal_omega(
        t_orb, om_orb, t_pre_start=relax['t_pre_start'], t_prefix_end=t_hi, dt_uniform=dt_grid,
    )

    if prefer_l2_omega:
        t_lo_l2 = max(220.0, float(t_min_overlap), float(pre_o['t'][0]) + 60.0, float(pre_bondi['t'][0]) + 40.0)
        t_end_l2 = min(float(pre_o['t'][-1]) - 60.0, float(pre_bondi['t'][-1]) - 75.0)
        if t_end_l2 - t_lo_l2 < 150.0:
            t_lo_l2 = max(float(t_min_overlap), float(pre_o['t'][0]) + 40.0, float(pre_bondi['t'][0]) + 40.0)
            t_end_l2 = min(float(pre_o['t'][-1]) - 45.0, float(pre_bondi['t'][-1]) - 45.0)
        if t_end_l2 - t_lo_l2 >= 150.0:
            tu_l2 = np.arange(t_lo_l2, t_end_l2, dt_grid, dtype=np.float64)
            yo = np.interp(tu_l2, pre_o['t'], pre_o['omega_filt'])
            best_rms = math.inf
            best_lag_l2 = 25.0
            for cand in np.arange(float(lag_range[0]), float(lag_range[1]) + 0.5 * dt_grid, dt_grid):
                if tu_l2[0] + cand < float(pre_bondi['t'][0]) + 5.0 or tu_l2[-1] + cand > float(pre_bondi['t'][-1]) - 5.0:
                    continue
                yb = np.interp(tu_l2 + cand, pre_bondi['t'], pre_bondi['omega_filt'])
                rms = float(np.sqrt(np.mean((yb - yo) ** 2)))
                if math.isfinite(rms) and rms < best_rms:
                    best_rms = rms
                    best_lag_l2 = float(cand)
            if math.isfinite(best_rms):
                do = np.interp(tu_l2, pre_o['t'], pre_o['domega_filt'])
                db = np.interp(tu_l2 + best_lag_l2, pre_bondi['t'], pre_bondi['domega_filt'])
                do = do - float(np.mean(do))
                db = db - float(np.mean(db))
                denom = float(np.linalg.norm(do) * np.linalg.norm(db))
                corr_at_lag = float(np.dot(do, db) / denom) if denom > 0.0 else None
                return best_lag_l2, corr_at_lag, 'l2_omega_filt'

    t_lo = max(float(t_min_overlap), float(pre_bondi['t'][0]) + 40.0, float(pre_o['t'][0]) + 40.0)
    t_end = min(float(pre_bondi['t'][-1]) - 60.0, float(pre_o['t'][-1]) - 60.0)
    if t_end - t_lo < 150.0:
        t_lo = max(float(pre_bondi['t'][0]) + 40.0, float(pre_o['t'][0]) + 40.0)
    if t_end - t_lo < 150.0:
        return 25.0, None, 'default_25M_short_overlap'
    tu = np.arange(t_lo, t_end, dt_grid, dtype=np.float64)
    oo = np.interp(tu, pre_o['t'], pre_o['domega_filt'])
    ob = np.interp(tu, pre_bondi['t'], pre_bondi['domega_filt'])
    oo = oo - float(np.mean(oo))
    ob = ob - float(np.mean(ob))
    k_lo = int(round(float(lag_range[0]) / dt_grid))
    k_hi = int(round(float(lag_range[1]) / dt_grid))
    best_corr = -2.0
    best_lag = 25.0
    for k in range(k_lo, k_hi + 1):
        if k >= 0:
            if tu.size - k < 60:
                continue
            a, c = oo[: tu.size - k], ob[k:]
        else:
            if tu.size + k < 60:
                continue
            a, c = oo[-k:], ob[: tu.size + k]
        denom = float(np.linalg.norm(a) * np.linalg.norm(c))
        if denom <= 0.0:
            continue
        corr = float(np.dot(a, c) / denom)
        if corr > best_corr:
            best_corr = corr
            best_lag = float(k * dt_grid)
    if best_corr < -1.0:
        return 25.0, None, 'default_25M_degenerate_xcorr'
    return best_lag, best_corr, 'xcorr_domega_filt'


def estimate_bondi_news_eccentricity(
    bondi_data: Mapping[str, Any],
    traj: Mapping[str, Any] | None = None,
    *,
    M: float = 1.0,
    eta: float = 0.25,
    u_pre_start: float = 140.0,
    t_prefix_end: float | None = None,
    lag_M: float | None = None,
    lag_source: str = 'user_override',
    clock_rate: float | None = None,
    omega_r_anchor: str = 'auto',
    omega_r_anchor_scale: float | None = None,
    omega_r_anchor_rel_sigma: float = 0.01,
    masses: Sequence[float] | None = None,
    spins: Sequence[Sequence[float]] | None = None,
    remove_dc_offset: bool = True,
    remove_2omega: bool = True,
    left_trim_M: float = 60.0,
    trim_right_M: float = 60.0,
    t_ref: float = 0.0,
    cutoff_factor: float = 1.40,
    include_chirp: bool | None = None,
    omega_scale: float | None = None,
    omega_r_scale: float | None = None,
    basis_spec: Mapping[str, Any] | None = None,
    window_scan: bool = True,
    resolution_error_floor: float = 0.0,
) -> dict[str, Any]:
    """Clock-rate- and lag-calibrated Bondi-news ``N_{22}`` eccentricity estimator.

    Accounts for:
      1. Non-unit Bondi clock rate ``c_clock = du_B / dt_orb`` by mapping onto emission
         time ``t_em = u_B / c_clock`` (so both time axis and ``0.5 * d(-arg N_{22})/dt_em``
         share the exact unit clock of ``traj.csv``), while keeping Shaikh ``e_gw_news``
         strictly in gauge-invariant Bondi time ``u_B``.
      2. Residual complex DC offset in ``N_{22}`` (iterated integer-cycle removal) and
         residual ``2*Omega_orb`` modulation in ``omega_N`` before odd-padded filtering.
      3. Early Bondi junk transient (smooth odd-padded filter from ``u_pre_start=140 M``
         with fit window starting at ``left_trim_M=60 M`` past the filter edge).
      4. Secular radial-frequency chirp ``omega_dot_r = dOmega_sec/dt * (1 - 5*(M*Omega)^(2/3))``
         anchored to the measured inspiral slope (zero automatically for non-chirping signals).
      5. Radial-frequency lever arm: ``omega_r`` is anchored (see ``_resolve_omega_r_anchor``)
         rather than fitted. News carries a grid-locked residual line at ``Omega`` that sits
         inside the free search band; over the ~400-500 M back to ``t_ref = 0`` a 5% error in
         ``omega_r`` rotates the control residual by >20 deg. ``omega_r_anchor='free'`` restores
         the unconstrained fit.

    ``lag_M`` freezes the retarded lag (labelled ``lag_source``); the lag that would have been
    measured is still reported as ``lag_measured_M`` when a trajectory is supplied. ``masses``
    and triad-frame dimensionless ``spins`` refine the 3.5PN anchor.
    """
    n_modes = bondi_data.get('news_modes', {})
    if (2, 2) not in n_modes:
        return {'status': 'insufficient_duration', 'reason': 'missing (2,2) mode in Bondi news archive'}

    u_all = np.asarray(bondi_data['u_B'], dtype=np.float64)
    n22_all = np.asarray(n_modes[(2, 2)], dtype=np.complex128)
    valid = np.isfinite(u_all) & np.isfinite(n22_all.real) & np.isfinite(n22_all.imag)
    u_all = u_all[valid]
    n22_all = n22_all[valid]
    if u_all.size < 40:
        return {'status': 'insufficient_duration', 'reason': 'fewer than 40 finite Bondi news samples'}

    u_end_avail = float(u_all[-1]) if t_prefix_end is None else min(float(u_all[-1]), float(t_prefix_end))
    # Extract instantaneous frequency only from the causal prefix up to u_end_avail.
    m_pfx = (u_all >= 20.0) & (u_all <= u_end_avail)
    if np.sum(m_pfx) < 40:
        return {'status': 'insufficient_duration', 'reason': f'fewer than 40 Bondi samples in [20, {u_end_avail:.1f}]'}
    u_pfx = u_all[m_pfx]
    n22_pfx = n22_all[m_pfx]

    if basis_spec is not None:
        c_clock = float(basis_spec.get('bondi_clock_rate', 1.0))
        if not (math.isfinite(c_clock) and c_clock > 0.0):
            raise ValueError(f'invalid fixed basis_spec bondi_clock_rate={c_clock}')
        u_end_spec = float(basis_spec.get('u_prefix_end', float(basis_spec['t_prefix_end']) * c_clock))
        u_pfx_hi = min(u_end_avail, u_end_spec)
        m_sub = (u_all >= 20.0) & (u_all <= u_pfx_hi)
        if np.sum(m_sub) < 40:
            raise ValueError(f'fixed Bondi basis_spec prefix [20, {u_pfx_hi:.1f}] has < 40 samples')
        u_sub = u_all[m_sub]
        n22_sub = n22_all[m_sub]
        dc_remove = bool(basis_spec.get('bondi_dc_remove', False))
        rem_2om = bool(basis_spec.get('bondi_remove_2omega', False))
        dc_u_lo = float(basis_spec.get('bondi_dc_u_lo', min(120.0, 0.3 * u_pfx_hi)))
        dc_c0 = 0.0 + 0.0j
        dc_n_cyc = 0
        if dc_remove and u_pfx_hi >= 240.0:
            n22_sub, dc_c0, dc_n_cyc = _remove_complex_dc_offset(u_sub, n22_sub, u_lo=dc_u_lo, u_hi=u_pfx_hi)
        phi_N_sub = np.unwrap(-np.angle(n22_sub))
        t_em_sub = u_sub / c_clock
        om_N_sub = 0.5 * _local_poly_eval_and_deriv(t_em_sub, phi_N_sub, window_M=10.0, poly_order=4, deriv_order=1)

        if 'u_pre_start' in basis_spec:
            u_pre = float(basis_spec['u_pre_start'])
            t_pre_em = u_pre / c_clock
        else:
            t_pre_em = float(basis_spec['t_pre_start'])
            u_pre = t_pre_em * c_clock
        if rem_2om:
            om_N_sub, _ = _project_out_2omega_from_omega(
                t_em_sub, om_N_sub, phi_N_sub, t_lo=t_pre_em, t_hi=float(t_em_sub[-1]) - 10.0,
            )
        win_lo = float(basis_spec['t_min'])
        win_hi = float(basis_spec['t_max'])
        t_ref_eff = float(basis_spec['t_ref'])
        w_cut_ov = float(basis_spec['omega_cut'])
        filt_ord = int(basis_spec['filter_order'])
        pad_M_eff = float(basis_spec.get('pad_M', 180.0))
        chirp_eff = bool(basis_spec['include_chirp'])
        wd_fixed_raw = basis_spec.get('omega_dot_fixed')
        wd_fixed = float(wd_fixed_raw) if wd_fixed_raw is not None else None
        inc_13_8 = bool(basis_spec.get('include_13_8', False))
        om_scale_eff = float(basis_spec['omega_scale'])
        wr_scale_eff = float(basis_spec['omega_r_scale'])
        om_bar_ov = float(basis_spec.get('omega_bar_ref', om_scale_eff))
        lag_eff = float(basis_spec['bondi_lag_M'])
        pre = preprocess_hyperboloidal_omega(
            t_em_sub, om_N_sub, t_pre_start=t_pre_em, t_prefix_end=u_pfx_hi / c_clock,
            dt_uniform=0.5, omega_cut_override=w_cut_ov, filter_order=filt_ord,
            pad_M=pad_M_eff, omega_ref_override=om_bar_ov,
        )
        t_eff = pre['t'] - lag_eff
        mw = (t_eff >= win_lo) & (t_eff <= win_hi)
        if np.sum(mw) < 20:
            raise ValueError(f'fixed Bondi basis_spec window [{win_lo}, {win_hi}] has < 20 filtered samples')
        primary = fit_omega_dot_varpro(
            t_eff[mw], pre['domega_filt'][mw], pre['omega_bar'],
            M=M, eta=eta, t_ref=t_ref_eff, omega_seed=pre['omega_seed'],
            include_chirp=chirp_eff, omega_dot_fixed=wd_fixed, include_13_8=inc_13_8,
            filter_order=filt_ord, omega_cut=pre['omega_cut'],
            omega_scale=om_scale_eff, omega_r_scale=wr_scale_eff,
            **_anchor_kwargs(basis_spec),
        )
        rms_n22 = float(np.sqrt(np.mean(np.abs(n22_all[m_sub]) ** 2))) if np.any(m_sub) else 0.0
        return {
            'status': 'ok' if primary['success'] else 'fit_failed',
            'mode': 'fixed_basis',
            'observable': 'bondi-news',
            'primary': primary,
            'basis_spec': dict(basis_spec),
            'lag_diagnostics': {
                'lag_M': lag_eff,
                'xcorr_peak': None,
                'lag_source': 'frozen_basis_spec',
                'clock_rate': c_clock,
                'clock_source': 'frozen_basis_spec',
                'clock_meta': {},
                'dc_offset_abs': float(abs(dc_c0)),
                'dc_offset_rel': float(abs(dc_c0) / max(rms_n22, 1.0e-30)),
                'dc_offset_cycles': int(dc_n_cyc),
                'omega_dot_fixed': wd_fixed,
            },
            'preprocessing': {k: v for k, v in pre.items() if not isinstance(v, np.ndarray)},
        }

    # Causal complex DC offset removal before computing unwrapped GW phase.
    dc_u_lo = min(120.0, 0.3 * u_end_avail)
    dc_c0 = 0.0 + 0.0j
    dc_n_cyc = 0
    rms_n22 = float(np.sqrt(np.mean(np.abs(n22_pfx[u_pfx >= dc_u_lo]) ** 2))) if np.any(u_pfx >= dc_u_lo) else float(np.sqrt(np.mean(np.abs(n22_pfx) ** 2)))
    if remove_dc_offset and u_end_avail >= 240.0:
        n22_clean, dc_c0, dc_n_cyc = _remove_complex_dc_offset(u_pfx, n22_pfx, u_lo=dc_u_lo, u_hi=u_end_avail)
    else:
        n22_clean = n22_pfx
    phi_N = np.unwrap(-np.angle(n22_clean))

    u_pre = max(float(u_pfx[0]), float(u_pre_start))
    if u_end_avail - u_pre < 150.0:
        return {
            'status': 'insufficient_duration',
            'reason': f'Bondi prefix [{u_pre:.1f}, {u_end_avail:.1f}] too short for filtering',
        }

    if clock_rate is not None:
        c_clock = float(clock_rate)
        if not (math.isfinite(c_clock) and c_clock > 0.0):
            raise ValueError(f'clock_rate must be positive and finite, got {c_clock}')
        clock_source = 'user_override'
        clock_meta: dict[str, Any] = {}
    else:
        c_clock, clock_source, clock_meta = _estimate_bondi_clock_rate(
            u_pfx, phi_N, traj, bondi_data,
            t_prefix_end=u_end_avail,
            lag_init=(float(lag_M) if lag_M is not None else 25.0),
        )

    lag_source_eff = str(lag_source)

    def _build_pre_and_lag(c_val: float, use_l2: bool):
        t_em_arr = u_pfx / c_val
        om_em_arr = 0.5 * _local_poly_eval_and_deriv(t_em_arr, phi_N, window_M=10.0, poly_order=4, deriv_order=1)
        if remove_2omega:
            om_em_arr, _ = _project_out_2omega_from_omega(
                t_em_arr, om_em_arr, phi_N, t_lo=u_pre / c_val, t_hi=float(t_em_arr[-1]) - 10.0,
            )
        pre_loc = preprocess_hyperboloidal_omega(
            t_em_arr, om_em_arr, t_pre_start=u_pre / c_val, t_prefix_end=float(t_em_arr[-1]),
            dt_uniform=0.5, cutoff_factor=cutoff_factor,
        )
        if lag_M is not None:
            lag_loc, xc_loc, src_loc = float(lag_M), None, lag_source_eff
        else:
            lag_loc, xc_loc, src_loc = _estimate_bondi_retarded_lag(
                pre_loc, traj, t_prefix_end=float(t_em_arr[-1]),
                t_min_overlap=max(160.0, u_pre / c_val + 40.0),
                prefer_l2_omega=use_l2,
            )
        return pre_loc, lag_loc, xc_loc, src_loc

    pre, lag_eff, xcorr_peak, lag_source_eff = _build_pre_and_lag(c_clock, clock_source == 'phase_match_traj')
    # The phase-matched clock rate depends on the lag used to pair u_B with t_orb (d ln c / d lag
    # ~ Omega_dot / Omega, i.e. ~1e-3 for a 5 M mismatch), and that clock error feeds back into the
    # L2 lag. The feedback slope d(lag_out)/d(lag_in) is ~0.25 at e = 1e-2 but tends to 1 as e -> 0,
    # so iterate to a fixed point and record whether it was reached: only then is the lag lockable.
    lag_converged = False
    if clock_rate is None and lag_M is None and clock_source == 'phase_match_traj':
        lag_seed = 25.0
        for _ in range(4):
            if abs(lag_eff - lag_seed) <= 0.5:
                lag_converged = True
                break
            lag_seed = lag_eff
            c_ref, src_ref, meta_ref = _estimate_bondi_clock_rate(
                u_pfx, phi_N, traj, bondi_data,
                t_prefix_end=u_end_avail, lag_init=lag_seed,
            )
            if src_ref != 'phase_match_traj':
                break
            c_clock, clock_source, clock_meta = c_ref, src_ref, meta_ref
            pre, lag_eff, xcorr_peak, lag_source_eff = _build_pre_and_lag(c_clock, True)
    # With a frozen lag, still measure the free one as an alignment diagnostic.
    lag_measured: float | None = float(lag_eff) if lag_source_eff in MEASURED_LAG_SOURCES else None
    if lag_M is not None and traj is not None:
        lag_diag, xc_diag, src_diag = _estimate_bondi_retarded_lag(
            pre, traj, t_prefix_end=float(pre['t_prefix_end']),
            t_min_overlap=max(160.0, u_pre / c_clock + 40.0),
            prefer_l2_omega=clock_source == 'phase_match_traj',
        )
        if src_diag in MEASURED_LAG_SOURCES:
            lag_measured, xcorr_peak = float(lag_diag), xc_diag

    om_bar = pre['omega_bar']
    T_orb = 2.0 * math.pi / om_bar
    x_pn = (float(M) * om_bar) ** (2.0 / 3.0)
    T_r_est = T_orb / max(0.55, min(1.0, 1.0 - 3.0 * x_pn))

    t_eff = pre['t'] - lag_eff
    win_lo = float(t_eff[0]) + float(left_trim_M)
    win_hi = float(t_eff[-1]) - max(40.0, float(trim_right_M))
    usable_span = win_hi - win_lo
    if usable_span < 0.8 * T_r_est:
        return {
            'status': 'insufficient_duration',
            'observable': 'bondi-news',
            'reason': f'usable Bondi window [{win_lo:.1f}, {win_hi:.1f}] ({usable_span:.1f} M) < 0.8 T_r ({0.8 * T_r_est:.1f} M)',
            'lag_diagnostics': {
                'lag_M': lag_eff, 'xcorr_peak': xcorr_peak, 'lag_source': lag_source_eff,
                'clock_rate': float(c_clock), 'clock_source': clock_source, 'clock_meta': clock_meta,
                'dc_offset_abs': float(abs(dc_c0)),
                'dc_offset_rel': float(abs(dc_c0) / max(rms_n22, 1.0e-30)),
                'dc_offset_cycles': int(dc_n_cyc),
            },
            'preprocessing': {k: v for k, v in pre.items() if not isinstance(v, np.ndarray)},
            'T_r_est': T_r_est,
            'recommended_t_end': u_pre + float(left_trim_M) * c_clock + 1.75 * T_r_est * c_clock + max(40.0, float(trim_right_M)) * c_clock,
        }

    mw = (t_eff >= win_lo) & (t_eff <= win_hi)
    if np.sum(mw) < 25:
        return {'status': 'insufficient_duration', 'observable': 'bondi-news', 'reason': 'fewer than 25 filtered Bondi samples'}

    # Anchor radial-frequency chirp to data-measured secular inspiral slope (zero for constant-freq signals).
    wd_sec = _estimate_secular_omega_dot_r(t_eff[mw], pre['omega_filt'][mw], om_bar, M=M, eta=eta)
    if include_chirp is False:
        chirp_eff = False
        wd_fixed: float | None = None
    elif include_chirp is True:
        chirp_eff = True
        wd_fixed = wd_sec if wd_sec > 1.0e-8 else None
    else:
        if wd_sec > 1.0e-8:
            chirp_eff = True
            wd_fixed = wd_sec
        else:
            chirp_eff = False
            wd_fixed = None

    anchor = _resolve_omega_r_anchor(
        t_eff[mw], pre['omega_filt'][mw], om_bar,
        mode=omega_r_anchor, scale=omega_r_anchor_scale, rel_sigma=omega_r_anchor_rel_sigma,
        traj=traj, t_prefix_end=float(pre['t_prefix_end']),
        M=M, eta=eta, masses=masses, spins=spins,
    )
    anchor_spec = _anchor_spec(anchor) if anchor is not None else {}
    anchor_kw = _anchor_kwargs(anchor_spec)

    primary = fit_omega_dot_varpro(
        t_eff[mw], pre['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
        include_chirp=chirp_eff, omega_dot_fixed=wd_fixed, include_13_8=False,
        filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        omega_scale=omega_scale, omega_r_scale=omega_r_scale, **anchor_kw,
    )
    # Gauge-invariant Shaikh e_gw_news strictly in Bondi retarded time u_B (independent of c_clock).
    e_gw_news, e_gw_news_method = _shaikh_e_gw_from_series(
        pre['t'][mw] * c_clock, pre['omega_filt'][mw] / c_clock, om_bar / c_clock, pre['dt_uniform'] * c_clock,
    )

    basis_out = {
        'observable': 'bondi-news',
        'u_pre_start': float(u_pre),
        't_pre_start': float(pre['t_pre_start']),
        'u_prefix_end': float(u_end_avail),
        't_prefix_end': float(pre['t_prefix_end']),
        'bondi_clock_rate': float(c_clock),
        'bondi_lag_M': float(lag_eff),
        'bondi_dc_remove': bool(remove_dc_offset),
        'bondi_dc_u_lo': float(dc_u_lo),
        'bondi_remove_2omega': bool(remove_2omega),
        't_min': win_lo,
        't_max': win_hi,
        't_ref': float(t_ref),
        'omega_cut': float(pre['omega_cut']),
        'filter_order': int(pre['filter_order']),
        'pad_M': float(pre['pad_M']),
        'include_chirp': bool(chirp_eff),
        'omega_dot_fixed': (float(wd_fixed) if wd_fixed is not None else None),
        'include_13_8': False,
        'include_spin_spin': False,
        'omega_scale': float(primary['omega_scale']),
        'omega_r_scale': float(primary['omega_r_scale']),
        'omega_bar_ref': float(om_bar),
        **anchor_spec,
    }

    model_es = [primary['e_omega']]
    alt_chirp = fit_omega_dot_varpro(
        t_eff[mw], pre['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
        include_chirp=not chirp_eff, omega_dot_fixed=None, include_13_8=False,
        filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'], **anchor_kw,
    )
    if alt_chirp['success'] and alt_chirp['periastron_ok']:
        model_es.append(alt_chirp['e_omega'])
    alt_13_8 = fit_omega_dot_varpro(
        t_eff[mw], pre['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
        include_chirp=chirp_eff, omega_dot_fixed=wd_fixed, include_13_8=True,
        filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'], **anchor_kw,
    )
    if alt_13_8['success'] and alt_13_8['periastron_ok']:
        model_es.append(alt_13_8['e_omega'])

    window_results: list[dict[str, float]] = []
    if window_scan:
        T_r_fit = 2.0 * math.pi / primary['omega_r']
        shift = 0.12 * T_r_fit
        cands = [
            (max(float(t_eff[0]) + 35.0, win_lo - shift), win_hi),
            (win_lo + shift, win_hi),
            (win_lo, min(float(t_eff[-1]) - 35.0, win_hi + 20.0)),
            (win_lo, max(win_lo + 1.05 * T_r_fit, win_hi - 20.0)),
            (win_lo + 0.5 * shift, max(win_lo + 1.05 * T_r_fit, float(t_eff[-1]) - 80.0)),
        ]
        seen = set()
        for wl, wh in cands:
            wl, wh = round(float(wl), 1), round(float(wh), 1)
            if (wl, wh) in seen or wh - wl < 1.0 * T_r_fit or wh > float(t_eff[-1]) - 35.0:
                continue
            seen.add((wl, wh))
            ms = (t_eff >= wl) & (t_eff <= wh)
            if np.sum(ms) < 25:
                continue
            rf = fit_omega_dot_varpro(
                t_eff[ms], pre['domega_filt'][ms], om_bar,
                M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
                include_chirp=chirp_eff, omega_dot_fixed=wd_fixed, include_13_8=False,
                filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
                omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'], **anchor_kw,
            )
            if rf['success'] and rf['periastron_ok']:
                window_results.append({
                    't_min': wl, 't_max': wh,
                    'e_omega': rf['e_omega'],
                    'omega_r': rf['omega_r'],
                    'phi_ref': rf['phi_ref'],
                    'res_over_amp': rf['res_over_amp'],
                })

    win_es = [primary['e_omega']] + [r['e_omega'] for r in window_results]
    sigma_fit = float(primary['e_sigma_fit'])
    sigma_window = float(np.std(win_es)) if len(win_es) > 1 else 0.0
    sigma_model = float(np.std(model_es)) if len(model_es) > 1 else 0.0
    # Amplitude response to the anchor uncertainty (the fit covariance no longer contains omega_r).
    sigma_anchor = 0.0
    if anchor is not None and anchor['rel_sigma'] > 0.0:
        e_shift = []
        for sgn in (-1.0, 1.0):
            w_shift = float(anchor['omega_r']) * (1.0 + sgn * float(anchor['rel_sigma']))
            rf = fit_omega_dot_varpro(
                t_eff[mw], pre['domega_filt'][mw], om_bar,
                M=M, eta=eta, t_ref=t_ref,
                include_chirp=chirp_eff, omega_dot_fixed=wd_fixed, include_13_8=False,
                filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
                omega_r_anchor=(w_shift, float(anchor['t_anchor'])),
            )
            e_shift.append(abs(rf['e_omega'] - primary['e_omega']))
        sigma_anchor = float(max(e_shift))
    sigma_res = float(resolution_error_floor)
    sigma_eff = math.sqrt(
        sigma_fit ** 2 + sigma_window ** 2 + sigma_model ** 2 + sigma_anchor ** 2 + sigma_res ** 2
    )

    status = 'ok'
    flags: list[str] = []
    if not primary['success']:
        status = 'fit_failed'
        flags.append('varpro_did_not_converge')
    elif not primary['periastron_ok']:
        status = 'gauge_contamination'
        flags.append(f'periastron_ratio_out_of_range:{primary["periastron_ratio"]:.3f}')
    if primary['n_radial_periods'] < 1.2:
        if status == 'ok':
            status = 'insufficient_duration'
        flags.append(f'short_radial_coverage:{primary["n_radial_periods"]:.2f}_periods')
    if primary['res_over_amp'] > 0.6:
        if status == 'ok':
            status = 'measurement_floor'
        flags.append(f'high_res_over_amp:{primary["res_over_amp"]:.3f}')
    if primary['e_omega'] <= 2.0 * sigma_eff and status == 'ok':
        status = 'measurement_floor'
        flags.append('eccentricity_below_2sigma_eff')

    return {
        'status': status,
        'mode': 'ensemble',
        'observable': 'bondi-news',
        'flags': flags,
        'primary': primary,
        'uncertainty': {
            'sigma_fit': sigma_fit,
            'sigma_window': sigma_window,
            'sigma_model': sigma_model,
            'sigma_anchor': sigma_anchor,
            'sigma_resolution': sigma_res,
            'sigma_eff': sigma_eff,
        },
        'basis_spec': basis_out,
        'omega_r_anchor': anchor,
        'lag_diagnostics': {
            'lag_M': float(lag_eff),
            'lag_measured_M': lag_measured,
            'lag_converged': lag_converged,
            'xcorr_peak': xcorr_peak,
            'lag_source': lag_source_eff,
            'clock_rate': float(c_clock),
            'clock_source': clock_source,
            'clock_meta': clock_meta,
            'dc_offset_re': float(dc_c0.real),
            'dc_offset_im': float(dc_c0.imag),
            'dc_offset_abs': float(abs(dc_c0)),
            'dc_offset_rel': float(abs(dc_c0) / max(rms_n22, 1.0e-30)),
            'dc_offset_cycles': int(dc_n_cyc),
            'omega_dot_secular_pn': float(wd_sec),
            'omega_dot_fixed': (float(wd_fixed) if wd_fixed is not None else None),
        },
        'shaikh_e_gw_news': e_gw_news if math.isfinite(e_gw_news) else None,
        'shaikh_e_gw_news_method': e_gw_news_method,
        'preprocessing': {k: v for k, v in pre.items() if not isinstance(v, np.ndarray)},
        'window_scan': window_results,
        'crosschecks': {'alt_chirp': alt_chirp, 'alt_13_8': alt_13_8},
    }


def _estimate_gauge_lag(t: np.ndarray, omega: np.ndarray, t_settle: float = 100.0) -> float:
    """Estimate effective zero-shift initial gauge phase lag ``dt_gauge`` where ``Phi_sec(dt_gauge)=0``."""
    m = (t >= t_settle) & (t <= min(float(t[-1]), t_settle + 400.0))
    if np.sum(m) < 10:
        return 0.0
    tw = t[m]
    phi = np.zeros_like(t)
    phi[1:] = np.cumsum(0.5 * (omega[:-1] + omega[1:]) * np.diff(t))
    p1 = np.polyfit(tw, phi[m], 1)
    if p1[0] <= 0.0:
        return 0.0
    return float(-p1[1] / p1[0])


def estimate_eccentricity_ensemble(
    traj: Mapping[str, Any],
    *,
    M: float = 1.0,
    eta: float = 0.25,
    spins: Sequence[Sequence[float]] | None = None,
    masses: Sequence[float] | None = None,
    t_min: float | None = None,
    t_max: float | None = None,
    t_pre_start: float | None = None,
    t_prefix_end: float | None = None,
    t_ref: float = 0.0,
    trim_right_M: float = 60.0,
    cutoff_factor: float = 1.55,
    include_chirp: bool | None = None,
    omega_scale: float | None = None,
    omega_r_scale: float | None = None,
    basis_spec: Mapping[str, Any] | None = None,
    bondi_data: Mapping[str, Any] | None = None,
    window_scan: bool = True,
    resolution_error_floor: float = 0.0,
    omega_r_anchor: str = 'auto',
    omega_r_anchor_scale: float | None = None,
    omega_r_anchor_rel_sigma: float = 0.01,
) -> dict[str, Any]:
    """Full hyperboloidal eccentricity analysis with ensemble uncertainty & fixed-basis mode.

    If ``basis_spec`` is supplied, refits on that exact window, filter cutoff,
    epoch, chirp setting, and normalization scales (for exact Broyden secants).

    ``primary`` always fits ``omega_r`` freely. The returned ``control_fit`` repeats it on the
    same window with ``omega_r`` anchored (``None`` for ``omega_r_anchor='free'``): amplitudes agree,
    but its quadratures at ``t_ref`` do not inherit the 2-4% trial-to-trial drift of the free
    ``omega_r``, so it is the residual to use for momentum control. ``spins`` enter the anchor
    through their components along the orbital axis ``z``.
    """
    from hyperboloidal_parameter_control import fit_eccentricity_correction

    orb = reconstruct_orbital_series(traj)
    t_all = orb['t']
    om_all = orb['omega']
    t_end_avail = float(t_all[-1]) if t_prefix_end is None else min(float(t_all[-1]), float(t_prefix_end))
    in_plane_spins = False
    if spins is not None:
        sa = np.asarray(spins, dtype=np.float64)
        if sa.shape == (2, 3) and float(np.max(np.abs(sa[:, :2]))) > 1.0e-4:
            in_plane_spins = True

    if basis_spec is not None:
        t_pre = float(basis_spec['t_pre_start'])
        t_pfx_hi = min(t_end_avail, float(basis_spec['t_prefix_end']))
        win_lo = float(basis_spec['t_min'])
        win_hi = float(basis_spec['t_max'])
        t_ref_eff = float(basis_spec['t_ref'])
        w_cut_ov = float(basis_spec['omega_cut'])
        filt_ord = int(basis_spec['filter_order'])
        pad_M_eff = float(basis_spec.get('pad_M', 180.0))
        chirp_eff = bool(basis_spec['include_chirp'])
        inc_13_8 = bool(basis_spec.get('include_13_8', False))
        om_scale_eff = float(basis_spec['omega_scale'])
        wr_scale_eff = float(basis_spec['omega_r_scale'])
        om_bar_ov = float(basis_spec.get('omega_bar_ref', om_scale_eff))
        use_ss = bool(basis_spec.get('include_spin_spin', in_plane_spins))
        pre = preprocess_hyperboloidal_omega(
            t_all, om_all,
            t_pre_start=t_pre, t_prefix_end=t_pfx_hi,
            omega_cut_override=w_cut_ov, filter_order=filt_ord,
            pad_M=pad_M_eff, omega_ref_override=om_bar_ov,
        )
        mw = (pre['t'] >= win_lo) & (pre['t'] <= win_hi)
        if np.sum(mw) < 20:
            raise ValueError(f'fixed basis_spec window [{win_lo}, {win_hi}] has < 20 filtered samples')
        ss_phase = _spin_spin_phase(pre['t'][mw], t_all, orb, spins, masses) if use_ss else None
        primary = fit_omega_dot_varpro(
            pre['t'][mw], pre['domega_filt'][mw], pre['omega_bar'],
            M=M, eta=eta, t_ref=t_ref_eff, omega_seed=pre['omega_seed'],
            include_chirp=chirp_eff, include_13_8=inc_13_8,
            spin_spin_phase=ss_phase, filter_order=filt_ord, omega_cut=pre['omega_cut'],
            omega_scale=om_scale_eff, omega_r_scale=wr_scale_eff,
            omega_dot_fixed=basis_spec.get('omega_dot_fixed'), **_anchor_kwargs(basis_spec),
        )
        return {
            'status': 'ok' if primary['success'] else 'fit_failed',
            'mode': 'fixed_basis',
            'primary': primary,
            'basis_spec': dict(basis_spec),
            'preprocessing': {k: v for k, v in pre.items() if not isinstance(v, np.ndarray)},
        }

    # Automatic relaxation detection and window placement.
    relax = detect_relaxation_time(t_all[t_all <= t_end_avail], om_all[t_all <= t_end_avail])
    t_pre = float(t_pre_start) if t_pre_start is not None else relax['t_pre_start']
    pre = preprocess_hyperboloidal_omega(
        t_all, om_all,
        t_pre_start=t_pre, t_prefix_end=t_end_avail,
        cutoff_factor=cutoff_factor,
    )
    om_bar = pre['omega_bar']
    T_orb = 2.0 * math.pi / om_bar
    x_pn = (float(M) * om_bar) ** (2.0 / 3.0)
    T_r_est = T_orb / max(0.55, min(1.0, 1.0 - 3.0 * x_pn))

    win_lo = float(t_min) if t_min is not None else max(relax['t_min_suggested'], t_pre + 40.0)
    win_hi = float(t_max) if t_max is not None else (t_end_avail - max(40.0, float(trim_right_M)))
    usable_span = win_hi - win_lo
    if usable_span < 0.8 * T_r_est:
        return {
            'status': 'insufficient_duration',
            'reason': f'usable window [{win_lo:.1f}, {win_hi:.1f}] ({usable_span:.1f} M) < 0.8 T_r ({0.8 * T_r_est:.1f} M)',
            'relaxation': relax,
            'preprocessing': {k: v for k, v in pre.items() if not isinstance(v, np.ndarray)},
            'T_r_est': T_r_est,
            'recommended_t_end': win_lo + 1.75 * T_r_est + max(40.0, float(trim_right_M)),
        }

    chirp_eff = (usable_span >= 2.2 * T_r_est) if include_chirp is None else bool(include_chirp)
    mw = (pre['t'] >= win_lo) & (pre['t'] <= win_hi)
    if np.sum(mw) < 25:
        return {
            'status': 'insufficient_duration',
            'reason': f'fewer than 25 filtered samples in [{win_lo:.1f}, {win_hi:.1f}]',
            'relaxation': relax,
        }

    ss_phase = _spin_spin_phase(pre['t'][mw], t_all, orb, spins, masses) if in_plane_spins else None
    primary = fit_omega_dot_varpro(
        pre['t'][mw], pre['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
        include_chirp=chirp_eff, include_13_8=False,
        spin_spin_phase=ss_phase,
        filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        omega_scale=omega_scale, omega_r_scale=omega_r_scale,
    )
    # Build canonical fixed basis_spec for exact future Broyden secants.
    basis_out = {
        't_pre_start': float(pre['t_pre_start']),
        't_prefix_end': float(pre['t_prefix_end']),
        't_min': win_lo,
        't_max': win_hi,
        't_ref': float(t_ref),
        'omega_cut': float(pre['omega_cut']),
        'filter_order': int(pre['filter_order']),
        'pad_M': float(pre['pad_M']),
        'include_chirp': bool(chirp_eff),
        'include_13_8': False,
        'include_spin_spin': bool(in_plane_spins),
        'omega_scale': float(primary['omega_scale']),
        'omega_r_scale': float(primary['omega_r_scale']),
        'omega_bar_ref': float(om_bar),
    }

    # Same window with an anchored radial frequency and secular chirp, for momentum control.
    anchor = _resolve_omega_r_anchor(
        pre['t'][mw], pre['omega_filt'][mw], om_bar,
        mode=omega_r_anchor, scale=omega_r_anchor_scale, rel_sigma=omega_r_anchor_rel_sigma,
        traj=traj, t_prefix_end=float(pre['t_prefix_end']),
        M=M, eta=eta, masses=masses, spins=spins,
    )
    control_fit = None
    control_spec = None
    if anchor is not None:
        wd_sec = _estimate_secular_omega_dot_r(pre['t'][mw], pre['omega_filt'][mw], om_bar, M=M, eta=eta)
        chirp_ctl = wd_sec > 1.0e-8
        control_spec = {
            **basis_out,
            'include_chirp': chirp_ctl,
            'omega_dot_fixed': (float(wd_sec) if chirp_ctl else None),
            **_anchor_spec(anchor),
        }
        control_fit = fit_omega_dot_varpro(
            pre['t'][mw], pre['domega_filt'][mw], om_bar,
            M=M, eta=eta, t_ref=t_ref,
            include_chirp=chirp_ctl, omega_dot_fixed=control_spec['omega_dot_fixed'], include_13_8=False,
            spin_spin_phase=ss_phase,
            filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
            omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'],
            **_anchor_kwargs(control_spec),
        )

    # Gauge lag sensitivity rotation (diagnostic only).
    dt_gauge = _estimate_gauge_lag(t_all[t_all <= t_end_avail], om_all[t_all <= t_end_avail])
    cov_m = np.asarray(primary['cov_C_ref'], dtype=np.float64)
    c_cg, c_sg, _, _ = _rotate_quadratures(
        primary['C_c'], primary['C_s'], cov_m, primary['omega_r_ref'], primary['omega_dot'], t_ref, dt_gauge,
    )
    primary['dt_gauge_est'] = dt_gauge
    primary['C_c_at_dt_gauge'] = c_cg
    primary['C_s_at_dt_gauge'] = c_sg

    # Cross-check estimators on the same raw interior window.
    mr = (t_all >= win_lo) & (t_all <= win_hi)
    crosschecks: dict[str, Any] = {}
    if np.sum(mr) >= 25:
        crosschecks['omega_direct'] = fit_omega_direct_varpro(
            t_all[mr], om_all[mr], om_bar, M=M, eta=eta, t_ref=t_ref,
            omega_seed=pre['omega_seed'], include_chirp=chirp_eff,
        )
        crosschecks['phase'] = fit_phase_varpro(
            t_all[mr], orb['phi_cum'][mr], om_bar, t_ref=t_ref,
        )
        try:
            d0 = float(orb['D_phys'][0])
            sep_fit = fit_eccentricity_correction(
                t_all[mr], orb['D_phys'][mr], D0=d0, omega_r=primary['omega_r'], mu=eta * M,
            )
            crosschecks['legacy_separation'] = sep_fit
        except ValueError as exc:
            crosschecks['legacy_separation'] = {'error': str(exc)}

    # Model-sensitivity fits (chirp toggled, 13/8 term toggled).
    model_es = [primary['e_omega']]
    alt_chirp = fit_omega_dot_varpro(
        pre['t'][mw], pre['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
        include_chirp=not chirp_eff, include_13_8=False,
        spin_spin_phase=ss_phase,
        filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'],
    )
    crosschecks['alt_chirp'] = alt_chirp
    if alt_chirp['success'] and alt_chirp['periastron_ok']:
        model_es.append(alt_chirp['e_omega'])

    alt_13_8 = fit_omega_dot_varpro(
        pre['t'][mw], pre['domega_filt'][mw], om_bar,
        M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
        include_chirp=chirp_eff, include_13_8=True,
        spin_spin_phase=ss_phase,
        filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
        omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'],
    )
    crosschecks['alt_13_8'] = alt_13_8
    if alt_13_8['success'] and alt_13_8['periastron_ok']:
        model_es.append(alt_13_8['e_omega'])

    # Window & right-trim ensemble scan.
    window_results: list[dict[str, float]] = []
    if window_scan:
        T_r_fit = 2.0 * math.pi / primary['omega_r']
        shift = 0.12 * T_r_fit
        cands = [
            (max(t_pre + 40.0, win_lo - shift), win_hi),
            (win_lo + shift, win_hi),
            (win_lo, min(t_end_avail - 40.0, win_hi + 20.0)),
            (win_lo, max(win_lo + 1.1 * T_r_fit, win_hi - 20.0)),
            (win_lo + 0.5 * shift, max(win_lo + 1.1 * T_r_fit, t_end_avail - 80.0)),
        ]
        seen = set()
        for wl, wh in cands:
            wl, wh = round(float(wl), 1), round(float(wh), 1)
            if (wl, wh) in seen or wh - wl < 1.0 * T_r_fit or wh > t_end_avail - 35.0:
                continue
            seen.add((wl, wh))
            ms = (pre['t'] >= wl) & (pre['t'] <= wh)
            if np.sum(ms) < 25:
                continue
            ss_s = _spin_spin_phase(pre['t'][ms], t_all, orb, spins, masses) if in_plane_spins else None
            rf = fit_omega_dot_varpro(
                pre['t'][ms], pre['domega_filt'][ms], om_bar,
                M=M, eta=eta, t_ref=t_ref, omega_seed=pre['omega_seed'],
                include_chirp=chirp_eff, include_13_8=False,
                spin_spin_phase=ss_s,
                filter_order=pre['filter_order'], omega_cut=pre['omega_cut'],
                omega_scale=primary['omega_scale'], omega_r_scale=primary['omega_r_scale'],
            )
            if rf['success'] and rf['periastron_ok']:
                window_results.append({
                    't_min': wl, 't_max': wh,
                    'e_omega': rf['e_omega'],
                    'omega_r': rf['omega_r'],
                    'phi_ref': rf['phi_ref'],
                    'res_over_amp': rf['res_over_amp'],
                })

    win_es = [primary['e_omega']] + [r['e_omega'] for r in window_results]
    sigma_fit = float(primary['e_sigma_fit'])
    sigma_window = float(np.std(win_es)) if len(win_es) > 1 else 0.0
    sigma_model = float(np.std(model_es)) if len(model_es) > 1 else 0.0
    sigma_res = float(resolution_error_floor)
    sigma_eff = math.sqrt(sigma_fit ** 2 + sigma_window ** 2 + sigma_model ** 2 + sigma_res ** 2)

    # Bondi independent waveform cross-check if provided.
    bondi_report = None
    if bondi_data is not None:
        bondi_report = analyze_bondi_waveform_eccentricity(bondi_data, M=M, eta=eta)

    # Explicit status / contamination / floor classification.
    status = 'ok'
    flags: list[str] = []
    if not primary['success']:
        status = 'fit_failed'
        flags.append('varpro_did_not_converge')
    elif not primary['periastron_ok']:
        status = 'gauge_contamination'
        flags.append(f'periastron_ratio_out_of_range:{primary["periastron_ratio"]:.3f}')
    elif primary['filter_gain_warning']:
        flags.append(f'low_filter_gain_at_omega_r:{primary["filter_gain"]:.3f}')

    if primary['n_radial_periods'] < 1.2:
        if status == 'ok':
            status = 'insufficient_duration'
        flags.append(f'short_radial_coverage:{primary["n_radial_periods"]:.2f}_periods')
    if primary['res_over_amp'] > 0.6:
        if status == 'ok':
            status = 'measurement_floor'
        flags.append(f'high_res_over_amp:{primary["res_over_amp"]:.3f}')
    if primary['e_omega'] <= 2.0 * sigma_eff and status == 'ok':
        status = 'measurement_floor'
        flags.append('eccentricity_below_2sigma_eff')

    if 'omega_direct' in crosschecks:
        e_dir = crosschecks['omega_direct']['e_omega']
        dir_roa = crosschecks['omega_direct'].get('res_over_amp', 0.0)
        if primary['e_omega'] > 2.0e-3 and abs(e_dir - primary['e_omega']) > 0.5 * primary['e_omega']:
            flags.append(f'omega_direct_disagreement:{e_dir:.4e}_vs_{primary["e_omega"]:.4e}')
        if (dir_roa > 1.5 and primary['res_over_amp'] > 0.25
                and (pre['cavity_to_orbital_rms'] < 0.5 or pre['cavity_to_orbital_peak'] < 2.2)
                and status == 'ok'):
            status = 'measurement_floor'
            flags.append(f'unfiltered_omega_noise_floor:res_over_amp={dir_roa:.2f}')

    return {
        'status': status,
        'mode': 'ensemble',
        'flags': flags,
        'primary': primary,
        'uncertainty': {
            'sigma_fit': sigma_fit,
            'sigma_window': sigma_window,
            'sigma_model': sigma_model,
            'sigma_resolution': sigma_res,
            'sigma_eff': sigma_eff,
        },
        'basis_spec': basis_out,
        'control_fit': control_fit,
        'control_basis_spec': control_spec,
        'omega_r_anchor': anchor,
        'relaxation': relax,
        'preprocessing': {k: v for k, v in pre.items() if not isinstance(v, np.ndarray)},
        'window_scan': window_results,
        'crosschecks': crosschecks,
        'bondi': bondi_report,
    }
