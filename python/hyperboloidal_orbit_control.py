"""Two-parameter orbital momentum controller for hyperboloidal BBH eccentricity reduction.

Controls physical Bowen--York orbital momenta ``(P_t, P_r)`` in the orbital triad
``(n_hat, lam_hat, L_hat)`` with ``P_A = P_r n_hat + P_t lam_hat``, ``P_B = -P_A``
(``P_t > 0`` for positive orbital angular momentum, ``P_r < 0`` for inspiral).

Features:
- Dimensionless state ``x = (P_t / P_*, P_r / P_*)`` with ``P_* = mu_* D_0 Omega_*``
  and residual ``F(x) = (-C_s, -C_c) / (2 Omega_* omega_*)``.
- Exact 3.5PN ADM Hamiltonian linearized response prior (``adm-3p5pn``, default),
  plus ``ramos-1pn`` (arXiv:1810.00036 Eqs. 69--70) and ``sxs-improved``
  (Buonanno et al. Eq. 78 + Newtonian momentum map).
- Safeguarded Good-Broyden iteration wrapping ``SafeguardedBroyden`` from
  ``hyperboloidal_parameter_control.py``, with strict fixed-basis secant checks,
  damping/halving on rejection, phase-mismatch orthogonal-probe triggering,
  adaptive pilot duration, and JSON state persistence.
- Matched-basis residuals enter only the secant; the residual that drives the next
  step is re-anchored to the accepted trial's full-window fit.
- Directional guard limiting how far the Broyden step may rotate or stretch away
  from the step of the reference (analytic or calibrated) Jacobian.
- Optional two-column finite-difference Jacobian calibration mode referencing a
  fixed relaxed epoch ``t_rel``.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq

from hyperboloidal_hispid import _pn_hamiltonian_total
from hyperboloidal_parameter_control import SafeguardedBroyden, binary_seed_data


def extract_binary_momentum_frame(
    configuration: Mapping[str, Any],
    *,
    target_masses: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Extract orbital triad, current signed ``(P_t, P_r)``, and reference scales.

    Uses ``target_masses`` (calibrated/target horizon masses in ID hole order
    ``[holeA, holeB]``) for ``mu_*`` and ``M_*`` whenever provided; otherwise
    falls back to the binary reference total mass and seed mass ratio (emitting
    a warning flag so bare puncture masses are not silently mistaken for horizon
    masses).
    """
    holes, momenta, orbit = binary_seed_data(dict(configuration))
    c0 = np.asarray(holes[0].center, dtype=np.float64)
    c1 = np.asarray(holes[1].center, dtype=np.float64)
    sep = c0 - c1
    d0 = float(np.linalg.norm(sep))
    if d0 <= 0.0:
        raise ValueError('binary puncture separation must be positive')
    n_hat = sep / d0

    p0 = np.asarray(momenta[0], dtype=np.float64)
    p1 = np.asarray(momenta[1], dtype=np.float64)
    if np.linalg.norm(p0 + p1) > 1.0e-8 * max(float(np.linalg.norm(p0)), 1.0e-12):
        raise ValueError('orbit controller requires equal-and-opposite orbital momenta P_B = -P_A')

    # Determine orbital normal L_hat from n_hat x P_A (or configured orbital_axis / z-axis).
    L_raw = np.cross(n_hat, p0)
    L_norm = float(np.linalg.norm(L_raw))
    if L_norm > 1.0e-12:
        L_hat = L_raw / L_norm
    else:
        ax = np.asarray(configuration.get('binary', {}).get('orbital_axis', (0.0, 0.0, 1.0)), dtype=np.float64)
        L_hat = ax / np.linalg.norm(ax)
    lam_hat = np.cross(L_hat, n_hat)
    lam_hat /= np.linalg.norm(lam_hat)

    pr = float(np.dot(p0, n_hat))
    pt = float(np.dot(p0, lam_hat))

    seed_m = np.array([holes[0].mass, holes[1].mass], dtype=np.float64)
    seed_s = np.array([holes[0].spin, holes[1].spin], dtype=np.float64)
    if target_masses is not None:
        m_ref = np.asarray(target_masses, dtype=np.float64)
        if m_ref.shape != (2,) or not np.all(np.isfinite(m_ref)) or np.any(m_ref <= 0.0):
            raise ValueError('target_masses must be two positive finite floats in ID hole order')
        mass_source = 'target_horizon_masses'
    else:
        m_ref = seed_m.copy()
        mass_source = 'seed_bare_masses_fallback'

    M_tot = float(np.sum(m_ref))
    mu = float(m_ref[0] * m_ref[1] / M_tot)
    eta = float(mu / M_tot)
    # Dimensionless spins expressed in the same reference masses (S_phys / M_ref^2).
    chi_ref = seed_s / (m_ref[:, None] ** 2)
    triad = np.vstack((n_hat, lam_hat, L_hat))
    chi_loc = chi_ref @ triad.T
    chi_seed_loc = (seed_s / (seed_m[:, None] ** 2)) @ triad.T

    # Retain exact seed centers and input metadata.
    return {
        'centers': [c0.tolist(), c1.tolist()],
        'D0': d0,
        'n_hat': n_hat.tolist(),
        'lam_hat': lam_hat.tolist(),
        'L_hat': L_hat.tolist(),
        'P_t': pt,
        'P_r': pr,
        'P_A': p0.tolist(),
        'P_B': p1.tolist(),
        'masses_ref': m_ref.tolist(),
        'mass_source': mass_source,
        'M': M_tot,
        'mu': mu,
        'eta': eta,
        'seed_masses': seed_m.tolist(),
        'chi_ref_lab': chi_ref.tolist(),
        'chi_ref_triad': chi_loc.tolist(),
        'chi_seed_triad': chi_seed_loc.tolist(),
        'spin_keys_present': [
            k for k in ('spins', 'dimensionless_spins')
            if isinstance(configuration.get('seed_parameters'), dict) and k in configuration['seed_parameters']
        ],
        'reference_mass_scale': float(orbit.get('reference_mass_scale', configuration.get('binary', {}).get('total_mass', 1.0))),
    }


def apply_orbital_momenta(
    configuration: Mapping[str, Any],
    P_t: float,
    P_r: float,
    *,
    target_masses: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Return a deep-copied configuration updating ONLY ``seed_parameters.orbital_momenta``."""
    pt_f, pr_f = float(P_t), float(P_r)
    if not (math.isfinite(pt_f) and math.isfinite(pr_f) and pt_f > 0.0):
        raise ValueError(f'require finite P_t > 0 and finite P_r, got P_t={pt_f}, P_r={pr_f}')
    frame = extract_binary_momentum_frame(configuration, target_masses=target_masses)
    n_hat = np.asarray(frame['n_hat'], dtype=np.float64)
    lam_hat = np.asarray(frame['lam_hat'], dtype=np.float64)
    p_a = pr_f * n_hat + pt_f * lam_hat
    p_b = -p_a

    out = deepcopy(dict(configuration))
    seed_params = deepcopy(dict(out.get('seed_parameters', {})))
    seed_params['orbital_momenta'] = [p_a.tolist(), p_b.tolist()]
    out['seed_parameters'] = seed_params
    # Validate complete configuration through authoritative builder parser.
    binary_seed_data(out)
    return out


def compute_adm_3p5pn_response(
    m1: float,
    m2: float,
    chi1: Sequence[float],
    chi2: Sequence[float],
    D0: float,
    *,
    omega_star: float | None = None,
    omega_r_star: float | None = None,
    omega_mode: str = 'hamiltonian',
    omega_measured: float | None = None,
    cubic_spin_fix: bool = True,
) -> dict[str, Any]:
    """Exact linearized 3.5PN ADM Hamiltonian response at circular reference orbit.

    Uses ``H(r, L, p_r) = H_code(m1/M, m2/M, chi1, chi2, L/r, -p_r, r)`` from
    ``hyperboloidal_hispid._pn_hamiltonian_total`` with canonical ``L = r * P_t``
    held fixed during radial differentiation.

    For residual ``F = (-C_s, -C_c) / (2 * Omega_* * omega_*)`` and dimensionless
    controls ``x = (P_t / P_*, P_r / P_*)`` with ``P_* = mu * D0 * Omega_*``:
    - Aligned spins (``H_{p_r L} = 0``):
      ``dP_r = -C_c / (B * A)``, ``dP_t = +C_s * omega_num / (A * B^2 * r0)``.
    - Generic spins (including ``H_{p_r L}``): exact 2x2 linear inversion.
    """
    if omega_mode not in ('hamiltonian', 'measured'):
        raise ValueError("omega_mode must be 'hamiltonian' or 'measured'")
    m1_f, m2_f, d0_f = float(m1), float(m2), float(D0)
    M = m1_f + m2_f
    mu1, mu2 = m1_f / M, m2_f / M
    mu_phys = m1_f * m2_f / M
    r0 = d0_f / M
    c1 = tuple(float(v) for v in chi1)
    c2 = tuple(float(v) for v in chi2)

    def H(r: float, L: float, pr_out: float) -> float:
        return float(_pn_hamiltonian_total(mu1, mu2, c1, c2, L / r, -pr_out, r, cubic_spin_fix=cubic_spin_fix))

    # Locate circular orbit L_c solving dH/dr|_L = 0 at p_r = 0.
    L_newt = (mu1 * mu2) * math.sqrt(r0)
    def dH_dr(L: float, h_r: float = 1.0e-5 * r0) -> float:
        return (H(r0 + h_r, L, 0.0) - H(r0 - h_r, L, 0.0)) / (2.0 * h_r)

    lo_L, hi_L = 0.65 * L_newt, 1.45 * L_newt
    f_lo, f_hi = dH_dr(lo_L), dH_dr(hi_L)
    if f_lo * f_hi > 0.0:
        raise ValueError(f'failed to bracket 3.5PN circular L_c at r/M={r0:.3f} (f_lo={f_lo:.3e}, f_hi={f_hi:.3e})')
    L_c = float(brentq(dH_dr, lo_L, hi_L, xtol=1.0e-12, rtol=1.0e-12))
    pt_c = L_c / r0

    def _second_derivs(scale: float) -> tuple[float, float, float, float, float]:
        hr = 1.0e-4 * r0 * scale
        hL = 1.0e-4 * L_c * scale
        hp = 1.0e-4 * max(abs(pt_c), 1.0e-3) * scale
        H0 = H(r0, L_c, 0.0)
        A = (H(r0, L_c, hp) - 2.0 * H0 + H(r0, L_c, -hp)) / (hp * hp)
        K = (H(r0 + hr, L_c, 0.0) - 2.0 * H0 + H(r0 - hr, L_c, 0.0)) / (hr * hr)
        B = (
            H(r0 + hr, L_c + hL, 0.0) - H(r0 + hr, L_c - hL, 0.0)
            - H(r0 - hr, L_c + hL, 0.0) + H(r0 - hr, L_c - hL, 0.0)
        ) / (4.0 * hr * hL)
        C_cross = (
            H(r0, L_c + hL, hp) - H(r0, L_c - hL, hp)
            - H(r0, L_c + hL, -hp) + H(r0, L_c - hL, -hp)
        ) / (4.0 * hL * hp)
        om_H = (H(r0, L_c + hL, 0.0) - H(r0, L_c - hL, 0.0)) / (2.0 * hL)
        return A, B, K, C_cross, om_H

    A, B, K, C_cross, om_H = _second_derivs(1.0)
    A2, B2, K2, C2, om_H2 = _second_derivs(0.5)
    # Check positivity and FD step-halving convergence.
    if not (A > 0.0 and K > 0.0 and B < 0.0 and om_H > 0.0):
        raise ValueError(f'3.5PN Hessian sign failure: A={A:.3e}, B={B:.3e}, K={K:.3e}, om_H={om_H:.3e}')
    conv_errs = {
        'A': abs(A2 - A) / max(abs(A2), 1.0e-30),
        'B': abs(B2 - B) / max(abs(B2), 1.0e-30),
        'K': abs(K2 - K) / max(abs(K2), 1.0e-30),
        'om_H': abs(om_H2 - om_H) / max(abs(om_H2), 1.0e-30),
    }
    if max(conv_errs.values()) > 1.0e-3:
        raise ValueError(f'3.5PN Hessian FD step-halving failed convergence: {conv_errs}')

    A, B, K, C_cross, om_H = A2, B2, K2, C2, om_H2
    w_H = math.sqrt(A * K)
    if omega_mode == 'measured' and omega_measured is not None:
        w_num = float(omega_measured) * M
    else:
        w_num = w_H

    om_star_n = float(omega_star) * M if omega_star is not None else om_H
    wr_star_n = float(omega_r_star) * M if omega_r_star is not None else w_H
    P_star = mu_phys * d0_f * (om_star_n / M)

    # Response map d(C_c, C_s)/d(dP_t, dP_r) in M=1 units (with dL = r0 * dP_t):
    #   C_c = B * (A * dP_r + C_cross * r0 * dP_t) + (C_cross / A) * (-A * B * r0 * dP_t)
    #       = B * A * dP_r  (note the C_cross*r0*B terms cancel identically in C_c!)
    #   C_s = (B / w_num) * (-A * B * r0 * dP_t) - (C_cross * w_num / A) * (A * dP_r + C_cross * r0 * dP_t)
    #       = -(A * B^2 * r0 / w_num + C_cross^2 * w_num * r0 / A) * dP_t - C_cross * w_num * dP_r
    dCc_dPt = 0.0
    dCc_dPr = B * A
    dCs_dPt = -(A * B * B * r0 / w_num + (C_cross * C_cross * w_num * r0) / A)
    dCs_dPr = -C_cross * w_num

    # Convert to dimensionless F = (-C_s, -C_c) / (2 * om_star_n * wr_star_n)
    # and dimensionless x = (P_t / P_*, P_r / P_*) where dP_k_n = (P_star / M) * dx_k.
    scale = (P_star / M) / (2.0 * om_star_n * wr_star_n)
    J0 = np.array([
        [-dCs_dPt * scale, -dCs_dPr * scale],
        [-dCc_dPt * scale, -dCc_dPr * scale],
    ], dtype=np.float64)

    return {
        'prior': 'adm-3p5pn',
        'omega_mode': omega_mode,
        'J0': J0.tolist(),
        'P_star': P_star,
        'Omega_star': om_star_n / M,
        'omega_r_star': wr_star_n / M,
        'M_Omega_H': om_H,
        'M_omega_H': w_H,
        'M_omega_num': w_num,
        'M_P_t_circ': pt_c,
        'mu_A': (mu1 * mu2) * A,
        'A': A,
        'B': B,
        'K': K,
        'H_prL': C_cross,
        'fd_convergence': conv_errs,
    }


def compute_analytic_response_jacobian(
    prior: str,
    frame: Mapping[str, Any],
    *,
    omega_star: float | None = None,
    omega_r_star: float | None = None,
    omega_mode: str = 'hamiltonian',
    omega_measured: float | None = None,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Compute dimensionless initial Jacobian ``J0 = dF/dx`` for the selected prior.

    Supported priors: ``'adm-3p5pn'`` (default), ``'ramos-1pn'``, ``'sxs-improved'``.
    """
    m1, m2 = float(frame['masses_ref'][0]), float(frame['masses_ref'][1])
    M = m1 + m2
    mu = float(frame['mu'])
    eta = float(frame['eta'])
    d0 = float(frame['D0'])
    c1, c2 = frame['chi_ref_triad'][0], frame['chi_ref_triad'][1]
    pt_cur = float(frame['P_t'])
    om_newt = math.sqrt(M / (d0 ** 3))

    chain = [prior]
    if allow_fallback:
        for alt in ('adm-3p5pn', 'ramos-1pn', 'sxs-improved'):
            if alt not in chain:
                chain.append(alt)

    errors: list[str] = []
    for cand in chain:
        if cand == 'adm-3p5pn':
            try:
                res = compute_adm_3p5pn_response(
                    m1, m2, c1, c2, d0,
                    omega_star=omega_star, omega_r_star=omega_r_star,
                    omega_mode=omega_mode, omega_measured=omega_measured,
                )
                if errors:
                    res['fallback_reasons'] = errors
                return res
            except ValueError as exc:
                errors.append(f'adm-3p5pn: {exc}')
                if not allow_fallback:
                    raise
        elif cand == 'ramos-1pn':
            om_s = float(omega_star) if omega_star is not None else om_newt
            wr_s = float(omega_r_star) if omega_r_star is not None else om_s * (1.0 - 3.0 * (M * om_s) ** (2.0 / 3.0))
            P_star = mu * d0 * om_s
            r0_n = d0 / M
            # From Ramos-Buades Eqs. (69)-(70):
            #   dPt = +Pt * (Cs / (4 * Om0 * wr)) * (1 - (3*eta + 1)/(2*r0_n))
            #   dPr = +(eta * M / (2 * sqrt(r0_n) * Om0 * M)) * (1 + 1/r0_n) * (Cc / wr)
            # In F = (-Cs, -Cc) / (2 * om_s * wr_s) and x = P / P_star:
            #   dx0 = -F0 * (2 * om_s * wr_s / P_star) * [Pt / (4 * om_s * wr_s) * (1 - (3*eta+1)/(2*r0_n))]
            kt = (pt_cur / (2.0 * P_star)) * (1.0 - (3.0 * eta + 1.0) / (2.0 * r0_n))
            kr = (eta / (P_star / M * math.sqrt(r0_n))) * (1.0 + 1.0 / r0_n)
            J0 = np.array([[1.0 / kt, 0.0], [0.0, 1.0 / kr]], dtype=np.float64)
            return {
                'prior': 'ramos-1pn',
                'J0': J0.tolist(),
                'P_star': P_star,
                'Omega_star': om_s,
                'omega_r_star': wr_s,
                'fallback_reasons': errors if errors else None,
            }
        elif cand == 'sxs-improved':
            om_s = float(omega_star) if omega_star is not None else om_newt
            wr_s = float(omega_r_star) if omega_r_star is not None else om_s
            P_star = mu * d0 * om_s
            # Buonanno Eq. (78) + Newt: dPt = (mu*D0/(4*om_s))*Cs, dPr = (mu*D0/(2*om_s))*Cc
            # With F = (-Cs, -Cc)/(2*om_s*wr_s) and x = P/P_star:
            #   J0 = diag(2 * om_s / wr_s, om_s / wr_s) -> diag(2, 1) when wr_s = om_s
            J0 = np.array([
                [2.0 * om_s / wr_s, 0.0],
                [0.0, om_s / wr_s],
            ], dtype=np.float64)
            return {
                'prior': 'sxs-improved',
                'J0': J0.tolist(),
                'P_star': P_star,
                'Omega_star': om_s,
                'omega_r_star': wr_s,
                'fallback_reasons': errors if errors else None,
            }
        else:
            raise ValueError(f'unknown response prior: {prior!r}')

    raise RuntimeError(f'no valid response prior found: {errors}')


def recommended_pilot_end_time(
    e_current: float,
    t_min: float,
    T_r: float,
    *,
    trim_right_M: float = 60.0,
    e_switch: float = 2.0e-3,
    n_orbits_coarse: float = 1.75,
    n_orbits_fine: float = 2.5,
) -> float:
    """Adaptive pilot duration counted in usable radial periods after edge trimming."""
    if float(e_current) > float(e_switch):
        return max(750.0, float(t_min) + float(n_orbits_coarse) * float(T_r) + float(trim_right_M))
    return max(1050.0, float(t_min) + float(n_orbits_fine) * float(T_r) + float(trim_right_M))


class OrbitEccentricityController:
    """Safeguarded Good-Broyden controller over dimensionless ``(P_t/P_*, P_r/P_*)``."""

    def __init__(
        self,
        *,
        P_t: float,
        P_r: float,
        P_star: float,
        omega_star: float,
        omega_r_star: float,
        jacobian: Sequence[Sequence[float]],
        residual: Sequence[float],
        e_est: float,
        sigma_eff: float,
        target_eccentricity: float = 1.0e-3,
        mode: str = 'analytic-broyden',
        prior_info: Mapping[str, Any] | None = None,
        basis_spec: Mapping[str, Any] | None = None,
        initial_damping: float = 0.85,
        max_step_pt_frac: float = 0.015,
        max_step_pr_frac: float = 0.030,
        max_accepted: int = 4,
        max_trials: int = 7,
        phase_mismatch_deg: float = 35.0,
        min_reduction_frac: float = 0.25,
        guard_angle_deg: float = 45.0,
        guard_step_ratio: float = 3.0,
        jacobian_reference: Sequence[Sequence[float]] | None = None,
        estimator_locks: Mapping[str, Any] | None = None,
    ) -> None:
        if mode not in ('analytic-broyden', 'calibrate-jacobian'):
            raise ValueError("mode must be 'analytic-broyden' or 'calibrate-jacobian'")
        self.P_star = float(P_star)
        self.omega_star = float(omega_star)
        self.omega_r_star = float(omega_r_star)
        self.target_eccentricity = float(target_eccentricity)
        self.mode = mode
        self.prior_info = dict(prior_info) if prior_info is not None else {}
        self.basis_spec = dict(basis_spec) if basis_spec is not None else None
        self.current_damping = float(initial_damping)
        self.initial_damping = float(initial_damping)
        self.max_step_pt_frac = float(max_step_pt_frac)
        self.max_step_pr_frac = float(max_step_pr_frac)
        self.max_accepted = int(max_accepted)
        self.max_trials = int(max_trials)
        self.phase_mismatch_deg = float(phase_mismatch_deg)
        self.min_reduction_frac = float(min_reduction_frac)
        self.guard_angle_deg = float(guard_angle_deg)
        self.guard_step_ratio = float(guard_step_ratio)
        self.guard_trips_consecutive = 0
        # Estimator nuisance parameters frozen for the campaign (e.g. locked_bondi_lag_M).
        self.estimator_locks = dict(estimator_locks) if estimator_locks is not None else {}

        x0 = np.array([float(P_t) / self.P_star, float(P_r) / self.P_star], dtype=np.float64)
        f0 = np.asarray(residual, dtype=np.float64)
        J0 = np.asarray(jacobian, dtype=np.float64)
        J_ref = jacobian_reference if jacobian_reference is not None else self.prior_info.get('J0', J0)
        self._J_ref = np.array(J_ref, dtype=np.float64, copy=True)
        # Generous physical bounds around baseline momentum vector.
        lower = np.array([max(0.5 * x0[0], 0.1), x0[1] - 0.15], dtype=np.float64)
        upper = np.array([1.5 * x0[0], x0[1] + 0.15], dtype=np.float64)
        trust = max(self.max_step_pt_frac, self.max_step_pr_frac)
        self._broyden = SafeguardedBroyden(x0, f0, J0, lower, upper, trust_radius=trust)
        self.e_est = float(e_est)
        self.sigma_eff = float(sigma_eff)
        self.rejected_consecutive = 0
        self.total_trials = 1
        self.history: list[dict[str, Any]] = []
        self.terminal_status = self._evaluate_terminal_status()

    @property
    def P_t(self) -> float:
        return float(self._broyden.x[0] * self.P_star)

    @property
    def P_r(self) -> float:
        return float(self._broyden.x[1] * self.P_star)

    @property
    def x(self) -> np.ndarray:
        return self._broyden.x.copy()

    @property
    def f(self) -> np.ndarray:
        return self._broyden.f.copy()

    @property
    def J(self) -> np.ndarray:
        return self._broyden.J.copy()

    @property
    def accepted_steps(self) -> int:
        return int(self._broyden.accepted_steps)

    def _evaluate_terminal_status(self) -> str:
        if self.e_est + 2.0 * self.sigma_eff < self.target_eccentricity:
            return 'converged'
        if self.e_est <= 2.0 * self.sigma_eff:
            return 'measurement_floor'
        if self.accepted_steps >= self.max_accepted or self.total_trials >= self.max_trials:
            return 'iteration_budget_exhausted'
        return 'active'

    def _directional_guard(self, J: np.ndarray, f: np.ndarray) -> dict[str, Any]:
        """Compare the step ``-J^{-1} f`` with the reference step ``-J_ref^{-1} f``.

        A rank-one secant on a noisy residual change can acquire spurious off-diagonals that
        send ``(P_t, P_r)`` in a direction the orbital response does not support.
        """
        out: dict[str, Any] = {'ok': True, 'angle_deg': None, 'step_ratio': None, 'reason': None}
        try:
            dx_ref = np.linalg.solve(self._J_ref, -f)
        except np.linalg.LinAlgError:
            return out
        n_ref = float(np.linalg.norm(dx_ref))
        if n_ref == 0.0:
            return out
        try:
            dx = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            return {**out, 'ok': False, 'reason': 'singular Broyden Jacobian'}
        ratio = float(np.linalg.norm(dx)) / n_ref
        cos_a = float(np.clip(np.dot(dx, dx_ref) / max(float(np.linalg.norm(dx)) * n_ref, 1.0e-300), -1.0, 1.0))
        out['angle_deg'] = math.degrees(math.acos(cos_a))
        out['step_ratio'] = ratio
        reasons = []
        if float(np.linalg.det(J)) * float(np.linalg.det(self._J_ref)) <= 0.0:
            reasons.append('determinant sign flip')
        if out['angle_deg'] > self.guard_angle_deg:
            reasons.append(f"step rotated {out['angle_deg']:.1f} deg > {self.guard_angle_deg:.1f} deg from reference")
        if ratio > self.guard_step_ratio:
            reasons.append(f'step inflated {ratio:.2f}x > {self.guard_step_ratio:.2f}x reference')
        if reasons:
            out['ok'] = False
            out['reason'] = '; '.join(reasons)
        return out

    def propose(self, *, damping: float | None = None) -> dict[str, Any]:
        """Compute bounded next ``(P_t, P_r)`` proposal without mutating accepted state.

        Falls back to the reference Jacobian when the Broyden step fails the directional guard.
        """
        damp = self.current_damping if damping is None else float(damping)
        guard = self._directional_guard(self._broyden.J, self._broyden.f)
        J_broyden = self._broyden.J
        J_step = J_broyden if guard['ok'] else self._J_ref
        try:
            self._broyden.J = J_step
            prop = self._broyden.propose(damping=damp)
        except ValueError as exc:
            self.terminal_status = 'ill_conditioned_response'
            return {'status': 'ill_conditioned_response', 'reason': str(exc)}
        finally:
            self._broyden.J = J_broyden

        step = np.asarray(prop['step'], dtype=np.float64)
        # Apply anisotropic per-component step bounds (tighter on P_t than P_r).
        frac = 1.0
        if abs(step[0]) > self.max_step_pt_frac:
            frac = min(frac, self.max_step_pt_frac / abs(step[0]))
        if abs(step[1]) > self.max_step_pr_frac:
            frac = min(frac, self.max_step_pr_frac / abs(step[1]))
        bounded_step = frac * step
        x_next = self._broyden.x + bounded_step
        df_pred = J_step @ bounded_step
        return {
            'status': 'ok',
            'P_t': float(x_next[0] * self.P_star),
            'P_r': float(x_next[1] * self.P_star),
            'dP_t': float(bounded_step[0] * self.P_star),
            'dP_r': float(bounded_step[1] * self.P_star),
            'x_next': x_next.tolist(),
            'step_x': bounded_step.tolist(),
            'df_predicted': df_pred.tolist(),
            'damping': damp,
            'anisotropic_scale': frac,
            'condition_number': float(prop['condition_number']),
            'jacobian_source': 'broyden' if guard['ok'] else 'reference_fallback',
            'directional_guard': guard,
            # One trip is a noisy secant; consecutive trips mean the response model is unreliable.
            'probe_recommended': bool(not guard['ok'] and self.guard_trips_consecutive >= 2),
        }

    def propose_calibration_probes(
        self,
        *,
        h_t: float = 0.002,
        h_r: float = 0.004,
    ) -> list[dict[str, float]]:
        """Two orthogonal finite-difference probe proposals for ``--calibrate-jacobian``."""
        x0 = self._broyden.x
        return [
            {
                'column': 0,
                'axis': 'P_t',
                'h': float(h_t),
                'P_t': float((x0[0] + h_t) * self.P_star),
                'P_r': float(x0[1] * self.P_star),
            },
            {
                'column': 1,
                'axis': 'P_r',
                'h': float(h_r),
                'P_t': float(x0[0] * self.P_star),
                'P_r': float((x0[1] + h_r) * self.P_star),
            },
        ]

    def set_calibrated_jacobian(self, jacobian: Sequence[Sequence[float]], *, note: str = '') -> None:
        J = np.asarray(jacobian, dtype=np.float64)
        if J.shape != (2, 2) or not np.all(np.isfinite(J)):
            raise ValueError('calibrated Jacobian must be a finite 2x2 matrix')
        s = np.linalg.svd(J, compute_uv=False)
        if s[0] == 0.0 or s[-1] <= 1.0e-10 * s[0]:
            self.terminal_status = 'ill_conditioned_response'
            raise ValueError('calibrated Jacobian is rank deficient')
        self._broyden.J = J.copy()
        # A measured two-column Jacobian supersedes the analytic prior as the guard reference.
        self._J_ref = J.copy()
        self.guard_trips_consecutive = 0
        self.history.append({'event': 'jacobian_calibrated', 'J': J.tolist(), 'cond': float(s[0] / s[-1]), 'note': note})

    def update_from_trial(
        self,
        *,
        trial_id: str,
        P_t: float,
        P_r: float,
        e_est: float,
        sigma_eff: float,
        f_prev_common: Sequence[float],
        f_curr_common: Sequence[float],
        basis_spec_prev: Mapping[str, Any],
        basis_spec_curr: Mapping[str, Any],
        df_predicted: Sequence[float] | None = None,
        res_over_amp: float = 0.0,
        t_min_used: float = 120.0,
        T_r_used: float = 360.0,
        f_curr_primary: Sequence[float] | None = None,
        basis_spec_primary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Accept or reject a completed trial and update ``J`` on a strictly matched basis.

        ``(f_prev_common, f_curr_common)`` share one (possibly truncated) basis and are used only
        for the secant. ``f_curr_primary`` is the new trial's full-window residual, normalized by
        ``omega_scale * omega_r_scale`` of ``basis_spec_primary``; on acceptance it is rescaled to
        this controller's ``(omega_star, omega_r_star)`` and becomes the residual that drives the
        next proposal. When it is omitted the common-basis residual is kept instead.
        """
        if dict(basis_spec_prev) != dict(basis_spec_curr):
            raise ValueError(
                'fixed-basis secant violation: basis_spec_prev and basis_spec_curr must match identically'
            )
        f_prev = np.asarray(f_prev_common, dtype=np.float64)
        f_curr = np.asarray(f_curr_common, dtype=np.float64)
        x_curr = np.array([float(P_t) / self.P_star, float(P_r) / self.P_star], dtype=np.float64)
        if f_prev.shape != (2,) or f_curr.shape != (2,) or not np.all(np.isfinite(f_prev)) or not np.all(np.isfinite(f_curr)):
            raise ValueError('finite 2-vector common-basis residuals required')
        if f_curr_primary is not None:
            if basis_spec_primary is None:
                raise ValueError('f_curr_primary requires basis_spec_primary to fix its normalization')
            rescale = (
                float(basis_spec_primary['omega_scale']) * float(basis_spec_primary['omega_r_scale'])
                / (self.omega_star * self.omega_r_star)
            )
            f_anchor = np.asarray(f_curr_primary, dtype=np.float64) * rescale
            if f_anchor.shape != (2,) or not np.all(np.isfinite(f_anchor)):
                raise ValueError('finite 2-vector primary residual required')
            anchor_spec = dict(
                basis_spec_primary, omega_scale=self.omega_star, omega_r_scale=self.omega_r_star,
            )
        else:
            f_anchor = f_curr
            anchor_spec = dict(basis_spec_curr)

        self.total_trials += 1
        step_x = x_curr - self._broyden.x
        df_obs = f_curr - f_prev
        df_pred_vec = (
            np.asarray(df_predicted, dtype=np.float64)
            if df_predicted is not None else (self._broyden.J @ step_x)
        )

        # Phase-mismatch angle between predicted and observed residual CHANGES
        # (only evaluated when both changes exceed 3 * sigma_eff).
        phase_angle_deg = None
        probe_recommended = False
        n_obs = float(np.linalg.norm(df_obs))
        n_pred = float(np.linalg.norm(df_pred_vec))
        if n_obs > 3.0 * float(sigma_eff) and n_pred > 3.0 * float(sigma_eff):
            cos_a = float(np.clip(np.dot(df_pred_vec, df_obs) / (n_pred * n_obs), -1.0, 1.0))
            phase_angle_deg = math.degrees(math.acos(cos_a))
            if phase_angle_deg > self.phase_mismatch_deg:
                probe_recommended = True

        reduction_frac = (self.e_est - float(e_est)) / max(self.e_est, 1.0e-30)
        if reduction_frac < self.min_reduction_frac and float(e_est) > 2.0 * float(sigma_eff):
            probe_recommended = True

        # Reject only if eccentricity increased beyond effective uncertainty.
        rejected = float(e_est) > self.e_est + float(sigma_eff)
        event: dict[str, Any] = {
            'trial_id': trial_id,
            'P_t': float(P_t),
            'P_r': float(P_r),
            'e_prev': self.e_est,
            'e_curr': float(e_est),
            'sigma_eff': float(sigma_eff),
            'reduction_frac': reduction_frac,
            'phase_angle_deg': phase_angle_deg,
            'probe_recommended': probe_recommended,
            'f_prev_common': f_prev.tolist(),
            'f_curr_common': f_curr.tolist(),
            'df_predicted': df_pred_vec.tolist(),
            'basis_spec': dict(basis_spec_curr),
            'f_anchor': f_anchor.tolist(),
            'anchor_source': 'full_window_primary' if f_curr_primary is not None else 'common_basis',
        }

        if rejected:
            self.rejected_consecutive += 1
            self.current_damping = max(0.125, 0.5 * self.current_damping)
            event['accepted'] = False
            event['reason'] = f'eccentricity increased ({self.e_est:.4e} -> {e_est:.4e}, sigma_eff={sigma_eff:.2e})'
            if self.rejected_consecutive >= 2:
                event['probe_recommended'] = True
            self.history.append(event)
            if self.total_trials >= self.max_trials:
                self.terminal_status = 'iteration_budget_exhausted'
            return event

        # Check whether change is resolved above measurement floor before updating Broyden J.
        j_updated = False
        denom = float(step_x @ step_x)
        if (denom > 1.0e-18 and res_over_amp <= 0.6
                and (n_obs > 2.0 * float(sigma_eff) or float(e_est) > 2.0 * float(sigma_eff))):
            # Use common-basis residual pair (f_prev, f_curr) for exact secant update, damped
            # until the step it implies at the re-anchored residual passes the directional guard.
            J_old = self._broyden.J
            dJ = np.outer(df_obs - J_old @ step_x, step_x) / denom
            guard_full = None
            for theta in (1.0, 0.5, 0.25):
                J_new = J_old + theta * dJ
                s = np.linalg.svd(J_new, compute_uv=False)
                full_rank = bool(s[0] > 0.0 and s[-1] > 1.0e-10 * s[0])
                guard = self._directional_guard(J_new, f_anchor)
                if guard_full is None:
                    guard_full = dict(guard, full_rank=full_rank)
                if full_rank and guard['ok']:
                    self._broyden.J = J_new
                    j_updated = True
                    event['secant_weight'] = theta
                    break
            event['directional_guard'] = guard_full
            if guard_full['full_rank'] and guard_full['ok']:
                self.guard_trips_consecutive = 0
            else:
                self.guard_trips_consecutive += 1
                if not j_updated:
                    event['jacobian_update_skipped'] = (
                        'directional_guard' if guard_full['full_rank'] else 'rank_loss'
                    )
                if not guard_full['full_rank'] or self.guard_trips_consecutive >= 2:
                    probe_recommended = True
                    event['probe_recommended'] = True
        else:
            event['jacobian_update_skipped'] = 'unresolved_or_floor'

        self._broyden.x = x_curr.copy()
        self._broyden.f = f_anchor.copy()
        self._broyden.accepted_steps += 1
        self.e_est = float(e_est)
        self.sigma_eff = float(sigma_eff)
        self.basis_spec = anchor_spec
        self.rejected_consecutive = 0
        self.current_damping = min(1.0, self.initial_damping)
        event['accepted'] = True
        event['jacobian_updated'] = j_updated
        event['J_after'] = self._broyden.J.tolist()
        event['recommended_t_end'] = recommended_pilot_end_time(self.e_est, t_min_used, T_r_used)
        self.history.append(event)

        if res_over_amp > 0.6:
            self.terminal_status = 'measurement_floor'
        else:
            self.terminal_status = self._evaluate_terminal_status()
        event['terminal_status'] = self.terminal_status
        return event

    def to_dict(self) -> dict[str, Any]:
        return {
            'P_star': self.P_star,
            'omega_star': self.omega_star,
            'omega_r_star': self.omega_r_star,
            'target_eccentricity': self.target_eccentricity,
            'mode': self.mode,
            'prior_info': self.prior_info,
            'basis_spec': self.basis_spec,
            'initial_damping': self.initial_damping,
            'current_damping': self.current_damping,
            'max_step_pt_frac': self.max_step_pt_frac,
            'max_step_pr_frac': self.max_step_pr_frac,
            'max_accepted': self.max_accepted,
            'max_trials': self.max_trials,
            'phase_mismatch_deg': self.phase_mismatch_deg,
            'min_reduction_frac': self.min_reduction_frac,
            'guard_angle_deg': self.guard_angle_deg,
            'guard_step_ratio': self.guard_step_ratio,
            'guard_trips_consecutive': self.guard_trips_consecutive,
            'jacobian_reference': self._J_ref.tolist(),
            'estimator_locks': self.estimator_locks,
            'e_est': self.e_est,
            'sigma_eff': self.sigma_eff,
            'rejected_consecutive': self.rejected_consecutive,
            'total_trials': self.total_trials,
            'terminal_status': self.terminal_status,
            'broyden': self._broyden.record(),
            'history': self.history,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'OrbitEccentricityController':
        br = data['broyden']
        x = np.asarray(br['parameters'], dtype=np.float64)
        P_star = float(data['P_star'])
        obj = cls(
            P_t=float(x[0] * P_star),
            P_r=float(x[1] * P_star),
            P_star=P_star,
            omega_star=float(data['omega_star']),
            omega_r_star=float(data['omega_r_star']),
            jacobian=br['jacobian'],
            residual=br['residual'],
            e_est=float(data['e_est']),
            sigma_eff=float(data['sigma_eff']),
            target_eccentricity=float(data['target_eccentricity']),
            mode=str(data['mode']),
            prior_info=data.get('prior_info'),
            basis_spec=data.get('basis_spec'),
            initial_damping=float(data['initial_damping']),
            max_step_pt_frac=float(data['max_step_pt_frac']),
            max_step_pr_frac=float(data['max_step_pr_frac']),
            max_accepted=int(data['max_accepted']),
            max_trials=int(data['max_trials']),
            phase_mismatch_deg=float(data['phase_mismatch_deg']),
            min_reduction_frac=float(data['min_reduction_frac']),
            guard_angle_deg=float(data.get('guard_angle_deg', 45.0)),
            guard_step_ratio=float(data.get('guard_step_ratio', 3.0)),
            jacobian_reference=data.get('jacobian_reference'),
            estimator_locks=data.get('estimator_locks'),
        )
        obj.guard_trips_consecutive = int(data.get('guard_trips_consecutive', 0))
        obj.current_damping = float(data['current_damping'])
        obj.rejected_consecutive = int(data['rejected_consecutive'])
        obj.total_trials = int(data['total_trials'])
        obj.terminal_status = str(data['terminal_status'])
        obj.history = list(data.get('history', []))
        obj._broyden.accepted_steps = int(br['accepted_steps'])
        obj._broyden.lower = np.asarray(br['lower'], dtype=np.float64)
        obj._broyden.upper = np.asarray(br['upper'], dtype=np.float64)
        obj._broyden.trust_radius = float(br['trust_radius'])
        return obj
