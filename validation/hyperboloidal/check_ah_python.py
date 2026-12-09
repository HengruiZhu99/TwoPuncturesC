"""Pure-Python FastFlow apparent horizon finder for TwoPuncturesC-hyp archives.

Uses only NumPy/SciPy + BinaryCTTSampler.physical() (no AthenaK C++ dependency).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
try:
    from scipy.special import sph_harm
except ImportError:
    from scipy.special import sph_harm_y as _sph_harm_y
    def sph_harm(m, n, phi, theta):
        return _sph_harm_y(n, m, theta, phi)

from hyperboloidal_binary_sampler import BinaryCTTSampler


def _real_ylm_grid(lmax, theta, phi):
    """Evaluate real spherical harmonics Y_{lm}(theta, phi) on 1D flattened (theta, phi) arrays."""
    modes = [(ell, m) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
    Y = np.empty((len(theta), len(modes)), dtype=np.float64)
    for col, (ell, m) in enumerate(modes):
        order = abs(m)
        z = sph_harm(order, ell, phi, theta)
        scale = np.sqrt(2.0) * ((-1.0) ** order) if order else 1.0
        Y[:, col] = scale * (np.imag(z) if m < 0 else np.real(z))
    return Y, modes


def find_horizon(sampler, center, r_init=0.0085, lmax=8, ntheta=18, nphi=36,
                 max_iter=120, tol=1e-7, alpha_ff=0.8, beta_ff=0.5):
    """Find star-shaped apparent horizon around compact center using Gundlach FastFlow."""
    center = np.asarray(center, dtype=np.float64)
    mu, w_mu = leggauss(ntheta)
    theta_1d = np.arccos(mu)
    phi_1d = 2.0 * np.pi * np.arange(nphi) / nphi
    dphi = 2.0 * np.pi / nphi

    TH, PH = np.meshgrid(theta_1d, phi_1d, indexing='ij')
    th = TH.ravel()
    ph = PH.ravel()
    st = np.sin(th)
    ct = np.cos(th)
    sp = np.sin(ph)
    cp = np.cos(ph)
    w_quad = np.repeat(w_mu * dphi, nphi)

    # Unit basis vectors on S^2
    n_hat = np.stack((st * cp, st * sp, ct), axis=-1)
    th_hat = np.stack((ct * cp, ct * sp, -st), axis=-1)
    ph_hat = np.stack((-sp, cp, np.zeros_like(th)), axis=-1)

    # Precompute Y and its exact angular derivatives (FD4 in theta on smooth analytic sph_harm, exact in phi)
    Y, modes = _real_ylm_grid(lmax, th, ph)
    eps = 1e-5
    Yp1, _ = _real_ylm_grid(lmax, th + eps, ph)
    Ym1, _ = _real_ylm_grid(lmax, th - eps, ph)
    Yp2, _ = _real_ylm_grid(lmax, th + 2 * eps, ph)
    Ym2, _ = _real_ylm_grid(lmax, th - 2 * eps, ph)
    Y_t = (Ym2 - 8.0 * Ym1 + 8.0 * Yp1 - Yp2) / (12.0 * eps)
    Y_tt = (-Ym2 + 16.0 * Ym1 - 30.0 * Y + 16.0 * Yp1 - Yp2) / (12.0 * eps * eps)

    # Exact phi derivatives via mode pairing (m <-> -m)
    mode_idx = {lm: i for i, lm in enumerate(modes)}
    Y_p = np.zeros_like(Y)
    Y_pp = np.zeros_like(Y)
    Y_tp = np.zeros_like(Y)
    for col, (ell, m) in enumerate(modes):
        if m != 0:
            partner = mode_idx[(ell, -m)]
            # Real Y_{l,m>0} ~ cos(m phi), Y_{l,-m} ~ sin(m phi)
            # d/dphi cos(m phi) = -m sin(m phi); d/dphi sin(m phi) = +m cos(m phi)
            sgn = -abs(m) if m > 0 else abs(m)
            Y_p[:, col] = sgn * Y[:, partner]
            Y_tp[:, col] = sgn * Y_t[:, partner]
            Y_pp[:, col] = -(m * m) * Y[:, col]

    ell_arr = np.array([ell for ell, _ in modes], dtype=np.float64)
    A_ff = alpha_ff / (1.0 + beta_ff)
    B_ff = 0.5 * beta_ff

    c = np.zeros(len(modes), dtype=np.float64)
    c[0] = r_init * np.sqrt(4.0 * np.pi)

    max_th = np.inf
    area = 0.0
    r_mean = r_init
    r_min = r_init
    r_max = r_init

    for it in range(max_iter):
        h = Y @ c
        if np.any(h <= 1e-5):
            return dict(found=False, reason='collapsed', iteration=it)
        ht = Y_t @ c
        hp = Y_p @ c
        htt = Y_tt @ c
        htp = Y_tp @ c
        hpp = Y_pp @ c

        pts = center[None, :] + h[:, None] * n_hat
        phys = sampler.physical(pts)
        g = phys['gamma']
        dg = phys['dgamma']  # shape (N, 3, 3, 3), derivative index last
        K = phys['K_cov']

        # Tangents e_A^i and second derivatives e_{AB}^i
        e_t = ht[:, None] * n_hat + h[:, None] * th_hat
        e_p = hp[:, None] * n_hat + (h * st)[:, None] * ph_hat
        e_tt = (htt - h)[:, None] * n_hat + (2.0 * ht)[:, None] * th_hat
        e_tp = (htp)[:, None] * n_hat + hp[:, None] * th_hat + (ht * st + h * ct)[:, None] * ph_hat
        e_pp = (hpp - h * st * st)[:, None] * n_hat - (h * st * ct)[:, None] * th_hat + (2.0 * hp * st)[:, None] * ph_hat

        # Induced 2-metric q_{AB}
        q_tt = np.einsum('ni,nij,nj->n', e_t, g, e_t)
        q_tp = np.einsum('ni,nij,nj->n', e_t, g, e_p)
        q_pp = np.einsum('ni,nij,nj->n', e_p, g, e_p)
        det_q = q_tt * q_pp - q_tp * q_tp
        if np.any(det_q <= 0.0):
            return dict(found=False, reason='nonpos_detq', iteration=it)
        inv_det = 1.0 / det_q
        q_inv_tt = q_pp * inv_det
        q_inv_tp = -q_tp * inv_det
        q_inv_pp = q_tt * inv_det

        # Outward unit normal covector s_i (orthogonal to e_t, e_p)
        gi = np.linalg.inv(g)
        s_raw = np.cross(e_t, e_p)
        # Ensure outward orientation s_raw . n_hat > 0
        flip = np.einsum('ni,ni->n', s_raw, n_hat) < 0.0
        s_raw[flip] *= -1.0
        norm_s2 = np.einsum('ni,nij,nj->n', s_raw, gi, s_raw)
        lam_s = 1.0 / np.sqrt(norm_s2)
        s_cov = s_raw * lam_s[:, None]

        # 3D Christoffel symbols Gamma^i_{jk} (derivative index last in dg)
        C_low = 0.5 * (dg.transpose(0, 1, 3, 2) + dg - dg.transpose(0, 3, 1, 2))
        Gam = np.einsum('nia,najk->nijk', gi, C_low)

        # Surface extrinsic curvature k_{AB} = -s_i (e_{AB}^i + Gamma^i_{jk} e_A^j e_B^k)
        k_tt = -np.einsum('ni,ni->n', s_cov, e_tt + np.einsum('nijk,nj,nk->ni', Gam, e_t, e_t))
        k_tp = -np.einsum('ni,ni->n', s_cov, e_tp + np.einsum('nijk,nj,nk->ni', Gam, e_t, e_p))
        k_pp = -np.einsum('ni,ni->n', s_cov, e_pp + np.einsum('nijk,nj,nk->ni', Gam, e_p, e_p))

        div_s = q_inv_tt * k_tt + 2.0 * q_inv_tp * k_tp + q_inv_pp * k_pp
        K_tt = np.einsum('ni,nij,nj->n', e_t, K, e_t)
        K_tp = np.einsum('ni,nij,nj->n', e_t, K, e_p)
        K_pp = np.einsum('ni,nij,nj->n', e_p, K, e_p)
        qK = q_inv_tt * K_tt + 2.0 * q_inv_tp * K_tp + q_inv_pp * K_pp

        Theta = div_s - qK
        max_th = float(np.max(np.abs(Theta)))
        area = float(np.sum(np.sqrt(det_q) / st * w_quad))
        r_mean = float(np.sum(h * w_quad) / (4.0 * np.pi))
        r_min = float(np.min(h))
        r_max = float(np.max(h))

        if max_th < tol:
            break

        # Gundlach FastFlow weight: dTheta/dh ~ 2 / (rho_ff * h^2), so Newton step is -0.5 * h^2 * rho_ff * Theta
        dF = n_hat - (ht / h)[:, None] * th_hat - (hp / (h * st))[:, None] * ph_hat
        rho_ff = 1.0 / np.sqrt(np.einsum('ni,nij,nj->n', dF, gi, dF))
        rhs = 0.5 * (h * h) * rho_ff * Theta
        proj = Y.T @ (rhs * w_quad)
        c -= (A_ff / (1.0 + B_ff * ell_arr * (ell_arr + 1.0))) * proj

    # Native M_0 = 1 units: M_irr = sqrt(A / (16 pi))
    m_irr = float(np.sqrt(area / (16.0 * np.pi)))
    return dict(
        found=bool(max_th < tol),
        iterations=it + 1,
        max_abs_theta=max_th,
        area=area,
        m_irr_M0=m_irr,
        r_mean_compact=r_mean,
        r_min_compact=r_min,
        r_max_compact=r_max,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--lmax', type=int, default=8)
    parser.add_argument('--ntheta', type=int, default=18)
    parser.add_argument('--nphi', type=int, default=36)
    parser.add_argument('--tol', type=float, default=1e-7)
    args = parser.parse_args()

    t0 = time.monotonic()
    sampler = BinaryCTTSampler.from_archive(args.archive)
    results = []
    for idx, p in enumerate(sampler.free_data.punctures):
        res = find_horizon(sampler, p['center'], r_init=0.0085, lmax=args.lmax,
                           ntheta=args.ntheta, nphi=args.nphi, tol=args.tol)
        res['hole_index'] = idx
        results.append(res)
    m_tot = sum(r.get('m_irr_M0', 0.0) for r in results)
    out = dict(archive=str(args.archive.resolve()), horizons=results,
               m_irr_sum_M0=m_tot, elapsed_seconds=time.monotonic() - t0)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
