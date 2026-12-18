"""Curved compact CTT free data from native boosted Liu Kerr seeds.

The native four-metric Lorentz pullback and graph-slice extrinsic curvature
are retained. This module supplies free data and a scalar split, not a solved
binary spacetime. The inner conformal metric is not replaced by flat data.

Coordinates are x=k X, where X are the original seed coordinates. We absorb
the constant coordinate factor into psi: h(x)=h_native(X),
psi(x)=psi_native(X)/sqrt(k), M_cov(x)=M_native(X)/k**3, K(x)=K_native(X).
Cartesian derivative indices are LAST. The physical convention is
gamma=psi**4 h and K_cov=psi**(-2) A_cov+gamma*K/3.

References: Liu, Etienne & Shapiro, https://arxiv.org/abs/1001.4077;
Ramos-Buades, Husa & Pratten, https://arxiv.org/abs/1810.00036, Eq. A2.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import ctypes
import hashlib
import json
import os
import subprocess

import numpy as np
from scipy.special import betainc

from hyperboloidal_reference import SchwarzschildReference


@dataclass(frozen=True)
class KerrHole:
    """Rest seed mass/spin, physical center, and lab velocity (not momentum)."""
    mass: float
    center: tuple
    spin: tuple
    velocity: tuple = (0., 0., 0.)

    def __post_init__(self):
        if self.mass <= 0 or not np.isfinite(self.mass):
            raise ValueError('seed mass must be positive')
        for key in ('center', 'spin', 'velocity'):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f'{key} must be three finite numbers')
        if np.linalg.norm(self.spin) >= self.mass**2:
            raise ValueError('native Liu seed requires |S| < mass**2')
        if np.linalg.norm(self.velocity) >= 1:
            raise ValueError('seed velocity must be subluminal')

    @property
    def boost_matrix(self):
        v = np.asarray(self.velocity)
        v2 = float(v @ v)
        return np.eye(3)+(np.outer(v, v)/(np.sqrt(1-v2)*(1+np.sqrt(1-v2))))

    @property
    def liu_coefficient(self):
        a = np.linalg.norm(self.spin)/self.mass
        return (self.mass+np.sqrt(self.mass**2-a*a))/4


def map_id_to_evolution_holes(holes, momenta=None):
    """Explicitly permute ID holes (+x/-x) to bbhk_perf_opt evolution Hole 0 (-x) / Hole 1 (+x).

    Returns (evo_holes, evo_momenta, permutation) where evo_holes[0].center[0] < evo_holes[1].center[0].
    """
    holes = tuple(holes)
    if len(holes) != 2:
        raise ValueError('map_id_to_evolution_holes requires exactly two holes')
    x0, x1 = float(holes[0].center[0]), float(holes[1].center[0])
    if x0 == x1:
        raise ValueError('cannot distinguish Hole 0 (-x) and Hole 1 (+x) when center[0] values tie')
    perm = (0, 1) if x0 < x1 else (1, 0)
    evo_holes = (holes[perm[0]], holes[perm[1]])
    evo_momenta = None if momenta is None else np.asarray(momenta, dtype=float)[list(perm)].copy()
    return evo_holes, evo_momenta, perm


def _pn_pt_coeffs(q, c1, c2, cubic_spin_fix=False):
    """3.5PN tangential-momentum coefficients a_2..a_7 in q=m2/m1 (arXiv:1810.00036 Eq. A2 + NRPyPN)."""
    c1x, c1y, c1z = c1
    c2x, c2y, c2z = c2
    qp1 = q + 1.0
    a2 = 2.0
    a3 = (-3.0 * (4.0 * q * q + 3.0 * q) * c2z - 3.0 * (3.0 * q + 4.0) * c1z) / (4.0 * qp1**2)
    a4 = (
        -3.0 * q * q * c2x * c2x / (2.0 * qp1**2)
        + 3.0 * q * q * c2y * c2y / (4.0 * qp1**2)
        + 3.0 * q * q * c2z * c2z / (4.0 * qp1**2)
        + (42.0 * q * q + 41.0 * q + 42.0) / (16.0 * qp1**2)
        - 3.0 * c1x * c1x / (2.0 * qp1**2)
        - 3.0 * q * c1x * c2x / qp1**2
        + 3.0 * c1y * c1y / (4.0 * qp1**2)
        + 3.0 * q * c1y * c2y / (2.0 * qp1**2)
        + 3.0 * c1z * c1z / (4.0 * qp1**2)
        + 3.0 * q * c1z * c2z / (2.0 * qp1**2)
    )
    a5 = (
        -(13.0 * q**3 + 60.0 * q**2 + 116.0 * q + 72.0) * c1z
        + (-72.0 * q**4 - 116.0 * q**3 - 60.0 * q**2 - 13.0 * q) * c2z
    ) / (16.0 * qp1**4)
    a6 = (
        (472.0 * q**2 - 640.0) * c1x**2
        + (-512.0 * q**2 - 640.0 * q - 64.0) * c1y**2
        + (-108.0 * q**2 + 224.0 * q + 512.0) * c1z**2
        + (472.0 * q**2 - 640.0 * q**4) * c2x**2
        + (192.0 * q**3 + 560.0 * q**2 + 192.0 * q) * c1x * c2x
        + (-864.0 * q**3 - 1856.0 * q**2 - 864.0 * q) * c1y * c2y
        + (480.0 * q**3 + 1064.0 * q**2 + 480.0 * q) * c1z * c2z
        + (-64.0 * q**4 - 640.0 * q**3 - 512.0 * q**2) * c2y**2
        + (512.0 * q**4 + 224.0 * q**3 - 108.0 * q**2) * c2z**2
        + (
            480.0 * q**4
            + (163.0 * np.pi**2 - 2636.0) * q**3
            + (326.0 * np.pi**2 - 6128.0) * q**2
            + (163.0 * np.pi**2 - 2636.0) * q
            + 480.0
        )
    ) / (128.0 * qp1**4)
    if cubic_spin_fix:
        # Matches nrpy/nrpypn main (-9/4 m1/m2 block in Levi-Steinhoff 2015 Eq. 3.12).
        a7_cubic = (
            5.0 * (4.0 * q + 1.0) * q**3 * c2x**2 * c2z / (2.0 * qp1**4)
            - 5.0 * (4.0 * q + 1.0) * q**3 * c2y**2 * c2z / (8.0 * qp1**4)
            - 5.0 * (4.0 * q + 1.0) * q**3 * c2z**3 / (8.0 * qp1**4)
            + c1x * (15.0 * (3.0 * q + 1.0) * q**2 * c2x * c2z + 15.0 * (q + 3.0) * q * c2x * c1z) / (4.0 * qp1**4)
            + c1y * (15.0 * q**2 * c2y * c1z + 15.0 * q**2 * c2y * c2z) / (4.0 * qp1**4)
            + c1z * (
                45.0 * q**2 * c2x**2 / (4.0 * qp1**3)
                - 15.0 * q**2 * (3.0 * q + 4.0) * c2y**2 / (8.0 * qp1**4)
                - 15.0 * q**2 * (3.0 * q + 2.0) * c2z**2 / (8.0 * qp1**4)
            )
            + c1x**2 * (5.0 * (q + 4.0) * c1z / (2.0 * qp1**4) + 45.0 * q * c2z / (4.0 * qp1**3))
            + c1y**2 * (-5.0 * (q + 4.0) * c1z / (8.0 * qp1**4) - 15.0 * q * (4.0 * q + 3.0) * c2z / (8.0 * qp1**4))
            - 15.0 * q * (2.0 * q + 3.0) * c1z**2 * c2z / (8.0 * qp1**4)
            - 5.0 * (q + 4.0) * c1z**3 / (8.0 * qp1**4)
        )
    else:
        # Verbatim arXiv:1810.00036 Eq. A2 / nrpytutorial (reproduces equal_aligned_quasicircular).
        a7_cubic = (
            5.0 * (4.0 * q + 1.0) * q**3 * c2x**2 * c2z / (2.0 * qp1**4)
            - 5.0 * (4.0 * q + 1.0) * q**3 * c2y**2 * c2z / (8.0 * qp1**4)
            - 5.0 * (4.0 * q + 1.0) * q**3 * c2z**3 / (8.0 * qp1**4)
            + c1x * (15.0 * (2.0 * q + 1.0) * q**2 * c2x * c2z + 15.0 * (q + 2.0) * q * c2x * c1z) / (4.0 * qp1**4)
            + c1y * (15.0 * q**2 * c2y * c1z + 15.0 * q**2 * c2y * c2z) / (4.0 * qp1**4)
            + c1z * (
                15.0 * q**2 * (2.0 * q + 3.0) * c2x**2 / (4.0 * qp1**4)
                - 15.0 * q**2 * (q + 2.0) * c2y**2 / (4.0 * qp1**4)
                - 15.0 * q**2 * c2z**2 / (4.0 * qp1**3)
            )
            + c1x**2 * (5.0 * (q + 4.0) * c1z / (2.0 * qp1**4) + 15.0 * q * (3.0 * q + 2.0) * c2z / (4.0 * qp1**4))
            + c1y**2 * (-5.0 * (q + 4.0) * c1z / (8.0 * qp1**4) - 15.0 * q * (2.0 * q + 1.0) * c2z / (4.0 * qp1**4))
            - 15.0 * q * c1z**2 * c2z / (4.0 * qp1**3)
            - 5.0 * (q + 4.0) * c1z**3 / (8.0 * qp1**4)
        )
    a7 = (
        a7_cubic
        - (103.0 * q**5 + 145.0 * q**4 - 27.0 * q**3 + 252.0 * q**2 + 670.0 * q + 348.0) * c1z / (32.0 * qp1**6)
        - (348.0 * q**5 + 670.0 * q**4 + 252.0 * q**3 - 27.0 * q**2 + 145.0 * q + 103.0) * q * c2z / (32.0 * qp1**6)
    )
    return {2: a2, 3: a3, 4: a4, 5: a5, 6: a6, 7: a7}


def _pn_momega(m1, m2, c1, c2, d, cubic_spin_fix=True):
    """3.5PN orbital frequency M*Omega from arXiv:1810.00036 Eq. A1 / NRPyPN."""
    q = m2 / m1
    qp1 = q + 1.0
    c1x, c1y, c1z = c1
    c2x, c2y, c2z = c2
    a2 = -(3.0 * q**2 + 5.0 * q + 3.0) / (2.0 * qp1**2)
    a3 = (-(3.0 * q + 4.0) * c1z - q * (4.0 * q + 3.0) * c2z) / (4.0 * qp1**2)
    a4 = (
        -3.0 * q**2 * c2x**2 / (2.0 * qp1**2)
        + 3.0 * q**2 * c2y**2 / (4.0 * qp1**2)
        + 3.0 * q**2 * c2z**2 / (4.0 * qp1**2)
        + (24.0 * q**4 + 103.0 * q**3 + 164.0 * q**2 + 103.0 * q + 24.0) / (16.0 * qp1**4)
        - 3.0 * c1x**2 / (2.0 * qp1**2)
        - 3.0 * q * c1x * c2x / qp1**2
        + 3.0 * c1y**2 / (4.0 * qp1**2)
        + 3.0 * q * c1y * c2y / (2.0 * qp1**2)
        + 3.0 * c1z**2 / (4.0 * qp1**2)
        + 3.0 * q * c1z * c2z / (2.0 * qp1**2)
    )
    a5 = (
        3.0 * (13.0 * q**3 + 34.0 * q**2 + 30.0 * q + 16.0) * c1z
        + 3.0 * q * (16.0 * q**3 + 30.0 * q**2 + 34.0 * q + 13.0) * c2z
    ) / (16.0 * qp1**4)
    a6 = (
        (155.0 * q**2 + 180.0 * q + 76.0) * c1x**2 / (16.0 * qp1**4)
        + q * (120.0 * q**2 + 187.0 * q + 120.0) * c1x * c2x / (8.0 * qp1**4)
        - (55.0 * q**2 + 85.0 * q + 43.0) * c1y**2 / (8.0 * qp1**4)
        - q * (54.0 * q**2 + 95.0 * q + 54.0) * c1y * c2y / (4.0 * qp1**4)
        - q * (96.0 * q**2 + 127.0 * q + 96.0) * c1z * c2z / (16.0 * qp1**4)
        + q**2 * (76.0 * q**2 + 180.0 * q + 155.0) * c2x**2 / (16.0 * qp1**4)
        - q**2 * (43.0 * q**2 + 85.0 * q + 55.0) * c2y**2 / (8.0 * qp1**4)
        - q**2 * (2.0 * q + 5.0) * (14.0 * q + 27.0) * c2z**2 / (32.0 * qp1**4)
        - (5.0 * q + 2.0) * (27.0 * q + 14.0) * c1z**2 / (32.0 * qp1**4)
        + (501.0 * np.pi**2 * q * qp1**4 - 4.0 * (
            120.0 * q**6 + 2744.0 * q**5 + 10049.0 * q**4 + 14820.0 * q**3
            + 10049.0 * q**2 + 2744.0 * q + 120.0
        )) / (384.0 * qp1**6)
    )
    if cubic_spin_fix:
        a7_cubic = (
            3.0 * (4.0 * q + 1.0) * q**3 * c2x**2 * c2z / (2.0 * qp1**4)
            - 3.0 * (4.0 * q + 1.0) * q**3 * c2y**2 * c2z / (8.0 * qp1**4)
            - 3.0 * (4.0 * q + 1.0) * q**3 * c2z**3 / (8.0 * qp1**4)
            + c1x * (9.0 * (3.0 * q + 1.0) * q**2 * c2x * c2z + 9.0 * (q + 3.0) * q * c2x * c1z) / (4.0 * qp1**4)
            + c1y * (9.0 * q**2 * c2y * c1z + 9.0 * q**2 * c2y * c2z) / (4.0 * qp1**4)
            + c1z * (
                27.0 * q**2 * c2x**2 / (4.0 * qp1**3)
                - 9.0 * q**2 * (3.0 * q + 4.0) * c2y**2 / (8.0 * qp1**4)
                - 9.0 * q**2 * (3.0 * q + 2.0) * c2z**2 / (8.0 * qp1**4)
            )
            + c1x**2 * (3.0 * (q + 4.0) * c1z / (2.0 * qp1**4) + 27.0 * q * c2z / (4.0 * qp1**3))
            + c1y**2 * (-3.0 * (q + 4.0) * c1z / (8.0 * qp1**4) - 9.0 * q * (4.0 * q + 3.0) * c2z / (8.0 * qp1**4))
            - 9.0 * q * (2.0 * q + 3.0) * c1z**2 * c2z / (8.0 * qp1**4)
            - 3.0 * (q + 4.0) * c1z**3 / (8.0 * qp1**4)
        )
    else:
        a7_cubic = (
            3.0 * (4.0 * q + 1.0) * q**3 * c2x**2 * c2z / (2.0 * qp1**4)
            - 3.0 * (4.0 * q + 1.0) * q**3 * c2y**2 * c2z / (8.0 * qp1**4)
            - 3.0 * (4.0 * q + 1.0) * q**3 * c2z**3 / (8.0 * qp1**4)
            + c1x * (9.0 * (2.0 * q + 1.0) * q**2 * c2x * c2z + 9.0 * (q + 2.0) * q * c2x * c1z) / (4.0 * qp1**4)
            + c1y * (9.0 * q**2 * c2y * c1z + 9.0 * q**2 * c2y * c2z) / (4.0 * qp1**4)
            + c1z * (
                9.0 * q**2 * (2.0 * q + 3.0) * c2x**2 / (4.0 * qp1**4)
                - 9.0 * q**2 * (q + 2.0) * c2y**2 / (4.0 * qp1**4)
                - 9.0 * q**2 * c2z**2 / (4.0 * qp1**3)
            )
            + c1x**2 * (3.0 * (q + 4.0) * c1z / (2.0 * qp1**4) + 9.0 * q * (3.0 * q + 2.0) * c2z / (4.0 * qp1**4))
            + c1y**2 * (-3.0 * (q + 4.0) * c1z / (8.0 * qp1**4) - 9.0 * q * (2.0 * q + 1.0) * c2z / (4.0 * qp1**4))
            - 9.0 * q * c1z**2 * c2z / (4.0 * qp1**3)
            - 3.0 * (q + 4.0) * c1z**3 / (8.0 * qp1**4)
        )
    a7 = (
        a7_cubic
        - (135.0 * q**5 + 385.0 * q**4 + 363.0 * q**3 + 377.0 * q**2 + 387.0 * q + 168.0) * c1z / (32.0 * qp1**6)
        - (168.0 * q**5 + 387.0 * q**4 + 377.0 * q**3 + 363.0 * q**2 + 385.0 * q + 135.0) * q * c2z / (32.0 * qp1**6)
    )
    return (1.0 + sum(ak / d**(k / 2.0) for k, ak in ((2, a2), (3, a3), (4, a4), (5, a5), (6, a6), (7, a7)))) / d**1.5


def _pn_hamiltonian_total(m1, m2, c1, c2, pt, pr_inward, r, cubic_spin_fix=True):
    """Total 3.5PN ADM Hamiltonian (NS + SO + SS + SSS) in orbital triad (NRPyPN conventions).

    p1 = (-pr_inward, +pt, 0), p2 = -p1, n12 = (+1, 0, 0), n21 = -n12.
    Includes the particle-exchange fix in H_SS_S1S2_3PN (dot(S1, p2) in the m2^-2 block).
    """
    M = m1 + m2
    mu = m1 * m2 / M
    eta = mu / M
    dt_p = np.result_type(r, pt, pr_inward, float)
    p1 = np.array([-pr_inward, pt, 0.0], dtype=dt_p)
    p2 = -p1
    n12 = np.array([1.0, 0.0, 0.0], dtype=float)
    n21 = -n12
    S1 = m1 * m1 * np.asarray(c1, dtype=float)
    S2 = m2 * m2 * np.asarray(c2, dtype=float)
    p = p1 / mu
    p2v = p @ p
    npv = n12 @ p

    # Nonspinning through 3PN
    H_ns = mu * (0.5 * p2v - 1.0 / r)
    H_ns += mu * (
        (3.0 * eta - 1.0) / 8.0 * p2v**2
        - 0.5 * ((3.0 + eta) * p2v + eta * npv**2) / r
        + 0.5 / r**2
    )
    H_ns += mu * (
        (1.0 - 5.0 * eta + 5.0 * eta**2) / 16.0 * p2v**3
        + ((5.0 - 20.0 * eta - 3.0 * eta**2) * p2v**2 - 2.0 * eta**2 * npv**2 * p2v - 3.0 * eta**2 * npv**4) / (8.0 * r)
        + 0.5 * ((5.0 + 8.0 * eta) * p2v + 3.0 * eta * npv**2) / r**2
        - 0.25 * (1.0 + 3.0 * eta) / r**3
    )
    H_ns += mu * (
        (-5.0 + 35.0 * eta - 70.0 * eta**2 + 35.0 * eta**3) / 128.0 * p2v**4
        + (
            (-7.0 + 42.0 * eta - 53.0 * eta**2 - 5.0 * eta**3) * p2v**3
            + (2.0 - 3.0 * eta) * eta**2 * npv**2 * p2v**2
            + 3.0 * (1.0 - eta) * eta**2 * npv**4 * p2v
            - 5.0 * eta**3 * npv**6
        ) / (16.0 * r)
        + (
            (-27.0 + 136.0 * eta + 109.0 * eta**2) / 16.0 * p2v**2
            + (17.0 + 30.0 * eta) * eta / 16.0 * npv**2 * p2v
            + (5.0 + 43.0 * eta) * eta / 12.0 * npv**4
        ) / r**2
        + (
            (-25.0 / 8.0 + (np.pi**2 / 64.0 - 335.0 / 48.0) * eta - 23.0 / 8.0 * eta**2) * p2v
            + (-85.0 / 16.0 - 3.0 * np.pi**2 / 64.0 - 7.0 / 4.0 * eta) * eta * npv**2
        ) / r**3
        + (1.0 / 8.0 + (109.0 / 12.0 - 21.0 * np.pi**2 / 32.0) * eta) / r**4
    )

    def omega_so(ma, mb, nU, pa, pb):
        np_a = nU @ pa
        np_b = nU @ pb
        pa2 = pa @ pa
        pb2 = pb @ pb
        pab = pa @ pb
        cnpa = np.cross(nU, pa)
        cnpb = np.cross(nU, pb)
        cpab = np.cross(pa, pb)
        om = (1.5 * mb / ma * cnpa - 2.0 * cnpb) / r**2
        om += (
            ((-5.5 * mb - 5.0 * mb**2 / ma) * cnpa + (6.0 * ma + 7.5 * mb) * cnpb) / r**3
            + (
                (-5.0 * mb * pa2 / (8.0 * ma**3) - 0.75 * pab / ma**2 + 0.75 * pb2 / (ma * mb)
                 - 0.75 * np_a * np_b / ma**2 - 1.5 * np_b**2 / (ma * mb)) * cnpa
                + (pab / (ma * mb) + 3.0 * np_a * np_b / (ma * mb)) * cnpb
                + (0.75 * np_a / ma**2 - 2.0 * np_b / (ma * mb)) * cpab
            ) / r**2
        )
        # 3.5PN Hartung-Steinhoff (2011) Eq. 5
        om += (
            (7.0 * mb * pa2**2 / (16.0 * ma**5)
             + 9.0 * np_a * np_b * pa2 / (16.0 * ma**4)
             + 3.0 * pa2 * np_b**2 / (4.0 * ma**3 * mb)
             + 45.0 * np_a * np_b**3 / (16.0 * ma**2 * mb**2)
             + 9.0 * pa2 * pab / (16.0 * ma**4)
             - 3.0 * np_b**2 * pab / (16.0 * ma**2 * mb**2)
             - 3.0 * pa2 * pb2 / (16.0 * ma**3 * mb)
             - 15.0 * np_a * np_b * pb2 / (16.0 * ma**2 * mb**2)
             + 3.0 * np_b**2 * pb2 / (4.0 * ma * mb**3)
             - 3.0 * pab * pb2 / (16.0 * ma**2 * mb**2)
             - 3.0 * pb2**2 / (16.0 * ma * mb**3)) * cnpa
            + (-1.5 * np_a * np_b * pa2 / (ma**3 * mb)
               - 3.75 * np_a**2 * np_b**2 / (ma**2 * mb**2)
               + 0.75 * pa2 * np_b**2 / (ma**2 * mb**2)
               - 0.5 * pa2 * pab / (ma**3 * mb)
               + 0.5 * pab**2 / (ma**2 * mb**2)
               + 0.75 * np_a**2 * pb2 / (ma**2 * mb**2)
               - 0.25 * pa2 * pb2 / (ma**2 * mb**2)
               - 1.5 * np_a * np_b * pb2 / (ma * mb**3)
               - 0.5 * pab * pb2 / (ma * mb**3)) * cnpb
            + (-9.0 * np_a * pa2 / (16.0 * ma**4)
               + pa2 * np_b / (ma**3 * mb)
               + 27.0 * np_a * np_b**2 / (16.0 * ma**2 * mb**2)
               - np_b * pab / (8.0 * ma**2 * mb**2)
               - 5.0 * np_a * pb2 / (16.0 * ma**2 * mb**2)) * cpab
        ) / r**2
        om += (
            (-1.5 * mb * np_a**2 / ma**2
             + (-1.5 * mb / ma**2 + 27.0 * mb**2 / (8.0 * ma**3)) * pa2
             + (177.0 / (16.0 * ma) + 11.0 / mb) * np_b**2
             + (5.5 / ma + 4.5 * mb / ma**2) * np_a * np_b
             + (5.75 / ma + 4.5 * mb / ma**2) * pab
             - (159.0 / (16.0 * ma) + 37.0 / (8.0 * mb)) * pb2) * cnpa
            + (4.0 * np_a**2 / ma + 6.5 * pa2 / ma + 5.0 * np_b**2 / mb + 53.0 * pb2 / (8.0 * mb)
               - (211.0 / (8.0 * ma) + 22.0 / mb) * np_a * np_b
               - (47.0 / (8.0 * ma) + 5.0 / mb) * pab) * cnpb
            + (-(8.0 / ma + 4.5 * mb / ma**2) * np_a + (14.75 / ma + 13.5 / mb) * np_b) * cpab
        ) / r**3
        om += (
            (181.0 * ma * mb / 16.0 + 23.75 * mb**2 + 75.0 * mb**3 / (8.0 * ma)) * cnpa
            - (10.5 * ma**2 + 473.0 * ma * mb / 16.0 + 15.75 * mb**2) * cnpb
        ) / r**4
        return om

    H_so = omega_so(m1, m2, n12, p1, p2) @ S1 + omega_so(m2, m1, n21, p2, p1) @ S2

    S0 = (1.0 + m2 / m1) * S1 + (1.0 + m1 / m2) * S2
    H_ss = (mu / M) * (3.0 * (S0 @ n12)**2 - (S0 @ S0)) / (2.0 * r**3)
    s1n = S1 @ n12
    s2n = S2 @ n12
    p1n = p1 @ n12
    p2n = p2 @ n12
    p1p2 = p1 @ p2
    s1s2 = S1 @ S2
    H_ss += (
        1.5 * (np.cross(p1, S1) @ n12) * (np.cross(p2, S2) @ n12)
        + 6.0 * (np.cross(p2, S1) @ n12) * (np.cross(p1, S2) @ n12)
        - 15.0 * s1n * s2n * p1n * p2n
        - 3.0 * s1n * s2n * p1p2
        + 3.0 * (S1 @ p2) * s2n * p1n
        + 3.0 * (S2 @ p1) * s1n * p2n
        + 3.0 * (S1 @ p1) * s2n * p2n
        + 3.0 * (S2 @ p2) * s1n * p1n
        - 0.5 * (S1 @ p2) * (S2 @ p1)
        + (S1 @ p1) * (S2 @ p2)
        - 3.0 * s1s2 * p1n * p2n
        + 0.5 * s1s2 * p1p2
    ) / (2.0 * m1 * m2 * r**3)
    H_ss += (
        -(np.cross(p1, S1) @ n12) * (np.cross(p1, S2) @ n12)
        + s1s2 * p1n**2 - s1n * (S2 @ p1) * p1n
    ) * 3.0 / (2.0 * m1**2 * r**3)
    H_ss += (
        -(np.cross(p2, S2) @ n12) * (np.cross(p2, S1) @ n12)
        + s1s2 * p2n**2 - s2n * (S1 @ p2) * p2n
    ) * 3.0 / (2.0 * m2**2 * r**3)
    H_ss += (s1s2 - 2.0 * s1n * s2n) * 6.0 * M / r**4

    def h_ss_self(ma, mb, nU, Sa, pa, pb):
        san = Sa @ nU
        pan = pa @ nU
        pbn = pb @ nU
        sa2 = Sa @ Sa
        pa_sa = pa @ Sa
        pb_sa = pb @ Sa
        val = (
            mb / (4.0 * ma**3) * pa_sa**2
            + 3.0 * mb / (8.0 * ma**3) * pan**2 * sa2
            - 3.0 * mb / (8.0 * ma**3) * (pa @ pa) * san**2
            - 3.0 * mb / (4.0 * ma**3) * pan * san * pa_sa
            - 0.75 / (ma * mb) * (pb @ pb) * sa2
            + 2.25 / (ma * mb) * (pb @ pb) * san**2
            + 0.75 / ma**2 * (pa @ pb) * sa2
            - 2.25 / ma**2 * (pa @ pb) * san**2
            - 1.5 / ma**2 * pan * pb_sa * san
            + 3.0 / ma**2 * pbn * pa_sa * san
            + 0.75 / ma**2 * pan * pbn * sa2
            - 3.75 / ma**2 * pan * pbn * san**2
        ) / r**3
        val += -(4.5 * san**2 - 2.5 * sa2 + 7.0 * mb / ma * san**2 - 3.0 * mb / ma * sa2) * mb / r**4
        return val

    H_ss += h_ss_self(m1, m2, n12, S1, p1, p2) + h_ss_self(m2, m1, n21, S2, p2, p1)

    c_sss = -9.0 / 4.0 if cubic_spin_fix else -1.5

    def h_sss_pt(ma, mb, nU, Sa, Sb, pa, pb):
        pmix = pb - (mb / (4.0 * ma)) * pa
        san = Sa @ nU
        sa2 = Sa @ Sa
        return (
            1.5 * (
                sa2 * (Sb @ np.cross(nU, pa))
                + san * (Sb @ np.cross(Sa, pa))
                - 5.0 * san**2 * (Sb @ np.cross(nU, pa))
                + (nU @ np.cross(Sa, Sb)) * ((Sa @ pa) - 5.0 * san * (pa @ nU))
            )
            + c_sss * (ma / mb) * (
                sa2 * (Sb @ np.cross(nU, pb))
                + 2.0 * san * (Sb @ np.cross(Sa, pb))
                - 5.0 * san**2 * (Sb @ np.cross(nU, pb))
            )
            - (np.cross(Sa, nU) @ pmix) * (sa2 - 5.0 * san**2)
        ) / (ma**2 * r**4)

    H_sss = h_sss_pt(m1, m2, n12, S1, S2, p1, p2) + h_sss_pt(m2, m1, n21, S2, S1, p2, p1)
    return H_ns + H_so + H_ss + H_sss


def _pn_dE_plus_dM_dt(momega, m1, m2, c1, c2):
    """3.5PN/4PN-SO GW energy flux + horizon absorption flux (NRPyPN / arXiv:1502.01747)."""
    M = m1 + m2
    nu = m1 * m2 / M**2
    delta = (m1 - m2) / M
    c1v = np.asarray(c1, dtype=float)
    c2v = np.asarray(c2, dtype=float)
    S1 = m1 * m1 * c1v
    S2 = m2 * m2 * c2v
    chi_s = 0.5 * (c1v + c2v)
    chi_a = 0.5 * (c1v - c2v)
    s_l = (S1[2] + S2[2]) / M**2
    sigma_l = ((M / m2) * S2[2] - (M / m1) * S1[2]) / M**2
    x = momega**(2.0 / 3.0)
    b2 = -1247.0 / 336.0 - 35.0 * nu / 12.0
    b3 = 4.0 * np.pi - 4.0 * s_l - 1.25 * delta * sigma_l
    b4 = (
        -44711.0 / 9072.0 + 9271.0 * nu / 504.0 + 65.0 * nu**2 / 18.0
        + (287.0 / 96.0 + nu / 24.0) * chi_s[2]**2
        - (89.0 / 96.0 + 7.0 * nu / 24.0) * float(chi_s @ chi_s)
        + (287.0 / 96.0 - 12.0 * nu) * chi_a[2]**2
        + (-89.0 / 96.0 + 4.0 * nu) * float(chi_a @ chi_a)
        + (287.0 / 48.0) * delta * chi_s[2] * chi_a[2]
        - (89.0 / 48.0) * delta * float(chi_s @ chi_a)
    )
    b5_mdot = -0.25 * (
        (1.0 - 3.0 * nu) * chi_s[2] * (1.0 + 3.0 * chi_s[2]**2 + 9.0 * chi_a[2]**2)
        + (1.0 - nu) * delta * chi_a[2] * (1.0 + 3.0 * chi_a[2]**2 + 9.0 * chi_s[2]**2)
    )
    b5 = (
        -8191.0 * np.pi / 672.0 - 4.5 * s_l - 13.0 * delta * sigma_l / 16.0
        + nu * (-583.0 * np.pi / 24.0 + 272.0 * s_l / 9.0 + 43.0 * delta * sigma_l / 4.0)
        + b5_mdot
    )
    b6 = (
        6643739519.0 / 69854400.0 + 16.0 * np.pi**2 / 3.0
        - 1712.0 * np.euler_gamma / 105.0 - 856.0 * np.log(16.0 * x) / 105.0
        + (-134543.0 / 7776.0 + 41.0 * np.pi**2 / 48.0) * nu
        - 94403.0 * nu**2 / 3024.0 - 775.0 * nu**3 / 324.0
        - 16.0 * np.pi * s_l - 31.0 * np.pi * delta * sigma_l / 6.0
    )
    b7 = (
        (476645.0 / 6804.0 + 6172.0 * nu / 189.0 - 2810.0 * nu**2 / 27.0) * s_l
        + (9535.0 / 336.0 + 1849.0 * nu / 126.0 - 1501.0 * nu**2 / 36.0) * delta * sigma_l
        + (-16285.0 / 504.0 + 214745.0 * nu / 1728.0 + 193385.0 * nu**2 / 3024.0) * np.pi
    )
    b8 = (
        (-3485.0 * np.pi / 96.0 + 13879.0 * np.pi * nu / 72.0) * s_l
        + (-7163.0 * np.pi / 672.0 + 130583.0 * np.pi * nu / 2016.0) * delta * sigma_l
    )
    bsum = 1.0 + sum(bk * x**(k / 2.0) for k, bk in ((2, b2), (3, b3), (4, b4), (5, b5), (6, b6), (7, b7), (8, b8)))
    return (32.0 / 5.0) * nu**2 * x**5 * bsum


def _pn_pr_3p5pn(m1, m2, c1, c2, d, cubic_spin_fix=True):
    """3.5PN outward radial momentum P_r/M (corrected in-plane spin signs from nrpy/nrpypn).

    NRPyPN uses p1 = (-Pr_nrpy, +Pt, 0) and dr_dt = (dE_GW/dt + dM/dt) / (dH_circ/dr) > 0,
    so the outward radial momentum along +e_r is P_r/M = -p_r_nrpy.
    """
    M = m1 + m2
    mu1, mu2 = m1 / M, m2 / M
    q = mu2 / mu1
    qp1 = q + 1.0
    c1x, c1y, c1z = c1
    c2x, c2y, c2z = c2

    def pt_of_r(r):
        ak = _pn_pt_coeffs(q, c1, c2, cubic_spin_fix=cubic_spin_fix)
        return (q / qp1**2) * (1.0 + sum(v / r**(k / 2.0) for k, v in ak.items())) / np.sqrt(r)

    def h_circ(r):
        return _pn_hamiltonian_total(mu1, mu2, c1, c2, pt_of_r(r), 0.0, r, cubic_spin_fix=cubic_spin_fix)

    # Complex-step derivative eliminates FD cancellation/roundoff in dH_circ/dr.
    eps = 1.0e-20 * d
    dHcirc_dr = float(np.imag(h_circ(complex(d, eps))) / eps)
    momega = _pn_momega(mu1, mu2, c1, c2, d, cubic_spin_fix=cubic_spin_fix)
    dEdt = _pn_dE_plus_dM_dt(momega, mu1, mu2, c1, c2)
    dr_dt = dEdt / dHcirc_dr
    c_a, c_b = (5.0 * q + 3.0, 3.0 * q + 5.0) if cubic_spin_fix else (5.0 * q + 2.0, 2.0 * q + 5.0)
    p_r_num = (
        -dr_dt
        + (
            (6.0 * q + 13.0) * q**2 * c1x * c2y
            + (6.0 * q + 1.0) * q**2 * c2x * c2y
            + c1y * (q * (q + 6.0) * c1x + q * (13.0 * q + 6.0) * c2x)
        ) / (4.0 * qp1**4 * d**3.5)
        + (
            c1z * (-3.0 * q * c_a * c1x * c2y + 3.0 * q**2 * c_b * c2x * c2y)
            + c1y * c2z * (-3.0 * q**2 * c_b * c2x + 3.0 * q * c_a * c1x)
        ) / (2.0 * qp1**4 * d**4)
    )
    p_r_den = (
        -qp1**2 / q
        - (-7.0 * q**2 - 15.0 * q - 7.0) / (2.0 * q * d)
        - (47.0 * q**4 + 229.0 * q**3 + 363.0 * q**2 + 229.0 * q + 47.0) / (8.0 * q * qp1**2 * d**2)
        - ((4.0 * q**2 + 11.0 * q + 12.0) * c1z / (4.0 * q * qp1)
           + (12.0 * q**2 + 11.0 * q + 4.0) * c2z / (4.0 * qp1)) / d**2.5
        - ((-53.0 * q**5 - 357.0 * q**4 - 1097.0 * q**3 - 1486.0 * q**2 - 842.0 * q - 144.0) * c1z / (16.0 * q * qp1**4)
           + (-144.0 * q**5 - 842.0 * q**4 - 1486.0 * q**3 - 1097.0 * q**2 - 357.0 * q - 53.0) * c2z / (16.0 * qp1**4)) / d**3.5
        - ((q**2 + 9.0 * q + 9.0) * c1x**2 / (2.0 * q * qp1**2)
           + (3.0 * q**2 + 5.0 * q + 3.0) * c2x * c1x / qp1**2
           + (3.0 * q**2 + 8.0 * q + 3.0) * c1y * c2y / (2.0 * qp1**2)
           - 9.0 * q**2 * c2y**2 / (4.0 * qp1)
           + (3.0 * q**2 + 8.0 * q + 3.0) * c1z * c2z / (2.0 * qp1**2)
           - 9.0 * q**2 * c2z**2 / (4.0 * qp1)
           + (9.0 * q**3 + 9.0 * q**2 + q) * c2x**2 / (2.0 * qp1**2)
           + (-363.0 * q**6 - 2608.0 * q**5 - 7324.0 * q**4 - 10161.0 * q**3 - 7324.0 * q**2 - 2608.0 * q - 363.0) / (48.0 * q * qp1**4)
           - 9.0 * c1y**2 / (4.0 * q * qp1)
           - 9.0 * c1z**2 / (4.0 * q * qp1)
           - np.pi**2 / 16.0) / d**3
    )
    return -(p_r_num / p_r_den)


def general_quasicircular(
    m1=0.5,
    m2=0.5,
    separation_over_mass=12.0,
    dimensionless_spins=None,
    spins=None,
    orbital_axis=(0.0, 0.0, 1.0),
    radial_direction=(1.0, 0.0, 0.0),
    radial_order='quadrupole',
    centers=None,
    cubic_spin_fix=False,
):
    """General unequal-mass, precessing 3.5PN quasicircular seed generator.

    Builds a right-handed orthonormal triad (e_r, e_phi, e_L) with
    e_r = (x_+ - x_-) / D and e_phi = e_L x e_r, projects Cartesian
    dimensionless spins onto that triad before evaluating arXiv:1810.00036
    Eq. A2 / NRPyPN expressions, and reconstructs P_+ = P_r e_r + P_t e_phi,
    P_- = -P_+.

    By default ``cubic_spin_fix=False`` preserves verbatim Eq. A2 /
    nrpytutorial ``a_7`` (reproducing ``equal_aligned_quasicircular`` to
    machine precision); setting ``cubic_spin_fix=True`` selects the
    ``nrpy/nrpypn`` ``-9/4`` cubic-in-spin coefficient.
    """
    m1, m2 = float(m1), float(m2)
    if not (np.isfinite(m1) and np.isfinite(m2) and m1 > 0.0 and m2 > 0.0):
        raise ValueError('require positive finite component masses m1, m2')
    if dimensionless_spins is not None and spins is not None:
        raise ValueError('specify at most one of dimensionless_spins or spins')
    if radial_order not in ('quadrupole', '3.5pn', 'zero'):
        raise ValueError("radial_order must be 'quadrupole', '3.5pn', or 'zero'")

    M = m1 + m2
    masses = np.array([m1, m2], dtype=float)
    if spins is not None:
        phys_spins = np.asarray(spins, dtype=float)
        if phys_spins.shape != (2, 3) or not np.all(np.isfinite(phys_spins)):
            raise ValueError('require finite spins with shape (2, 3)')
        chi = phys_spins / (masses[:, None] ** 2)
    elif dimensionless_spins is not None:
        chi = np.asarray(dimensionless_spins, dtype=float)
        if chi.shape != (2, 3) or not np.all(np.isfinite(chi)):
            raise ValueError('require finite dimensionless_spins with shape (2, 3)')
        phys_spins = (masses[:, None] ** 2) * chi
    else:
        chi = np.zeros((2, 3), dtype=float)
        phys_spins = np.zeros((2, 3), dtype=float)
    if np.any(np.linalg.norm(chi, axis=1) >= 1.0):
        raise ValueError('require subextremal dimensionless spins ||chi_h|| < 1')

    e_L = np.asarray(orbital_axis, dtype=float)
    if e_L.shape != (3,) or not np.all(np.isfinite(e_L)) or np.linalg.norm(e_L) == 0.0:
        raise ValueError('orbital_axis must be a finite nonzero 3-vector')
    e_L = e_L / np.linalg.norm(e_L)

    if centers is not None:
        ctrs = np.asarray(centers, dtype=float)
        if ctrs.shape != (2, 3) or not np.all(np.isfinite(ctrs)):
            raise ValueError('centers must have shape (2, 3) and be finite')
        sep_vec = ctrs[0] - ctrs[1]
        D = float(np.linalg.norm(sep_vec))
        if D <= 0.0:
            raise ValueError('centers must be distinct')
        e_r = sep_vec / D
        d = D / M
        c1, c2 = ctrs[0], ctrs[1]
    else:
        d = float(separation_over_mass)
        if not np.isfinite(d) or d <= 0.0:
            raise ValueError('require positive finite separation_over_mass')
        e_r = np.asarray(radial_direction, dtype=float)
        if e_r.shape != (3,) or not np.all(np.isfinite(e_r)) or np.linalg.norm(e_r) == 0.0:
            raise ValueError('radial_direction must be a finite nonzero 3-vector')
        e_r = e_r / np.linalg.norm(e_r)
        D = M * d
        c1 = (m2 / M) * D * e_r
        c2 = -(m1 / M) * D * e_r

    if abs(float(e_L @ e_r)) > 1.0e-10:
        raise ValueError('orbital_axis must be orthogonal to radial separation vector')
    e_r = e_r - float(e_L @ e_r) * e_L
    e_r = e_r / np.linalg.norm(e_r)
    e_phi = np.cross(e_L, e_r)

    triad = np.vstack((e_r, e_phi, e_L))
    chi_loc = chi @ triad.T
    q = m2 / m1
    eta = m1 * m2 / (M * M)
    a = _pn_pt_coeffs(q, chi_loc[0], chi_loc[1], cubic_spin_fix=cubic_spin_fix)
    pt = M * (q / ((1.0 + q) ** 2 * np.sqrt(d))) * (1.0 + sum(ak / d**(k / 2.0) for k, ak in a.items()))
    if radial_order == 'zero':
        pr = 0.0
        rad_label = 'zero'
    elif radial_order == 'quadrupole':
        pr = -M * (64.0 / 5.0) * eta**2 / d**3
        rad_label = 'leading quadrupole radiation reaction'
    else:
        pr = M * _pn_pr_3p5pn(m1, m2, chi_loc[0], chi_loc[1], d, cubic_spin_fix=cubic_spin_fix)
        rad_label = '3.5PN Eq. 2.16 arXiv:1810.00036 (nrpy/nrpypn sign-corrected)'

    P_plus = pr * e_r + pt * e_phi
    P_minus = -P_plus
    v1 = P_plus / np.sqrt(m1 * m1 + float(P_plus @ P_plus))
    v2 = P_minus / np.sqrt(m2 * m2 + float(P_minus @ P_minus))
    holes = (
        KerrHole(m1, tuple(c1), tuple(phys_spins[0]), tuple(v1)),
        KerrHole(m2, tuple(c2), tuple(phys_spins[1]), tuple(v2)),
    )
    L_orb_vec = np.cross(c1, P_plus) + np.cross(c2, P_minus)
    S_vec = phys_spins[0] + phys_spins[1]
    metadata = dict(
        total_rest_seed_mass=M,
        seed_masses=[m1, m2],
        mass_ratio_q=q,
        symmetric_mass_ratio_eta=eta,
        separation=D,
        separation_over_mass=d,
        seed_dimensionless_spins=chi.tolist(),
        triad=dict(e_r=e_r.tolist(), e_phi=e_phi.tolist(), e_L=e_L.tolist()),
        projected_dimensionless_spins=chi_loc.tolist(),
        tangential_momentum=float(pt),
        radial_momentum=float(pr),
        physical_orbital_momenta=[P_plus.tolist(), P_minus.tolist()],
        velocities=[v1.tolist(), v2.tolist()],
        input_orbital_angular_momentum_vector=L_orb_vec.tolist(),
        input_spin_angular_momentum_vector=S_vec.tolist(),
        input_orbital_angular_momentum=float(L_orb_vec @ e_L),
        input_spin_angular_momentum=float(S_vec @ e_L),
        input_total_angular_momentum=float((L_orb_vec + S_vec) @ e_L),
        tangential_order='3.5PN general Eq. A2, arXiv:1810.00036' + (' (nrpypn -9/4 SSS fix)' if cubic_spin_fix else ''),
        radial_order=rad_label,
        cubic_spin_fix=bool(cubic_spin_fix),
        calibration='PN-to-Liu coordinate mapping, binary horizon charges, and eccentricity unevaluated',
        eccentricity=None,
    )
    return holes, metadata


def equal_aligned_quasicircular(total_mass=1.0, separation_over_mass=12., chi=.7,
                               radial_inspiral=True):
    """PN seed estimate for an equal-mass, equal aligned-spin binary.

    Tangential P uses the equal-aligned specialization of Eq. A2 of
    arXiv:1810.00036 through 3.5PN (including the corrected 2.5PN spin sign).
    The sign correction is independently documented by the NRPyPN
    implementation: github.com/zachetienne/nrpytutorial/NRPyPN/PN_p_t.py.
    Radial P is ONLY the leading quadrupole radiation-reaction estimate,
    P_r=mu dr/dt, dr/dt=-(64/5) eta (M/d)**3. It is not a full 3.5PN radial
    prescription. Velocities are chosen so isolated seed ADM P=gamma*m*v.
    Binary horizon masses/spins and eccentricity remain uncalibrated.
    """
    M, d, s = float(total_mass), float(separation_over_mass), float(chi)
    if M <= 0 or d <= 0 or abs(s) >= 1:
        raise ValueError('require M,d>0 and |chi|<1')
    a = {2: 2., 3: -21*s/8, 4: 125/64+3*s*s/4,
         5: -261*s/128,
         6: (163*np.pi**2-2610)/512+205*s*s/128,
         7: -1491*s/1024-85*s**3/64}
    pt = M/(4*np.sqrt(d))*(1+sum(ak/d**(order/2) for order, ak in a.items()))
    pr = -M*(64/5)*(1/4)**2/d**3 if radial_inspiral else 0.
    mass = M/2
    # Hole 0 is on +x; +y tangential momentum gives orbital L along +z.
    P = np.array([pr, pt, 0.])
    v = P/np.sqrt(mass*mass+P@P)
    spin = (0., 0., s*mass*mass)
    holes = (KerrHole(mass, (M*d/2, 0., 0.), spin, tuple(v)),
             KerrHole(mass, (-M*d/2, 0., 0.), spin, tuple(-v)))
    metadata = dict(total_rest_seed_mass=M, separation=M*d,
                    separation_over_mass=d, chi_seed=s, tangential_momentum=pt,
                    radial_momentum=pr, velocity=v.tolist(),
                    input_orbital_angular_momentum=M*d*pt,
                    input_spin_angular_momentum=2*s*mass*mass,
                    input_total_angular_momentum=M*d*pt+2*s*mass*mass,
                    tangential_order='3.5PN equal aligned Eq. A2, arXiv:1810.00036',
                    radial_order='leading quadrupole radiation reaction' if radial_inspiral else 'zero',
                    calibration='PN-to-Liu coordinate mapping, binary horizon charges, and eccentricity unevaluated',
                    eccentricity=None)
    return holes, metadata


class _NativeHole(ctypes.Structure):
    _fields_ = [('mass', ctypes.c_double), ('center', ctypes.c_double*3),
                ('spin', ctypes.c_double*3), ('velocity', ctypes.c_double*3)]


_SCHEMA = (('h', (3, 3)), ('dh', (3, 3, 3)), ('ddh', (3, 3, 3, 3)),
           ('hinv', (3, 3)), ('Gamma', (3, 3, 3)), ('dGamma', (3, 3, 3, 3)),
           ('Ricci', (3, 3)), ('R', ()), ('K_seed', ()), ('dK_seed', (3,)),
           ('M_cov', (3, 3)), ('dM_cov', (3, 3, 3)),
           ('M_up', (3, 3)), ('dM_up', (3, 3, 3)), ('divM', (3,)),
           ('psi_seed', ()), ('dpsi_seed', (3,)), ('ddpsi_seed', (3, 3)),
           ('outer_weight', ()), ('douter_weight', (3,)), ('ddouter_weight', (3, 3)))


def build_bridge(root=None, build_dir=None, compiler=None):
    """Build a small header-only host bridge; never modifies the native kernels."""
    root = Path(root or Path(__file__).resolve().parents[1])
    names = ['src/hyperboloidal_hispid_bridge.cpp', 'src/HiSpID_geometry_kernels.hpp',
             'src/HiSpID_geometry_types.hpp', 'src/HiSpID_jets.hpp',
             'src/HiSpID_trumpet.hpp', 'include/HiSpID.h', 'src/hyperboloidal_cpu_threads.hpp']
    hashes = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
    from hyperboloidal_cpu import compiler_options
    compiler, flags = compiler_options(compiler)
    version = subprocess.check_output([compiler, '--version'], text=True)
    identity = hashlib.sha256(json.dumps([hashes, compiler, flags, version], sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(build_dir or root/'build-hyperboloidal'/'hispid-bridge')
    directory.mkdir(parents=True, exist_ok=True)
    library = directory/f'libhispid-hyperboloidal-{identity}.so'
    if not library.exists():
        temporary = library.with_suffix(f'.{os.getpid()}.tmp.so')
        command = [compiler, *flags,
                   '-I'+str(root/'include'), '-I'+str(root/'src'),
                   str(root/'src/hyperboloidal_hispid_bridge.cpp'), '-o', str(temporary)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        temporary.replace(library)
        (directory/f'{identity}.json').write_text(json.dumps({'sources': hashes, 'command': command}, indent=2)+'\n')
    return library, hashes


def _radial_jets(points, value, first, second=None):
    r = np.linalg.norm(points, axis=-1)
    n = np.divide(points, r[..., None], out=np.zeros_like(points), where=r[..., None] != 0)
    grad = first[..., None]*n
    if second is None:
        return value, grad
    ratio = np.divide(first, r, out=np.array(second, copy=True), where=r != 0)
    hess = ((second-ratio)[..., None, None]*n[..., :, None]*n[..., None, :]
            +ratio[..., None, None]*np.eye(3))
    return value, grad, hess


class HiSpIDHyperboloidalFreeData:
    """C6 exterior localization of two exact, graph-sliced native Kerr seeds.

    F=1 on r<=.45 and F=0 on r>=.60. By default the native C-infinity window
    suppresses each companion completely within .015 of the other puncture
    and becomes one at .04. All distances are compact Cartesian distances.
    Thus the inner h and spin seed tensor retain their isolated forms.
    M is re-trace-projected using the FINAL attenuated h; its raised
    divergence includes derivatives of h and both windows.
    Optional ``companion_profile='rational4'`` instead uses the normalized
    two-center quartic filter recorded in companion_metadata. This is a
    different physical free-data family: it preserves the leading native
    puncture jets but does not retain an exactly isolated finite ball.
    Its length is the midpoint of companion_window, without another width.
    It applies to h, raw spin M, orbital BY and K, with no PDE/source
    attenuation. For scalar_seed='sum', the scalar split is unchanged.

    The scalar baseline is phi0=1+F*(sqrt(Omega)*psi_seed-1), including its
    full Cartesian Hessian. By default scalar F is the original metric F,
    byte for byte. Optional scalar_outer_window separates this prescribed
    scalar split from the metric cutoff, entirely inside the Omega plateau.
    It is exactly 1 outside the scalar F's support. The default
    scalar_seed='attenuated' retains the former isolated scalar near each
    hole. Optional scalar_seed='sum' uses (psi_1+psi_2-1)/sqrt(k), including
    its Cartesian jets, without companion attenuation. This matches the
    inner native background_geometry scalar formula at
    src/HiSpID_geometry_kernels.hpp:255: b.psi=1+sum F_a*(seed_a.psi-1);
    companion f_a multiplies h/K,
    not psi. Our finite outer matching remains unchanged. Changing this
    analytic split does not change the continuum equations: shift the scalar
    correction by phi0_old-phi0_new to retain the same total phi and jets.
    The default binary uses unboosted Liu seeds plus a flat contravariant
    Bowen-York orbital tensor, trace-projected with the final curved metric.
    Its unavoidable local logarithmic vector term is supplied separately as
    W0/dW0/ddW0. The solver must add those jets to its vector correction.
    ``log_window`` changes only that prescribed split; keep ``log_scale``
    fixed and shift the correction by old_Wlog-new_Wlog to retain the same
    physical data. The support must remain strictly away from scri. It need
    not remain inside the isolated-seed ball: the log is a local parametrix,
    while the complete curved equations determine its regular correction.
    ``log_profile='global'`` removes those local vector cutoffs and applies
    the resolved scalar_outer_window to the raw parametrix sum instead.
    Its plateau contains every puncture neighbourhood and its support ends
    before the Omega/K transition. The default 'compact' preserves legacy
    fields exactly. Both choices require the exact vector-correction shift
    when transferring an existing solution, including the new smooth
    contribution of each raw parametrix near the other puncture.
    ``orbital_source='native-boost'`` instead retains the native boosted
    slice, whose puncture correction class requires separate treatment.
    ``background_vector='core-zero'`` additionally supplies
    Wbg=(v_reference-v_core)*x. It is zero on the curved core and has the
    finite scri value -v_core*x. The unknown vector correction must have
    zero outer Dirichlet data. This changes the binary's vector boundary
    free data; it is not a pure gauge equivalence for a curved interior.
    The default 'none' preserves existing archive semantics.
    """
    def __init__(self, holes=None, reference=None, outer_window=(.45, .60),
                 companion_window=(.015, .04), library=None, build_dir=None,
                 orbital_source=None, orbital_momenta=None, background_vector='none',
                 scalar_seed='attenuated', log_window=(.005, .012), log_scale=.005,
                 scalar_outer_window=None, log_profile='compact', companion_profile='compact',
                 boost_blend_radius=0.0, boost_blend_profile='exp6'):
        self.reference = reference or SchwarzschildReference()
        self.k = float(self.reference.k)
        if companion_profile not in ('compact','rational4'):
            raise ValueError("companion_profile must be 'compact' or 'rational4'")
        self.companion_profile = companion_profile
        self.log_window = tuple(map(float, log_window))
        self.log_scale = float(log_scale)
        if log_profile not in ('compact','global'):
            raise ValueError("log_profile must be 'compact' or 'global'")
        self.log_profile = log_profile
        if (len(self.log_window) != 2 or not np.all(np.isfinite(self.log_window))
                or not 0 < self.log_window[0] < self.log_window[1]
                or not np.isfinite(self.log_scale) or self.log_scale <= 0):
            raise ValueError('require 0 < log_window[0] < log_window[1] and positive finite log_scale')
        self.vector_log_metadata = dict(profile=self.log_profile, window=list(self.log_window), log_scale=self.log_scale,
            qualification='analytic vector split only; shift the correction by old_Wlog-new_Wlog, including derivatives, to preserve physical data')
        if scalar_seed not in ('attenuated','sum'):
            raise ValueError("scalar_seed must be 'attenuated' or 'sum'")
        self.scalar_seed=scalar_seed
        self.scalar_seed_metadata=dict(mode=scalar_seed,
            inner_formula='psi_compact=(1+sum('+('' if scalar_seed=='sum' else 'f_a*')+'(psi_native_a-1)))/sqrt(k)',
            native_formula_source='src/HiSpID_geometry_kernels.hpp:255, background_geometry',
            outer_matching='phi0=1+F*(sqrt(Omega)*psi_seed-1), F=.45 to .60 by default',
            qualification='analytic scalar split only; exact correction shift preserves total phi, continuum equations, and physical export')
        if background_vector not in ('none','core-zero'):
            raise ValueError("background_vector must be 'none' or 'core-zero'")
        self.background_vector = background_vector
        self.vector_background_metadata = dict(mode=background_vector,
            unknown_outer_boundary='zero Cartesian vector correction',
            total_outer_boundary='W=0' if background_vector=='none' else 'W=-v_core*x',
            qualification='explicit vector boundary free data; no curved-binary gauge equivalence is asserted')
        if background_vector=='core-zero':
            from hyperboloidal_vector_background import CoreZeroVectorBackground
            self._vector_background=CoreZeroVectorBackground(self.reference)
            self.vector_background_metadata['core_dilation']=self._vector_background.core_dilation
        default_binary = holes is None
        if default_binary:
            holes, self.orbit = equal_aligned_quasicircular()
        else:
            self.orbit = None
        self.orbital_source = orbital_source or ('by-curved' if default_binary else 'native-boost')
        if self.orbital_source not in ('by-curved', 'native-boost', 'boosted-kerr-blended', 'bowen-york'):
            raise ValueError("orbital_source must be 'by-curved', 'native-boost', 'boosted-kerr-blended', or 'bowen-york'")
        self.boost_blend_radius = float(boost_blend_radius)
        self.boost_blend_profile = str(boost_blend_profile)
        self._boost_blend_code = 0
        self.boost_blend_metadata = None
        if self.orbital_source in ('by-curved', 'bowen-york'):
            if orbital_momenta is None:
                if not default_binary:
                    raise ValueError('custom BY seeds require explicit physical orbital_momenta')
                p = np.array([self.orbit['radial_momentum'], self.orbit['tangential_momentum'], 0.])
                orbital_momenta = (p, -p)
            holes = tuple(replace(h, velocity=(0., 0., 0.)) for h in holes)
        elif self.orbital_source == 'boosted-kerr-blended':
            if orbital_momenta is not None:
                raise ValueError('boosted-kerr-blended seeds must not also receive BY momentum')
            if self.boost_blend_profile not in ('exp6', 'rational6'):
                raise ValueError("boost_blend_profile must be 'exp6' or 'rational6'")
            if not np.isfinite(self.boost_blend_radius) or self.boost_blend_radius <= 0:
                raise ValueError('boosted-kerr-blended requires positive finite boost_blend_radius')
            self._boost_blend_code = 1 if self.boost_blend_profile == 'exp6' else 2
            self.boost_blend_metadata = dict(
                orbital_source='boosted-kerr-blended',
                profile=self.boost_blend_profile,
                radius=self.boost_blend_radius,
                formula='g(rho)=1-exp(-(rho/rb)^6)' if self.boost_blend_profile == 'exp6' else 'g(rho)=rho^6/(rho^6+rb^6)',
                qualification='horizon-interior smooth free-data blend from unboosted Liu seed at puncture to exact boosted Liu-Kerr outside horizon; unmodified vacuum CTT equations')
        elif orbital_momenta is not None:
            raise ValueError('native-boost seeds must not also receive BY momentum')
        self.holes = tuple(holes)
        self.orbital_momenta = np.zeros((len(self.holes), 3)) if orbital_momenta is None else np.array(orbital_momenta, dtype=float)
        if self.orbital_momenta.shape != (len(self.holes), 3) or not np.all(np.isfinite(self.orbital_momenta)):
            raise ValueError('orbital_momenta must have shape (number_of_holes,3)')
        if self.orbit is not None:
            self.orbit.update(orbital_source=self.orbital_source,
                              seed_velocities=[list(h.velocity) for h in self.holes])
        if not 1 <= len(self.holes) <= 2:
            raise ValueError('one or two native seeds are supported')
        self.outer_window = tuple(map(float, outer_window))
        self.companion_window = tuple(map(float, companion_window))
        if not 0 < self.outer_window[0] < self.outer_window[1] <= self.reference.r0:
            raise ValueError('outer seed cutoff must end before the Omega/K transition')
        if not 0 <= self.companion_window[0] < self.companion_window[1]:
            raise ValueError('invalid companion suppression window')
        self.companion_length = .5*sum(self.companion_window)
        if not np.isfinite(self.companion_length) or self.companion_length <= 0:
            raise ValueError('positive finite companion length required')
        self.companion_metadata = dict(profile=self.companion_profile,window=list(self.companion_window),
            length=self.companion_length,
            formula='native compact C-infinity window' if companion_profile=='compact' else
                    'f_A=rho_B^4/(rho_B^4+(L/d)^4*rho_A^4), L=(lo+hi)/2',
            qualification='physical constraint free-data choice, not analytic split equivalence; no PDE/source attenuation')
        self.scalar_outer_window = self.outer_window if scalar_outer_window is None else tuple(map(float, scalar_outer_window))
        if (len(self.scalar_outer_window) != 2 or not np.all(np.isfinite(self.scalar_outer_window))
                or not 0 < self.scalar_outer_window[0] < self.scalar_outer_window[1] <= self.reference.r0 + 1e-12):
            raise ValueError('scalar_outer_window must satisfy 0 < lo < hi <= r0 in the Omega plateau')
        if self.scalar_outer_window[1] > self.reference.r0:
            self.scalar_outer_window = (self.scalar_outer_window[0], float(self.reference.r0))
        self._scalar_window_matches_metric = self.scalar_outer_window == self.outer_window
        self.scalar_seed_metadata['outer_window'] = list(self.scalar_outer_window)
        self.scalar_seed_metadata['outer_matching'] = 'phi0=1+Fs*(sqrt(Omega)*psi_seed-1); scalar Fs may differ from metric F'
        centers = np.array([hole.center for hole in self.holes])*self.k
        if np.any(np.linalg.norm(centers, axis=1)+self.log_window[1] >= 1):
            raise ValueError('logarithmic vector support must remain strictly away from scri')
        if self.orbital_source != 'bowen-york':
            if np.any(np.linalg.norm(centers, axis=1)+self.companion_window[1] >= self.outer_window[0]):
                raise ValueError('each inner seed neighbourhood must lie within the F=1 core')
            if np.any(np.linalg.norm(centers, axis=1)+self.companion_window[1] >= self.scalar_outer_window[0]):
                raise ValueError('each inner seed neighbourhood must lie within the scalar F=1 core')
        else:
            if np.any(np.linalg.norm(centers, axis=1) >= self.outer_window[0]):
                raise ValueError('each puncture must lie strictly within the F=1 core')
            if np.any(np.linalg.norm(centers, axis=1) >= self.scalar_outer_window[0]):
                raise ValueError('each puncture must lie strictly within the scalar F=1 core')
        if self.log_profile == 'global':
            if np.any(np.linalg.norm(centers,axis=1)+max(self.companion_window[1],self.log_window[1]) >= self.scalar_outer_window[0]):
                raise ValueError('global logarithmic transition must begin outside every puncture neighbourhood')
            self.vector_log_metadata.update(global_window=list(self.scalar_outer_window),
                window_source='resolved scalar_outer_window; no local vector taper',
                qualification='analytic vector split only; raw sum times global scalar cutoff; exact old_Wlog-new_Wlog correction shift preserves physical data')
        if self.orbital_source != 'bowen-york' and len(centers) == 2 and np.linalg.norm(centers[0]-centers[1]) <= 2*self.companion_window[1]:
            raise ValueError('companion suppression neighbourhoods overlap')
        if len(centers)==2 and (not np.isfinite(np.linalg.norm(centers[0]-centers[1])) or np.linalg.norm(centers[0]-centers[1])==0):
            raise ValueError('companion seed centers must be distinct and finite')
        if self.orbital_source == 'boosted-kerr-blended':
            if np.any(np.linalg.norm(centers, axis=1) + self.boost_blend_radius >= self.outer_window[0]):
                raise ValueError('boost blend radius must lie strictly within the F=1 core')
            if len(centers) == 2 and np.linalg.norm(centers[0] - centers[1]) <= 2 * self.boost_blend_radius:
                raise ValueError('boost blend radii overlap between holes')
        if library is None:
            library, self.source_hashes = build_bridge(build_dir=build_dir)
        else:
            self.source_hashes = None
        self.library_path = str(library)
        self._lib = ctypes.CDLL(str(library))
        if not hasattr(self._lib,'hyperboloidal_hispid_abi') or self._lib.hyperboloidal_hispid_abi()!=3:
            raise RuntimeError('native HiSpID bridge ABI mismatch; rebuild the local bridge')
        self._width = self._lib.hyperboloidal_hispid_width()
        if self._width != sum(int(np.prod(shape)) for _, shape in _SCHEMA):
            raise RuntimeError('native bridge schema mismatch')
        dp = ctypes.POINTER(ctypes.c_double)
        self._sample = self._lib.hyperboloidal_hispid_sample
        self._sample.argtypes = [ctypes.c_size_t, dp, ctypes.c_double,
                                 ctypes.POINTER(_NativeHole), ctypes.c_int, dp, dp,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, dp, ctypes.POINTER(ctypes.c_int)]
        self._sample.restype = ctypes.c_int
        self._sample_boosted = getattr(self._lib, 'hyperboloidal_hispid_sample_boosted', None)
        if self._sample_boosted is not None:
            self._sample_boosted.argtypes = [ctypes.c_size_t, dp, ctypes.c_double,
                                             ctypes.POINTER(_NativeHole), ctypes.c_int, dp, dp,
                                             ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_double, ctypes.c_int, dp, ctypes.POINTER(ctypes.c_int)]
            self._sample_boosted.restype = ctypes.c_int
        elif self.orbital_source == 'boosted-kerr-blended':
            raise RuntimeError('native HiSpID bridge lacks hyperboloidal_hispid_sample_boosted; rebuild bridge')
        self._sample_bowen_york = getattr(self._lib, 'hyperboloidal_hispid_sample_bowen_york', None)
        if self._sample_bowen_york is not None:
            self._sample_bowen_york.argtypes = [ctypes.c_size_t, dp, ctypes.c_double,
                                                ctypes.POINTER(_NativeHole), ctypes.c_int, dp, dp,
                                                ctypes.c_int, dp, ctypes.POINTER(ctypes.c_int)]
            self._sample_bowen_york.restype = ctypes.c_int
        elif self.orbital_source == 'bowen-york':
            raise RuntimeError('native HiSpID bridge lacks hyperboloidal_hispid_sample_bowen_york; rebuild bridge')

    @property
    def punctures(self):
        """Exact affine leading scalar; no isotropic c/r substitution."""
        is_by = (self.orbital_source == 'bowen-york')
        return tuple(dict(center=self.k*np.array(h.center),
                          boost_matrix=np.eye(3) if self.orbital_source in ('boosted-kerr-blended', 'bowen-york') else h.boost_matrix,
                          psi_coefficient=(0.5*h.mass if is_by else h.liu_coefficient)*np.sqrt(self.k),
                          phi_coefficient=(0.5*h.mass if is_by else h.liu_coefficient)*np.sqrt(self.k*self.reference.omega_plateau),
                          physical_liu_coefficient=0.5*h.mass if is_by else h.liu_coefficient,
                          rest_mass=h.mass, spin=np.array(h.spin), velocity=np.array(h.velocity),
                          liu_metric_linear=0.0 if is_by else (np.linalg.norm(h.spin)/h.mass)**2/(4*h.liu_coefficient**3*self.k),
                          orbital_momentum=self.orbital_momenta[a].copy(),
                          orbital_momentum_compact=self.orbital_momenta[a]/self.k)
                     for a, h in enumerate(self.holes))

    def _native(self, points, holes, isolated, apply_boost_blend=None):
        points = np.asarray(points, dtype=float)
        if points.shape[-1:] != (3,) or np.any(~np.isfinite(points)):
            raise ValueError('points must be finite Cartesian (...,3) arrays')
        shape = points.shape[:-1]
        xyz = np.ascontiguousarray(points.reshape(-1, 3))
        native = (_NativeHole*len(holes))(*[_NativeHole(h.mass, (ctypes.c_double*3)(*h.center),
                    (ctypes.c_double*3)(*h.spin), (ctypes.c_double*3)(*h.velocity)) for h in holes])
        windows = np.array(self.outer_window+self.companion_window, dtype=float)
        out = np.empty((len(xyz), self._width))
        status = np.empty(len(xyz), dtype=np.int32)
        dp = ctypes.POINTER(ctypes.c_double)
        momenta = np.zeros((len(holes),3)) if isolated else np.ascontiguousarray(self.orbital_momenta)
        if apply_boost_blend is None:
            apply_boost_blend = (self.orbital_source == 'boosted-kerr-blended' and not isolated)
        if self.orbital_source == 'bowen-york':
            result = self._sample_bowen_york(len(xyz), xyz.ctypes.data_as(dp), self.k, native, len(holes),
                     momenta.ctypes.data_as(dp), windows.ctypes.data_as(dp), int(isolated),
                     out.ctypes.data_as(dp), status.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        elif apply_boost_blend and self._boost_blend_code > 0:
            result = self._sample_boosted(len(xyz), xyz.ctypes.data_as(dp), self.k, native, len(holes), momenta.ctypes.data_as(dp),
                     windows.ctypes.data_as(dp), int(isolated), int(self.scalar_seed=='sum'), int(self.companion_profile=='rational4'),
                     self.boost_blend_radius, self._boost_blend_code, out.ctypes.data_as(dp),
                     status.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        else:
            result = self._sample(len(xyz), xyz.ctypes.data_as(dp), self.k, native, len(holes), momenta.ctypes.data_as(dp),
                     windows.ctypes.data_as(dp), int(isolated), int(self.scalar_seed=='sum'), int(self.companion_profile=='rational4'), out.ctypes.data_as(dp),
                     status.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if result or np.any(status):
            bad = np.flatnonzero(status)
            raise ValueError(f'native seed rejected points {bad[:8].tolist()}, statuses {status[bad[:8]].tolist()}, call={result}')
        fields, offset = {}, 0
        for name, tail in _SCHEMA:
            count = int(np.prod(tail))
            fields[name] = out[:, offset:offset+count].reshape(shape+tail)
            offset += count
        return fields

    def isolated(self, points, index=0):
        """Unattenuated exact seed jets in compact coordinates, no Omega factor."""
        return self._native(points, (self.holes[index],), True, apply_boost_blend=False)

    def _isolated_blended(self, points, index=0):
        """Unattenuated single-hole seed jets with the active boost blend applied."""
        return self._native(points, (self.holes[index],), True,
                            apply_boost_blend=(self.orbital_source == 'boosted-kerr-blended'))

    def sample(self, points):
        points = np.asarray(points, dtype=float)
        fields = self._native(points, self.holes, False)
        r = np.linalg.norm(points, axis=-1)
        # Nominal unit-sphere angles can have a norm a few ulps above one.
        # Only the scalar profile argument is rounded to its closed endpoint;
        # retain the Cartesian points and every sampled tensor unchanged.
        if np.any(r > 1+2e-14):
            raise ValueError('points lie outside the compact unit ball')
        free = self.reference.free_data(np.minimum(r,1.))
        omega, do, ddo = _radial_jets(points, free['omega'], free['domega'], free['ddomega'])
        K, dK = _radial_jets(points, free['K'], free['dK'])
        fields.update(omega=omega, domega=do, ddomega=ddo,
                      K=K+fields['K_seed'], dK=dK+fields['dK_seed'])
        # Scalar F has compact support inside Omega's constant plateau. The
        # legacy branch reuses the exact native metric-cutoff bytes and keeps
        # all previous auxiliary psi values. No native ABI change is needed.
        if self._scalar_window_matches_metric:
            F, Fg, Fh = (fields[name] for name in ('outer_weight', 'douter_weight', 'ddouter_weight'))
        else:
            lo, hi = self.scalar_outer_window
            z = np.clip((r-lo)/(hi-lo), 0., 1.)
            value = 1-betainc(7, 7, z)
            first = -12012*z**6*(1-z)**6/(hi-lo)
            second = -72072*z**5*(1-z)**5*(1-2*z)/(hi-lo)**2
            F, Fg, Fh = _radial_jets(points, value, first, second)
            extend = (F != 0) & (fields['outer_weight'] == 0)
            if np.any(extend):
                # The bridge did not evaluate seeds outside metric support.
                # These previously unused auxiliary psi jets now enter the
                # scalar split. Companion weights are already one here by
                # the inner-neighbourhood/outer-window constructor checks.
                xyz = points[extend]
                psi = np.full(len(xyz), -(len(self.holes)-1)/np.sqrt(self.k))
                dpsi, ddpsi = np.zeros((len(xyz), 3)), np.zeros((len(xyz), 3, 3))
                for index in range(len(self.holes)):
                    seed = self._isolated_blended(xyz, index)
                    psi += seed['psi_seed']; dpsi += seed['dpsi_seed']; ddpsi += seed['ddpsi_seed']
                for name, values in (('psi_seed', psi), ('dpsi_seed', dpsi), ('ddpsi_seed', ddpsi)):
                    fields[name] = fields[name].copy()
                    fields[name][extend] = values
        fields.update(scalar_weight=F, dscalar_weight=Fg, ddscalar_weight=Fh)
        # Evaluate only
        # that support, so sqrt(Omega) derivatives never form 0/0 at scri.
        phi = np.ones_like(F)
        dphi = np.zeros(F.shape+(3,))
        ddphi = np.zeros(F.shape+(3, 3))
        active = F != 0
        if np.any(active):
            o, og, oh = omega[active], do[active], ddo[active]
            root = np.sqrt(o)
            rg = og/(2*root[..., None])
            rh = oh/(2*root[..., None, None])-og[..., :, None]*og[..., None, :]/(4*o[..., None, None]**1.5)
            p, pg, ph = (fields[name][active] for name in ('psi_seed', 'dpsi_seed', 'ddpsi_seed'))
            a = root*p-1
            ag = root[..., None]*pg+p[..., None]*rg
            ah = (root[..., None, None]*ph+p[..., None, None]*rh
                  +rg[..., :, None]*pg[..., None, :]+pg[..., :, None]*rg[..., None, :])
            f, fg, fh = F[active], Fg[active], Fh[active]
            phi[active] += f*a
            dphi[active] = f[..., None]*ag+a[..., None]*fg
            ddphi[active] = (f[..., None, None]*ah+a[..., None, None]*fh
                            +fg[..., :, None]*ag[..., None, :]+ag[..., :, None]*fg[..., None, :])
        fields.update(phi0=phi, dphi0=dphi, ddphi0=ddphi)
        if self.orbital_source == 'by-curved':
            from hyperboloidal_puncture_log import puncture_log_jets
            fields.update(puncture_log_jets(points, self.punctures, self.log_window, self.log_scale,
                global_window=self.scalar_outer_window if self.log_profile=='global' else None))
        else:
            fields.update(W0=np.zeros(points.shape),dW0=np.zeros(points.shape+(3,)),
                          ddW0=np.zeros(points.shape+(3,3)))
        # Preserve the two prescribed pieces separately for reproducibility
        # and diagnosis. The solver consumes their sum through W0 jets.
        for source,destination in (('W0','Wlog'),('dW0','dWlog'),('ddW0','ddWlog')):
            fields[destination]=fields[source].copy()
        if self.background_vector=='core-zero':
            background=self._vector_background.jets(points)
            for name in ('Wbg','dWbg','ddWbg'):fields[name]=background[name]
        else:
            fields.update(Wbg=np.zeros(points.shape),dWbg=np.zeros(points.shape+(3,)),
                          ddWbg=np.zeros(points.shape+(3,3)))
        for total,background in (('W0','Wbg'),('dW0','dWbg'),('ddW0','ddWbg')):
            fields[total]=fields[total]+fields[background]
        return fields


def physical_seed(fields):
    """Reconstruct exact isolated gamma/K from .isolated(), for independent tests."""
    p, h = fields['psi_seed'], fields['h']
    gamma = p[..., None, None]**4*h
    Kcov = fields['M_cov']/p[..., None, None]**2+gamma*fields['K_seed'][..., None, None]/3
    return {'gamma': gamma, 'K_cov': Kcov}
