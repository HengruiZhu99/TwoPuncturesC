"""Fixed-cut Bondi charges for the declared flat, K=-3, unit-scri collar.

Physical convention: gamma=phi**4/Omega**2*h and
K_cov=Omega/phi**2*Ahat_cov + K*gamma/3, K_ij=-Lie_n(gamma_ij)/2.
Only the special collar h=delta, Omega=(1-r*r)/2, phi=1+Omega**3*w
is supported. This is not an ADM charge evaluator or a general BMS-frame
finder. Bardeen--Buchman (arXiv:1111.2596), Eqs. (44)--(49), give
mass_aspect=8*w+Ahat_nn/2 in these conventions; see the accompanying note.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss


FRAME = 'fixed-unit-round-cut-cartesian-frame'


def sphere_quadrature(ntheta=24, nphi=None):
    """Unit directions and unnormalised solid-angle weights; no symmetry reduction."""
    if not isinstance(ntheta, (int, np.integer)) or ntheta < 2:
        raise ValueError('integer ntheta >= 2 required')
    nphi = 2*ntheta+1 if nphi is None else nphi
    if not isinstance(nphi, (int, np.integer)) or nphi < 3:
        raise ValueError('integer nphi >= 3 required')
    mu, weights = leggauss(ntheta)
    z, azimuth = np.meshgrid(mu, 2*np.pi*(np.arange(nphi)+.173)/nphi, indexing='ij')
    n = np.stack((np.sqrt(1-z*z)*np.cos(azimuth),
                  np.sqrt(1-z*z)*np.sin(azimuth), z), axis=-1).reshape(-1, 3)
    return n, np.repeat(weights*(2*np.pi/nphi), nphi)


def _sample(sample, points):
    call = sample if callable(sample) else sample.conformal
    out = call(points)
    shapes = dict(h=(3, 3), dh=(3, 3, 3), ddh=(3, 3, 3, 3),
                  phi=(), grad_phi=(3,), hess_phi=(3, 3),
                  omega=(), grad_omega=(3,), hess_omega=(3, 3),
                  K=(), grad_K=(3,), Ahat=(3, 3), raw_scalar=(),
                  raw_scalar_gradient=(3,), raw_scalar_hessian=(3, 3))
    result = {}
    for name, shape in shapes.items():
        value = np.asarray(out[name], dtype=float)
        if value.shape != (len(points),)+shape or not np.all(np.isfinite(value)):
            raise ValueError(f'finite {name} array with shape {(len(points),)+shape} required')
        result[name] = value
    if np.any(result['phi'] <= 0):
        raise ValueError('positive phi required')
    return result


def _collar_defects(data, points, L=3.0):
    ot = (1-np.sum(points*points, axis=-1))/2
    got = -points
    o = ot / L
    go = got / L
    w, dw, ddw = (data[key] for key in
                  ('raw_scalar', 'raw_scalar_gradient', 'raw_scalar_hessian'))
    phi = 1+ot**3*w
    dphi = ot[:, None]**3*dw+3*(ot*ot*w)[:, None]*got
    hphi = ot[:, None, None]**3*ddw
    hphi += 3*ot[:, None, None]**2*(got[:, :, None]*dw[:, None, :]+dw[:, :, None]*got[:, None, :])
    hphi += 6*(ot*w)[:, None, None]*got[:, :, None]*got[:, None, :]
    hphi -= 3*(ot*ot*w)[:, None, None]*np.eye(3)
    return {name: float(np.max(abs(value))) for name, value in dict(
        h_flat=data['h']-np.eye(3), dh_flat=data['dh'], ddh_flat=data['ddh'],
        K_constant=data['K']+3.0/L, dK_constant=data['grad_K'],
        omega=data['omega']-o, grad_omega=data['grad_omega']-go,
        hess_omega=data['hess_omega']+np.eye(3)/L,
        phi_chart=data['phi']-phi, grad_phi_chart=data['grad_phi']-dphi,
        hess_phi_chart=data['hess_phi']-hphi).items()}


def scri_bondi_charges(sample, ntheta=24, nphi=None, *,
                       collar_radii=(.98, .99), frame=FRAME,
                       applicability_tolerance=2e-10, return_samples=False, L=None):
    """Compute E, P, rest mass, and rotation J on the prescribed initial cut.

    The caller declares the round-cut Cartesian Bondi frame. Sample checks
    reject a changed collar, but cannot establish regular conformal spacetime
    completion or vacuum constraints. Robin/trace defects are reported rather
    than hidden by modifying fields. J is the rotation charge in this fixed
    shear-free collar/frame, not a supertranslation-invariant intrinsic spin.
    Quadrature error and elliptic/resolution error must be assessed separately.
    """
    if frame != FRAME:
        raise ValueError('this evaluator supports only the declared fixed round-cut frame')
    if not np.isfinite(applicability_tolerance) or applicability_tolerance <= 0:
        raise ValueError('positive finite applicability_tolerance required')
    radii = np.asarray(collar_radii, dtype=float)
    if radii.ndim != 1 or not len(radii) or np.any(~np.isfinite(radii)) or np.any((radii <= 0) | (radii >= 1)):
        raise ValueError('one or more collar radii strictly between zero and one required')
    if L is None:
        ref = getattr(sample, 'reference', None)
        L = float(getattr(ref, 'L', 3.0))
    else:
        L = float(L)
    n, weights = sphere_quadrature(ntheta, nphi)
    boundary = _sample(sample, n)
    defects = _collar_defects(boundary, n, L=L)
    for radius in radii:
        local = _collar_defects(_sample(sample, radius*n), radius*n, L=L)
        defects = {key: max(defects[key], local[key]) for key in defects}
    if max(defects.values()) > applicability_tolerance:
        bad = {key: value for key, value in defects.items() if value > applicability_tolerance}
        raise ValueError(f'flat K={-3.0/L} unit-scri collar/chart prerequisites failed: {bad}')
    A, w = boundary['Ahat'], boundary['raw_scalar']
    radial_A = np.einsum('nij,nj->ni', A, n)
    q = np.einsum('ni,ni->n', n, radial_A)
    aspect = 8.0*L*w + (0.5/L)*q
    normalized = weights/(4*np.pi)
    energy = float(np.sum(normalized*aspect))
    momentum = np.einsum('n,n,ni->i', normalized, aspect, n)
    angular_momentum = .5*np.einsum('n,ni->i', normalized, np.cross(n, radial_A))
    rest_squared = energy*energy-float(np.sum(momentum*momentum))
    robin = np.sum(n*boundary['raw_scalar_gradient'], axis=-1)+3*w
    trace = np.trace(A, axis1=-2, axis2=-1)
    symmetry = A-A.swapaxes(-2, -1)
    result = dict(
        frame=frame, cut_radius=1., K_scri=-3.0/L, curvature_radius=L, ntheta=int(ntheta),
        nphi=int(2*ntheta+1 if nphi is None else nphi),
        energy=energy, momentum=momentum.tolist(),
        momentum_norm=float(np.linalg.norm(momentum)),
        rest_mass_squared=rest_squared,
        rest_mass=float(np.sqrt(rest_squared)) if rest_squared >= 0 else None,
        future_timelike=bool(energy > 0 and rest_squared > 0),
        angular_momentum=angular_momentum.tolist(),
        scalar_energy_piece=float(np.sum(normalized*(8.0*L*w))),
        curvature_energy_piece=float(np.sum(normalized*(0.5*q/L))),
        mass_aspect_min=float(np.min(aspect)), mass_aspect_max=float(np.max(aspect)),
        applicability=dict(sampled_collar_radii=radii.tolist(), defects=defects,
                           tolerance=float(applicability_tolerance)),
        regularity=dict(robin_linf=float(np.max(abs(robin))),
                        Ahat_trace_linf=float(np.max(abs(trace))),
                        Ahat_antisymmetric_linf=float(np.max(abs(symmetry)))),
        status='conditional-fixed-cut-charge-diagnostic',
        qualification=('Assumes vacuum constraints and a regular shear-free flat CMC collar on this fixed cut. '
                       'Sampled collar checks do not prove continuum regularity. J is the rotation charge about '
                       'the stated origin; no center-of-mass charge, rest-frame transform, horizon calibration, '
                       'eccentricity estimate, or physical error bound is supplied.'))
    if return_samples:
        result['samples'] = dict(directions=n, solid_angle_weights=weights,
                                 w=w, radial_Ahat=q, mass_aspect=aspect,
                                 rotation_integrand=np.cross(n, radial_A), robin=robin)
    return result
