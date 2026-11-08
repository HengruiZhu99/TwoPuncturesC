"""Coordinate-sphere Hawking mass from angularly resolved physical ADM data.

No spherical-symmetry assumption is made about gamma, K, or their first
derivatives. A coordinate sphere is merely the specified integration surface.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss


def coordinate_sphere_hawking_mass(sample, radius, ntheta=24, nphi=None,
                                  center=(0., 0., 0.), return_samples=False):
    """Integrate Hawking mass using physical gamma,K_cov,dgamma (last derivative).

    With K_ij=-Lie_n gamma_ij/2, theta_out=H-tr_surface K and
    theta_in=-H-tr_surface K. Their product is (tr_surface K)^2-H^2.
    sample is a callable or an object exposing .physical(points).
    """
    radius = float(radius)
    if not np.isfinite(radius) or radius <= 0 or not isinstance(ntheta, (int, np.integer)) or ntheta < 2:
        raise ValueError('positive finite radius and integer ntheta>=2 required')
    nphi = 2*ntheta+1 if nphi is None else int(nphi)
    if nphi < 3:
        raise ValueError('nphi>=3 required')
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or np.any(~np.isfinite(center)):
        raise ValueError('center must be a finite Cartesian triple')
    mu, weights_mu = leggauss(ntheta)
    azimuth = 2*np.pi*(np.arange(nphi)+.173)/nphi
    z, a = np.meshgrid(mu, azimuth, indexing='ij')
    n = np.stack((np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z), axis=-1).reshape(-1, 3)
    weights = np.repeat(weights_mu*(2*np.pi/nphi), nphi)
    points = center+radius*n
    call = sample if callable(sample) else sample.physical
    data = call(points)
    g, K, dg = (np.asarray(data[key]) for key in ('gamma', 'K_cov', 'dgamma'))
    if g.shape != (len(points), 3, 3) or K.shape != g.shape or dg.shape != (len(points), 3, 3, 3):
        raise ValueError('physical sample must supply gamma/K_cov/dgamma with Cartesian derivative last')
    if any(np.any(~np.isfinite(value)) for value in (g, K, dg)):
        raise ValueError('nonfinite physical surface geometry')
    np.linalg.cholesky(g)
    gi = np.linalg.inv(g)
    sigma2 = np.einsum('nij,ni,nj->n', gi, n, n)
    sigma = np.sqrt(sigma2)
    unit_cov = n/sigma[:, None]
    unit_up = np.einsum('nij,nj->ni', gi, unit_cov)
    tangent_inverse = gi-unit_up[:, :, None]*unit_up[:, None, :]
    # Contract the first-kind connection with the raised Euclidean normal;
    # this is sufficient for Gamma^k_ij*n_k, without building a curvature.
    raised_n = np.einsum('nij,nj->ni', gi, n)
    normal_connection = np.zeros_like(g)
    for i in range(3):
        for j in range(3):
            first_kind = .5*(dg[:, :, j, i]+dg[:, :, i, j]-dg[:, i, j, :])
            normal_connection[:, i, j] = np.sum(raised_n*first_kind, axis=-1)
    level_hessian = (np.eye(3)-n[:, :, None]*n[:, None, :])/radius-normal_connection
    mean_curvature = np.einsum('nij,nij->n', tangent_inverse, level_hessian)/sigma
    trace_surface_K = np.einsum('nij,nij->n', tangent_inverse, K)
    theta_out = mean_curvature-trace_surface_K
    theta_in = -mean_curvature-trace_surface_K
    area_density = radius**2*np.sqrt(np.linalg.det(g))*sigma
    area = float(np.sum(weights*area_density))
    # Factoring the difference of squares avoids an unnecessary subtraction
    # of separately rounded squares near large hyperboloidal spheres.
    product = (trace_surface_K-mean_curvature)*(trace_surface_K+mean_curvature)
    expansion_integral = float(np.sum(weights*area_density*product))
    mass = np.sqrt(area/(16*np.pi))*(1+expansion_integral/(16*np.pi))
    result = dict(radius=radius, center=center.tolist(), ntheta=int(ntheta), nphi=nphi,
                  area=area, area_radius=float(np.sqrt(area/(4*np.pi))),
                  expansion_product_integral=expansion_integral, hawking_mass=float(mass),
                  theta_out_min=float(np.min(theta_out)), theta_out_max=float(np.max(theta_out)),
                  theta_in_min=float(np.min(theta_in)), theta_in_max=float(np.max(theta_in)))
    if return_samples:
        result['samples'] = dict(points=points, solid_angle_weights=weights, area_density=area_density,
                                 mean_curvature=mean_curvature, trace_surface_K=trace_surface_K,
                                 theta_out=theta_out, theta_in=theta_in)
    return result
