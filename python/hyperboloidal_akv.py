"""Normalized, divergence-free Cook--Whiting approximate Killing vectors.

This is a surface diagnostic, independent of the horizon finder and elliptic
solver.  All metric derivative indices are last.  All azimuthal modes are
retained.  The curvature-weighted Cook--Whiting eigenproblem is used, rather
than the sometimes-used unweighted gradient norm.  Its lowest *resolved,
nondegenerate* mode defines one signed angular momentum, not three Cartesian
invariants.  The embedded pole axis is reported separately.

References: Cook & Whiting, arXiv:0706.0199; range normalization is Eq. (A21)
of Lovelace et al., arXiv:0805.4192.  The latter sets the potential-averaged orbit
parameter length to 2*pi; only an exact axial symmetry has every orbit 2*pi.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, solve_triangular
from scipy.linalg.blas import dsyrk
from scipy.optimize import root
try:
    from scipy.special import sph_harm
except ImportError:
    from scipy.special import sph_harm_y as _sph_harm_y
    def sph_harm(m, n, phi, theta):
        return _sph_harm_y(n, m, theta, phi)


def physical_geometry_from_conformal(data):
    """Physical gamma, first/second jets and K from existing sampler fields."""
    p, o = np.asarray(data['phi']), np.asarray(data['omega'])
    if np.any(p <= 0) or np.any(o <= 0):
        raise ValueError('positive phi and Omega required for physical geometry')
    dp, do = np.asarray(data['grad_phi']), np.asarray(data['grad_omega'])
    lp = dp/p[..., None]-.5*do/o[..., None]
    ll = data['hess_phi']/p[..., None, None]-dp[..., :, None]*dp[..., None, :]/p[..., None, None]**2
    ll -= .5*data['hess_omega']/o[..., None, None]-.5*do[..., :, None]*do[..., None, :]/o[..., None, None]**2
    scale = (p/np.sqrt(o))**4
    h, dh, ddh = (np.asarray(data[k]) for k in ('h', 'dh', 'ddh'))
    gamma = scale[..., None, None]*h
    dg = scale[..., None, None, None]*(dh+4*h[..., None]*lp[..., None, None, :])
    ddg = ddh+4*(dh[..., :, None]*lp[..., None, None, None, :]
                 +dh[..., None, :]*lp[..., None, None, :, None])
    ddg += h[..., None, None]*(4*ll+16*lp[..., :, None]*lp[..., None, :])[..., None, None, :, :]
    ddg *= scale[..., None, None, None, None]
    acov = np.einsum('...ia,...jb,...ab->...ij', h, h, data['Ahat'])
    K = acov/np.sqrt(scale)[..., None, None]+gamma*np.asarray(data['K'])[..., None, None]/3
    return dict(gamma=gamma, dgamma=dg, ddgamma=ddg, K_cov=K)


def _modes(lmax):
    return np.array([(l, m) for l in range(lmax+1) for m in range(-l, l+1)], dtype=int)


def harmonic_jets(lmax, theta, phi):
    """Real phase-removed harmonic values and two angular derivatives.

    Ordering is ell=0..L, m=-ell..ell, with sine modes at negative m.
    This angular-coordinate routine requires points strictly off the poles.
    """
    theta, phi = np.asarray(theta), np.asarray(phi)
    if theta.shape != phi.shape or theta.ndim != 1 or np.any(np.sin(theta) <= 0):
        raise ValueError('matching 1-D angles away from the coordinate poles required')
    modes = _modes(lmax)
    ell, signed = modes.T
    order = np.abs(signed)
    z = sph_harm(order[None, :], ell[None, :], phi[:, None], theta[:, None])
    upper = sph_harm(np.minimum(order+1, ell)[None, :], ell[None, :], phi[:, None], theta[:, None])
    dz = order[None, :]/np.tan(theta[:, None])*z
    dz += np.sqrt((ell-order)*(ell+order+1))[None, :]*np.exp(-1j*phi[:, None])*upper
    ddz = (-ell*(ell+1)+order**2/np.sin(theta[:, None])**2)*z-dz/np.tan(theta[:, None])
    scale = np.where(order, np.sqrt(2.)*(-1.)**order, 1.)
    component = lambda a: scale[None, :]*np.where(signed[None, :] < 0, a.imag, a.real)
    value = component(z)
    gradient = np.stack((component(dz), component(1j*order*z)), axis=-1)
    hessian = np.empty(value.shape+(2, 2))
    hessian[..., 0, 0] = component(ddz)
    hessian[..., 0, 1] = hessian[..., 1, 0] = component(1j*order*dz)
    hessian[..., 1, 1] = -order**2*value
    return value, gradient, hessian


def _values_tangents(lmax, directions):
    """Pole-regular Cartesian unit-sphere gradient, using angular momentum."""
    n = np.atleast_2d(np.asarray(directions, dtype=float))
    n = n/np.linalg.norm(n, axis=-1)[:, None]
    theta, phi = np.arccos(np.clip(n[:, 2], -1, 1)), np.arctan2(n[:, 1], n[:, 0])
    modes = _modes(lmax); ell, signed = modes.T; order = np.abs(signed)
    z = sph_harm(order[None, :], ell[None, :], phi[:, None], theta[:, None])
    up = np.sqrt((ell-order)*(ell+order+1))[None, :]*sph_harm(
        np.minimum(order+1, ell)[None, :], ell[None, :], phi[:, None], theta[:, None])
    down_order = np.where(ell, order-1, 0)
    down = np.sqrt((ell+order)*(ell-order+1))[None, :]*sph_harm(
        down_order[None, :], ell[None, :], phi[:, None], theta[:, None])
    angular_momentum = np.stack(((up+down)/2, (up-down)/(2j), order*z), axis=-1)
    tangent = -1j*np.cross(n[:, None, :], angular_momentum)
    scale = np.where(order, np.sqrt(2.)*(-1.)**order, 1.)
    values = scale[None, :]*np.where(signed[None, :] < 0, z.imag, z.real)
    tangents = scale[None, :, None]*np.where(signed[None, :, None] < 0, tangent.imag, tangent.real)
    return values, tangents


def native_surface_coefficients(surface):
    """Convert native FastFlow's real basis into this module's harmonic basis."""
    lmax = len(surface['a0'])-1
    if lmax < 0:
        raise ValueError('surface has no harmonic coefficients')
    c = np.array([surface['a0'][l] if m == 0 else (-1.)**abs(m)*
                  surface['ac' if m > 0 else 'as'][l*(lmax+1)+abs(m)]
                  for l, m in _modes(lmax)])
    if not np.all(np.isfinite(c)):
        raise ValueError('nonfinite surface coefficients')
    return c


def surface_geometry(surface, geometry, theta, phi, weights):
    """Physical induced metric, connection and Gauss curvature on a surface.

    ``weights`` integrate the unit sphere.  The callback supplies physical
    gamma/dgamma/ddgamma/K_cov.  No constraint equation or symmetry is used.
    """
    # Lazy import intentionally respects a caller's frozen geometry context.
    from hyperboloidal_curved import MetricGeometry
    center = np.asarray(surface['center'], dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError('finite Cartesian surface center required')
    theta, phi, weights = map(np.asarray, (theta, phi, weights))
    c = native_surface_coefficients(surface)
    Y, dY, ddY = harmonic_jets(len(surface['a0'])-1, theta, phi)
    r = np.einsum('pm,m->p',Y,c); dr = np.einsum('pma,m->pa', dY, c); ddr = np.einsum('pmab,m->pab', ddY, c)
    if np.any(r <= 0):
        raise ValueError('star-shaped surface must have positive radius')
    sin, cos = np.sin(theta), np.cos(theta)
    n = np.array([sin*np.cos(phi), sin*np.sin(phi), cos]).T
    et = np.array([cos*np.cos(phi), cos*np.sin(phi), -sin]).T
    ep = np.array([-np.sin(phi), np.cos(phi), np.zeros_like(phi)]).T
    dn = np.stack((et, sin[:, None]*ep), axis=-1)
    ddn = np.empty((len(r), 3, 2, 2))
    ddn[..., 0, 0] = -n
    ddn[..., 0, 1] = ddn[..., 1, 0] = cos[:, None]*ep
    ddn[..., 1, 1] = -sin[:, None]**2*n-sin[:, None]*cos[:, None]*et
    x = center+r[:, None]*n
    e = n[..., None]*dr[:, None, :]+r[:, None, None]*dn
    de = n[..., None, None]*ddr[:, None, :, :]+r[:, None, None, None]*ddn
    de += dn[..., :, None]*dr[:, None, None, :]+dn[..., None, :]*dr[:, None, :, None]
    f = geometry(x)
    g, dg, ddg, K = (np.asarray(f[key]) for key in ('gamma', 'dgamma', 'ddgamma', 'K_cov'))
    ambient = MetricGeometry(g, dg, ddg)
    if K.shape != g.shape or not np.all(np.isfinite(K)):
        raise ValueError('invalid physical extrinsic curvature')
    q = np.einsum('pia,pij,pjb->pab', e, g, e)
    invq = np.linalg.inv(q)
    det = np.linalg.det(q)
    if np.any(det <= 0) or np.any(~np.isfinite(det)):
        raise ValueError('nonpositive induced metric')
    da = weights*np.sqrt(det)/sin
    covnormal = np.cross(e[..., 0], e[..., 1])
    normal = np.einsum('pij,pj->pi', ambient.inverse, covnormal)
    norm = np.sqrt(np.einsum('pi,pi->p', normal, covnormal))
    normal /= norm[:, None]; covnormal /= norm[:, None]
    # Ambient covariant second derivative of the embedding.  Its tangent
    # projection is the induced Christoffel symbol; its normal projection
    # gives the second fundamental form (sign immaterial in Gauss's identity).
    accel = de+np.einsum('pijk,pja,pkb->piab', ambient.Gamma, e, e)
    connection = np.einsum('pcd,pid,pij,pjab->pcab', invq, e, g, accel)
    second_form = -np.einsum('pi,piab->pab', covnormal, accel)
    mean = np.einsum('pab,pab->p', invq, second_form)
    square = np.einsum('pac,pbd,pab,pcd->p', invq, invq, second_form, second_form)
    curvature = ambient.R-2*np.einsum('pij,pi,pj->p', ambient.Ricci, normal, normal)+mean**2-square
    return dict(points=x, directions=n, radius=r, tangents=e, metric=q,
                inverse=invq, connection=connection, curvature=curvature,
                weights=da, normal=normal, covnormal=covnormal,
                gamma=g, K_cov=K, area=float(np.sum(da)), determinant=det)


def _critical_points(coefficients, lmax, seeds=98, tolerance=2e-9):
    """Bounded multistart stationary-point audit; not a topology proof."""
    coeff = np.asarray(coefficients)
    amplitude = max(np.linalg.norm(coeff), np.finfo(float).tiny)
    coeff = coeff/amplitude
    j = np.arange(seeds-6)
    z = 1-2*(j+.5)/len(j)
    az = np.pi*(3-np.sqrt(5))*j
    starts = np.c_[np.sqrt(1-z*z)*np.cos(az), np.sqrt(1-z*z)*np.sin(az), z]
    starts = np.concatenate((np.eye(3), -np.eye(3), starts))
    found = []; converged = 0
    for start in starts:
        guide = np.eye(3)[np.argmin(abs(start))]
        one = np.cross(start, guide); one /= np.linalg.norm(one)
        frame = np.stack((one, np.cross(start, one)), axis=-1)
        def evaluate(u, full=False):
            raw = start+np.einsum('ia,a->i',frame,u); length = np.linalg.norm(raw); n = raw/length
            values, tangents = _values_tangents(lmax, n)
            gradient = np.einsum('m,mi->i', coeff, tangents[0])
            derivative = (frame-n[:, None]*np.einsum('i,ia->a',n,frame)[None, :])/length
            return (n, float(np.sum(values[0]*coeff)), gradient) if full else np.einsum('ia,i->a',derivative,gradient)
        result = root(evaluate, np.zeros(2), method='hybr', options={'xtol':1e-10, 'maxfev':100})
        n, value, gradient = evaluate(result.x, True)
        error = float(np.linalg.norm(gradient))
        if error > tolerance or np.linalg.norm(result.x) > 20:
            continue
        converged += 1
        if any(np.linalg.norm(n-item['direction']) < 2e-5 for item in found):
            continue
        # Independent local value comparisons classify maxima/minima/saddles.
        guide = np.eye(3)[np.argmin(abs(n))]
        a = np.cross(n, guide); a /= np.linalg.norm(a); b = np.cross(n, a)
        angles = np.arange(12)*np.pi/6
        ring = np.cos(2e-4)*n+np.sin(2e-4)*(np.cos(angles)[:, None]*a+np.sin(angles)[:, None]*b)
        delta = np.einsum('pm,m->p',_values_tangents(lmax, ring)[0],coeff)-value
        kind = 'maximum' if np.max(delta) < -1e-12 else 'minimum' if np.min(delta) > 1e-12 else 'saddle_or_unresolved'
        found.append(dict(direction=n, value=value*amplitude, kind=kind,
                          normalized_gradient=error))
    found.sort(key=lambda item:item['value'])
    return found, converged


def measure_akv(surface, geometry, *, lmax=16, ntheta=48, nphi=None,
                orientation=(0., 0., 1.), gap_tolerance=1e-6,
                gauss_bonnet_tolerance=1e-5, eigen_tolerance=1e-9,
                critical_seeds=98, return_fields=False):
    """Measure one Cook--Whiting AKV, returning a JSON-safe qualification.

    ``surface`` is an accepted FastFlow trial plus ``center``. This function
    cannot establish that a supplied surface is a horizon: the caller must
    bind it to a successful finder receipt.  Angular/grid comparisons are
    also caller responsibilities.  Failed geometry or a degenerate lowest
    eigenmode returns ``qualified=False`` and no controller-ready charges.
    Optional arrays are returned as ``(report, fields)`` when requested.
    """
    settings = dict(lmax=int(lmax), ntheta=int(ntheta), nphi=int(nphi or 2*ntheta),
                    orientation=list(map(float, orientation)), gap_tolerance=float(gap_tolerance),
                    gauss_bonnet_tolerance=float(gauss_bonnet_tolerance),
                    eigen_tolerance=float(eigen_tolerance), critical_seeds=int(critical_seeds))
    report = dict(qualified=False, reasons=[], method='Cook-Whiting curvature-weighted, divergence-free, full-m',
                  settings=settings, normalization='A/[2*pi*(max(z)-min(z))]; potential-averaged orbit period 2*pi',
                  scope='One represented surface and quadrature. Requires independent angular/grid comparisons; embedded axis is not an invariant spin three-vector.')
    fields = {}
    try:
        if lmax < 2 or ntheta < lmax+3 or settings['nphi'] < 2*lmax+3 or critical_seeds < 14:
            raise ValueError('insufficient harmonic/quadrature or critical-point search sizes')
        if any(not np.isfinite(v) or v <= 0 for v in
               (gap_tolerance,gauss_bonnet_tolerance,eigen_tolerance)):
            raise ValueError('finite positive qualification tolerances required')
        axis = np.asarray(orientation, dtype=float)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0:
            raise ValueError('finite nonzero orientation reference required')
        axis /= np.linalg.norm(axis)
        mu, qw = leggauss(ntheta)
        theta, phi = np.meshgrid(np.arccos(mu), np.arange(settings['nphi'])*2*np.pi/settings['nphi'], indexing='ij')
        theta, phi = theta.ravel(), phi.ravel()
        weights = np.repeat(qw, settings['nphi'])*2*np.pi/settings['nphi']
        g = surface_geometry(surface, geometry, theta, phi, weights)
        da, R, iq = g['weights'], g['curvature'], g['inverse']
        report.update(area=g['area'], curvature_min=float(np.min(R)), curvature_max=float(np.max(R)),
                      gauss_bonnet=float(np.sum(da*R)),
                      gauss_bonnet_relative_error=float(abs(np.sum(da*R)/(8*np.pi)-1)))
        if np.min(R) <= 0:
            raise ValueError('nonpositive sampled intrinsic curvature: positive-weight CW problem not qualified')
        if report['gauss_bonnet_relative_error'] > gauss_bonnet_tolerance:
            report['reasons'].append('Gauss-Bonnet quadrature/geometry check failed')
        Y, dY, ddY = harmonic_jets(lmax, theta, phi)
        Y, dY, ddY = Y[:, 1:], dY[:, 1:], ddY[:, 1:]
        H = ddY-np.einsum('pcab,pmc->pmab', g['connection'], dY)
        lap = np.einsum('pab,pmab->pm', iq, H)
        H -= .5*lap[..., None, None]*g['metric'][:, None, :, :]
        frame = np.linalg.cholesky(iq)
        orthH = np.einsum('pai,pmab,pbj->pmij', frame, H, frame)
        orthG = np.einsum('pma,pai->pmi', dY, frame)
        A = np.zeros((Y.shape[1], Y.shape[1])); B = np.zeros_like(A)
        for i in range(2):
            V = orthG[..., i]*np.sqrt(da*R)[:, None]
            gram = dsyrk(1., np.asfortranarray(V), trans=1, lower=0)
            B += np.triu(gram)+np.triu(gram,1).T
            for j in range(2):
                V = orthH[..., i, j]*np.sqrt(2*da)[:, None]
                gram = dsyrk(1., np.asfortranarray(V), trans=1, lower=0)
                A += np.triu(gram)+np.triu(gram,1).T
        A, B = .5*(A+A.T), .5*(B+B.T)
        B_cholesky = np.linalg.cholesky(B)
        B_low = float(eigh(B,eigvals_only=True,subset_by_index=(0,0))[0])
        B_high = float(eigh(B,eigvals_only=True,subset_by_index=(len(B)-1,len(B)-1))[0])
        eigenvalues, vectors = eigh(A, B, subset_by_index=(0, min(5, len(A)-1)), driver='gvx')
        coeff = vectors[:, 0]
        Ac, Bc = np.einsum('ij,j->i',A,coeff), np.einsum('ij,j->i',B,coeff)
        eigres = np.linalg.norm(Ac-eigenvalues[0]*Bc)/(np.linalg.norm(A, ord=np.inf)*np.linalg.norm(coeff)+abs(eigenvalues[0])*np.linalg.norm(Bc))
        dual_residual = np.linalg.norm(solve_triangular(B_cholesky,Ac-eigenvalues[0]*Bc,lower=True))/np.sqrt(np.sum(coeff*Bc))
        gap = eigenvalues[1]-eigenvalues[0]
        report.update(eigenvalues=eigenvalues.tolist(), cook_whiting_theta=float(-eigenvalues[0]),
                      eigen_residual=float(eigres), eigen_gap=float(gap),
                      eigen_B_dual_residual=float(dual_residual),
                      relative_eigen_gap=float(gap/max(abs(eigenvalues[0]), 1e-15)),
                      B_positive_definite=True,B_eigenvalue_min=B_low,
                      B_eigenvalue_max=B_high,B_condition_number=B_high/B_low)
        fields.update(geometry=g, A=A, B=B, theta=theta, phi=phi,
                      harmonic_gradient=dY, harmonic_values=Y)
        if eigenvalues[0] < -eigen_tolerance or eigres > eigen_tolerance or dual_residual > eigen_tolerance:
            report['reasons'].append('generalized eigenproblem residual/positivity failed')
        if gap <= max(gap_tolerance, .001*abs(eigenvalues[0])):
            report['reasons'].append('lowest AKV mode is unresolved or degenerate')
            return (report, fields) if return_fields else report
        full = np.r_[0., coeff]
        critical, converged = _critical_points(full, lmax, critical_seeds)
        report['critical_point_search'] = dict(seeds=critical_seeds, converged_starts=converged,
            found=len(critical), qualification='finite multistart search, not an exhaustive topology proof',
            points=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in item.items()} for item in critical])
        if len(critical) != 2 or [p['kind'] for p in critical] != ['minimum', 'maximum']:
            report['reasons'].append('two resolved extrema and no additional critical point required')
            return (report, fields) if return_fields else report
        directions = np.array([item['direction'] for item in critical])
        radii = np.einsum('pm,m->p',_values_tangents(len(surface['a0'])-1, directions)[0],native_surface_coefficients(surface))
        points = np.asarray(surface['center'])+radii[:, None]*directions
        pole = points[1]-points[0]; pole /= np.linalg.norm(pole)
        orient = float(pole@axis)
        if abs(orient) < 1e-8:
            report['reasons'].append('pole orientation is ambiguous relative to supplied axis')
            return (report, fields) if return_fields else report
        span = critical[1]['value']-critical[0]['value']
        factor = np.copysign(g['area']/(2*np.pi*span), orient)
        coeff *= factor
        if orient < 0:
            pole = -pole; points = points[::-1]; directions = directions[::-1]
        dpotential = np.einsum('pma,m->pa', dY, coeff)
        xi = np.stack((dpotential[:, 1], -dpotential[:, 0]), axis=-1)/np.sqrt(g['determinant'])[:, None]
        vector = np.einsum('pia,pa->pi', g['tangents'], xi)
        covflux = np.einsum('pij,pj->pi', g['K_cov'], g['normal'])
        # The trace term vanishes because xi is tangent; retaining it here
        # also verifies this rather than assuming the local K is zero.
        trace = np.einsum('pij,pij->p', np.linalg.inv(g['gamma']), g['K_cov'])
        covflux -= trace[:, None]*g['covnormal']
        spin = float(np.sum(da*np.einsum('pi,pi->p', covflux, vector))/(8*np.pi))
        mass = float(np.sqrt(g['area']/(16*np.pi)+4*np.pi*spin**2/g['area']))
        tangency = np.einsum('pi,pi->p', g['covnormal'], vector)
        report.update(normalization_factor=float(factor), coefficients=np.r_[0., coeff].tolist(),
                      normalized_potential_range=float(abs(factor)*span), pole_axis=pole.tolist(),
                      poles=dict(minimum=points[0].tolist(), maximum=points[1].tolist()),
                      signed_spin=spin, christodoulou_mass=mass, dimensionless_spin=spin/mass**2,
                      embedding_spin_vector=(spin*pole).tolist(),
                      maximum_tangency_error=float(np.max(abs(tangency))),
                      divergence='identically zero: sqrt(q)*xi^A=(partial_phi z,-partial_theta z)')
        report['qualified'] = not report['reasons']
        fields.update(potential=np.einsum('pm,m->p',Y,coeff), potential_gradient=dpotential, vector=vector,
                      coordinate_vector=xi, coefficients=np.r_[0., coeff])
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        report['reasons'].append(str(error))
    return (report, fields) if return_fields else report
