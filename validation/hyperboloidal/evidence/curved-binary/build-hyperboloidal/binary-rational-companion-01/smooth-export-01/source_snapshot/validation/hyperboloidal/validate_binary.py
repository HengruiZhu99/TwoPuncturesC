"""Report independent off-grid binary diagnostics; does not declare acceptance.

Example (from repository root):
 PYTHONPATH=python python validation/hyperboloidal/validate_binary.py \
   --archive RUN/solution.npz --output NEW_VALIDATION_DIRECTORY
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.legendre import leggauss

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from hyperboloidal_verify import real_harmonic_values_and_tangents


def directions(count=12):
    """Deterministic off-grid directions, including all azimuthal sectors."""
    index = np.arange(count)+.37
    z = 1-2*index/count
    angle = np.pi*(3-np.sqrt(5))*index
    return np.stack((np.sqrt(1-z*z)*np.cos(angle), np.sqrt(1-z*z)*np.sin(angle), z), axis=-1)


def physical_points(sampler):
    n = directions(6)
    regions = []
    for index, puncture in enumerate(sampler.free_data.punctures):
        center = puncture['center']
        for name, radius in (('inner', .002), ('pre-vector-cutoff', .004),
                             ('vector-cutoff-inner', .006), ('near-horizon', .0083),
                             ('vector-cutoff-outer', .010), ('post-vector-cutoff', .0125),
                             ('companion-cutoff-inner', .017), ('companion-cutoff-middle', .025),
                             ('companion-cutoff-outer', .035), ('post-companion-cutoff', .041),
                             ('outer', .06)):
            regions.append((f'puncture-{index}-{name}', center+radius*n[:3]))
        window = tuple(getattr(sampler.free_data, 'log_window', (.005, .012)))
        if window != (.005, .012):
            a, b = window
            post = (b+min(1.05*b, 1-np.linalg.norm(center)))/2
            for name, radius in zip(('before', 'inner', 'middle', 'outer', 'after'),
                                    (.9*a, a+.2*(b-a), (a+b)/2, b-.1*(b-a), post)):
                regions.append((f'puncture-{index}-active-vector-cutoff-{name}', center+radius*n[:3]))
    ref = sampler.free_data.reference
    regions += [('central-volume', np.array([[0., .031, .017], [.071, -.043, .027], [-.093, .061, -.034]])),
                ('overlap-core-auto', .429*n[:3]), ('overlap-shell-auto', .481*n[3:]),
                ('metric-cutoff', np.array([.517, .563, .613])[:, None]*n[:3]),
                ('Omega-transition', np.array([ref.r0+.009, (ref.r0+ref.r_omega)/2, ref.r_omega+.009])[:, None]*n[3:]),
                ('slicing-transition', np.array([.837, .913, .957])[:, None]*n[:3]),
                ('scri-collar', np.array([.979, .989, .995])[:, None]*n[3:])]
    points = np.concatenate([x for _, x in regions])
    labels = np.concatenate([np.repeat(name, len(x)) for name, x in regions])
    return points, labels


def _maximum(values):
    return float(np.max(np.abs(values)))


def angular_diagnostics(sampler):
    lmax = max(10, 2*sampler.exterior.lmax)
    mu, weight = leggauss(2*lmax+5)
    azimuth = 2*np.pi*(np.arange(4*lmax+9)+.23)/(4*lmax+9)
    zz, aa = np.meshgrid(mu, azimuth, indexing='ij')
    n = np.stack((np.sqrt(1-zz*zz)*np.cos(aa), np.sqrt(1-zz*zz)*np.sin(aa), zz), axis=-1).reshape(-1, 3)
    weights = np.repeat(weight*2*np.pi/len(azimuth), len(azimuth))
    y, _ = real_harmonic_values_and_tangents(lmax, n)
    radii = np.array([.31, .447, .757, .985, 1.])
    samples = [sampler.conformal(radius*n) for radius in radii]
    scalar = np.stack([s['raw_scalar'] if r >= .97 else s['phi'] for r, s in zip(radii, samples)])
    W = np.stack([s['W'] for s in samples])
    q = np.stack([np.einsum('ni,nij,nj->n', n, s['Ahat'], n) for s in samples])
    coeff = np.einsum('ra,am,a->rm', scalar, y, weights)
    vector_coeff = np.einsum('rai,am,a->rmi', W, y, weights)
    qcoeff = np.einsum('ra,am,a->rm', q, y, weights)
    power = np.array([[np.sum(c[l*l:(l+1)**2]**2) for l in range(lmax+1)] for c in coeff])
    vpower = np.array([[np.sum(c[l*l:(l+1)**2]**2) for l in range(lmax+1)] for c in vector_coeff])
    qpower = np.array([[np.sum(c[l*l:(l+1)**2]**2) for l in range(lmax+1)] for c in qcoeff])
    report = dict(lmax=lmax, radii=radii.tolist(),
                  scalar_quantity=['phi', 'phi', 'phi', 'outer_w', 'outer_w'],
                  scalar_power_by_l=power.tolist(), vector_power_by_l=vpower.tolist(),
                  radial_Ahat_power_by_l=qpower.tolist(),
                  solved_shell_lmax=sampler.exterior.lmax,
                  phi_or_w_relative_power_above_solved_lmax=(np.sum(power[:, sampler.exterior.lmax+1:], axis=-1)/np.maximum(np.sum(power, axis=-1), 1e-300)).tolist(),
                  note='Angular projection is a diagnostic only; no averaging enters the fields or constraints.')
    arrays = dict(angular_radii=radii, angular_scalar_coefficients=coeff,
                  angular_W_coefficients=vector_coeff, angular_radial_Ahat_coefficients=qcoeff)
    return report, arrays


def scri_diagnostics(sampler):
    n = directions(37)
    # The normalized mathematical points are exactly the surface; protect
    # against a final norm ulp so a radial provider never sees r>1.
    n /= np.linalg.norm(n, axis=-1)[:, None]
    s = sampler.conformal(n, patch='shell')
    robin = np.sum(n*s['raw_scalar_gradient'], axis=-1)+3*s['raw_scalar']
    h, hi = s['h'], np.linalg.inv(s['h'])
    phi, phi_g = s['phi'], s['grad_phi']
    gamma = phi[:, None, None]**4*h
    gi = hi/phi[:, None, None]**4
    dg = phi[:, None, None, None]**4*(s['dh']+4*h[..., None]*phi_g[:, None, None, :]/phi[:, None, None, None])
    G = np.zeros((len(n), 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                G[:, i, j, k] = .5*np.einsum('na,na->n', gi[:, i], dg[:, :, k, j]+dg[:, :, j, k]-dg[:, j, k, :])
    norm2 = np.einsum('nij,ni,nj->n', gi, s['domega'], s['domega'])
    normal_cov = s['domega']/np.sqrt(norm2)[:, None]
    normal_up = np.einsum('nij,nj->ni', gi, normal_cov)
    projector = np.eye(3)-normal_cov[:, :, None]*normal_up[:, None, :]
    Hess = s['hess_omega']-np.einsum('nkij,nk->nij', G, s['domega'])
    projected = np.einsum('nia,njb,nab->nij', projector, projector, Hess)
    qcov = gamma-normal_cov[:, :, None]*normal_cov[:, None, :]
    qup = gi-normal_up[:, :, None]*normal_up[:, None, :]
    shear = projected-.5*qcov*np.einsum('nij,nij->n', qup, projected)[:, None, None]
    report = dict(outer_robin_linf=_maximum(robin), phi_minus_one_linf=_maximum(phi-1),
                  phi_gradient_linf=_maximum(phi_g), phi_hessian_linf=_maximum(s['hess_phi']),
                  null_normal_linf=_maximum(norm2-s['K']**2/9),
                  leading_umbilic_shear_linf=_maximum(shear),
                  Ahat_trace_linf=_maximum(np.einsum('nij,nij->n', h, s['Ahat'])),
                  Ahat_linf=_maximum(s['Ahat']), W_linf=_maximum(s['W']),
                  outer_w_min=float(np.min(s['raw_scalar'])), outer_w_max=float(np.max(s['raw_scalar'])),
                  note='Actual solved angular data. Production tensor-pole/clock/D compatibility is a separate audit; no Bondi-mass formula is assumed here.')
    return report, dict(scri_points=n, scri_robin=robin, scri_w=s['raw_scalar'], scri_Ahat=s['Ahat'])


def overlap_diagnostics(sampler):
    n = directions(16)
    radii = np.array([.411, .447, .489])
    x = (radii[:, None, None]*n[None]).reshape(-1, 3)
    normal = np.tile(n, (len(radii), 1))
    core, shell = (sampler.conformal(x, patch=patch) for patch in ('core', 'shell'))
    difference = {key: core[key]-shell[key] for key in ('phi', 'W', 'grad_phi', 'grad_W', 'Ahat')}
    dp = np.sum(difference['grad_phi']*normal, axis=-1)
    dw = np.einsum('nij,nj->ni', difference['grad_W'], normal)
    report = {key+'_linf': _maximum(value) for key, value in difference.items()}
    report.update(normal_phi_derivative_linf=_maximum(dp), normal_W_derivative_linf=_maximum(dw),
                  radii=radii.tolist(), note='Both patches sampled at identical independent overlap points; no blending.')
    arrays = dict(overlap_points=x, overlap_normal_phi_derivative_difference=dp,
                  overlap_normal_W_derivative_difference=dw)
    arrays.update({'overlap_'+k+'_difference': v for k, v in difference.items()})
    return report, arrays


def puncture_diagnostics(sampler):
    n = directions(5)
    radii = np.geomspace(2e-3, 1e-5, 9)
    report, arrays = [], {}
    for index, puncture in enumerate(sampler.free_data.punctures):
        points = puncture['center']+(radii[:, None, None]*n[None]).reshape(-1, 3)
        s = sampler.conformal(points, patch='core')
        u = s['u'].reshape(len(radii), len(n))
        du = s['grad_u'].reshape(len(radii), len(n), 3)
        normal_du = np.einsum('rni,ni->rn', du, n)
        phi = s['phi'].reshape(len(radii), len(n))
        # This finite-range fit is a negative-control diagnostic, not proof
        # of exact asymptotic absence. Its columns admit bounded cusp/log terms.
        scaled = radii/radii[0]
        design = np.stack((1/scaled, np.ones_like(scaled), scaled, scaled*np.log(scaled)), axis=-1)
        fit = np.linalg.lstsq(design, u, rcond=None)[0]
        inverse_radius_coefficient = fit[0]*radii[0]
        report.append(dict(puncture=index, radii=radii.tolist(),
            max_abs_u_by_radius=np.max(np.abs(u), axis=-1).tolist(),
            max_abs_r_u_by_radius=np.max(np.abs(radii[:, None]*u), axis=-1).tolist(),
            max_abs_r2_normal_du_by_radius=np.max(np.abs(radii[:, None]**2*normal_du), axis=-1).tolist(),
            scalar_leading_coefficient_error_by_radius=np.max(np.abs(radii[:, None]*phi-puncture['phi_coefficient']), axis=-1).tolist(),
            fitted_unwanted_inverse_radius_coefficient_linf=_maximum(inverse_radius_coefficient),
            note='Bounded-correction and unwanted 1/r diagnostics, not a finite-radius acceptance proof; no Neumann condition is imposed.'))
        arrays.update({f'puncture_{index}_points': points, f'puncture_{index}_radii': radii,
                       f'puncture_{index}_u': u, f'puncture_{index}_normal_du': normal_du})
    return report, arrays


def inner_angular_alias_diagnostics(sampler):
    """Unprojected physical constraints on oversampled fixed prolate rings."""
    mmax = max(sampler.core.exponents)
    count = 4*mmax+25
    angles = 2*np.pi*(np.arange(count)+.173)/count
    radii = np.array([.007, .010, .025, .035])
    center = sampler.free_data.punctures[0]['center']
    directions_ring = np.stack((np.full(count, 1/np.sqrt(2)),
                                np.cos(angles)/np.sqrt(2), np.sin(angles)/np.sqrt(2)), axis=-1)
    points = (center+radii[:, None, None]*directions_ring).reshape(-1, 3)
    spacing = np.repeat(np.minimum(1., radii/.01)*2.5e-5, count)
    observed = [cartesian_adm_constraints(lambda x: sampler.physical(x, patch='core'), points, multiplier*spacing)
                for multiplier in (2., 1.)]
    H = observed[-1]['H'].reshape(len(radii), count)
    M = observed[-1]['M'].reshape(len(radii), count, 3)
    coeffH = np.fft.rfft(H, axis=1)/count
    coeffM = np.fft.rfft(M, axis=1)/count
    powerH, powerM = np.abs(coeffH)**2, np.sum(np.abs(coeffM)**2, axis=-1)
    for power in (powerH, powerM):
        power[:, 1:] *= 2
    fields = sampler.conformal(points, patch='core')
    correction = np.concatenate((fields['u'][:, None], fields['W_correction']), axis=-1).reshape(len(radii), count, 4)
    correction_coeff = np.fft.rfft(correction, axis=1)/count
    correction_tail = np.max(np.abs(correction_coeff[:, mmax+1:]), axis=(1, 2))
    dH = (observed[1]['H']-observed[0]['H']).reshape(len(radii), count)
    dM = (observed[1]['M']-observed[0]['M']).reshape(len(radii), count, 3)
    report = dict(puncture=0, radii=radii.tolist(), solved_mmax=mmax, observer_azimuth_points=count,
        H_power_by_abs_m=powerH.tolist(), M_covector_power_by_abs_m=powerM.tolist(),
        H_relative_power_above_solved_mmax=(np.sum(powerH[:, mmax+1:], axis=-1)/np.maximum(np.sum(powerH, axis=-1), 1e-300)).tolist(),
        M_relative_power_above_solved_mmax=(np.sum(powerM[:, mmax+1:], axis=-1)/np.maximum(np.sum(powerM, axis=-1), 1e-300)).tolist(),
        H_linf_by_radius=np.max(np.abs(H), axis=-1).tolist(),
        M_covector_linf_by_radius=np.max(np.abs(M), axis=(1, 2)).tolist(),
        H_observer_halving_difference_by_radius=np.max(np.abs(dH), axis=-1).tolist(),
        M_observer_halving_difference_by_radius=np.max(np.abs(dM), axis=(1, 2)).tolist(),
        correction_fourier_tail_linf_by_radius=correction_tail.tolist(),
        note='Physical constraints evaluated independently before Fourier projection. High-m constraint power with tiny correction tail diagnoses unresolved nonlinear/angular content; it alone does not prove aliasing is the only source.')
    return report, dict(inner_angular_points=points, inner_angular_radii=radii,
                        inner_angular_H=H, inner_angular_M=M,
                        inner_angular_H_observer_difference=dH, inner_angular_M_observer_difference=dM,
                        inner_angular_correction_coefficients=correction_coeff)


def validate(archive, output, config=None, steps=(2e-4, 1e-4, 5e-5, 2.5e-5), chunk_size=2048):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sampler = BinaryCTTSampler.from_archive(archive, config=config, chunk_size=chunk_size)
    points, labels = physical_points(sampler)
    profiles = dict(physical_points=points, physical_region_labels=labels, physical_steps=np.asarray(steps))
    nearest_puncture = np.min(np.stack([np.linalg.norm(points-p['center'], axis=-1)
                                        for p in sampler.free_data.punctures]), axis=0)
    local_length = np.minimum(nearest_puncture, 1-np.linalg.norm(points, axis=-1))
    local_scale = np.minimum(1., local_length/.01)
    if np.any(local_scale <= 0):
        raise ValueError('physical observer points must be strictly inside scri')
    profiles['physical_actual_steps'] = np.asarray(steps)[:, None]*local_scale[None]
    rows, results = [], []
    for step in steps:
        actual_step = step*local_scale
        result = cartesian_adm_constraints(sampler, points, actual_step)
        results.append(result)
        row = dict(step=float(step), H_linf=_maximum(result['H']), M_covector_linf=_maximum(result['M']),
                   M_norm_linf=_maximum(result['M_norm']), actual_step_min=float(actual_step.min()),
                   actual_step_max=float(actual_step.max()), regions={})
        for region in dict.fromkeys(labels):
            mask = labels == region
            row['regions'][region] = dict(H_linf=_maximum(result['H'][mask]),
                M_covector_linf=_maximum(result['M'][mask]), M_norm_linf=_maximum(result['M_norm'][mask]))
        rows.append(row)
        print(json.dumps(dict(physical_observer_step=row['step'], H_linf=row['H_linf'], M_norm_linf=row['M_norm_linf'])), flush=True)
    profiles.update(physical_H=np.stack([r['H'] for r in results]),
                    physical_M=np.stack([r['M'] for r in results]), physical_M_norm=np.stack([r['M_norm'] for r in results]))
    differences = []
    for index in range(1, len(results)):
        delta_H = results[index]['H']-results[index-1]['H']
        delta_M = results[index]['M']-results[index-1]['M']
        differences.append(dict(coarse_step=float(steps[index-1]), fine_step=float(steps[index]),
            H_difference_linf=_maximum(delta_H), M_difference_linf=_maximum(delta_M),
            regions={region: dict(H_difference_linf=_maximum(delta_H[labels == region]),
                                  M_difference_linf=_maximum(delta_M[labels == region])) for region in dict.fromkeys(labels)}))
    report = dict(status='diagnostics-only-no-acceptance-gates', archive=str(Path(archive).resolve()),
                  archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                  configuration=sampler.archive_config, physical_observer=rows,
                  observer_spacing='base_step*min(1, distance_to_nearest_puncture/.01, distance_to_scri/.01); four Cartesian FD4 steps at fixed points',
                  successive_observer_differences=differences,
                  interpretation='Residual magnitude and successive FD-step differences are separate. Neither a single small residual nor a small observer difference establishes resolution convergence.',
                  point_set='Shared legacy probes plus separate active-vector-cutoff probes when its configured window changes; legacy cutoff labels retain their original radii for comparison.')
    for name, function in (('overlap', overlap_diagnostics), ('punctures', puncture_diagnostics),
                           ('scri', scri_diagnostics), ('angular_content', angular_diagnostics),
                           ('inner_angular_content', inner_angular_alias_diagnostics)):
        report[name], arrays = function(sampler)
        profiles.update(arrays)
        print(json.dumps(dict(diagnostic_completed=name)), flush=True)
    report['elapsed_seconds'] = time.monotonic()-started
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), root/'python/hyperboloidal_binary_sampler.py', root/'python/hyperboloidal_curved_verify.py']
    report['observer_source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    np.savez_compressed(output/'profiles.npz', **profiles)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--configuration', type=Path)
    parser.add_argument('--steps', nargs='+', type=float, default=[2e-4, 1e-4, 5e-5, 2.5e-5])
    parser.add_argument('--chunk-size', type=int, default=2048)
    args = parser.parse_args()
    validate(args.archive, args.output, args.configuration, tuple(args.steps), args.chunk_size)
