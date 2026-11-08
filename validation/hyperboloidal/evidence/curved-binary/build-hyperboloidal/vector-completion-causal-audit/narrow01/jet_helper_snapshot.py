#!/usr/bin/env python3
"""Local asymptotic control only; does not modify or solve the binary problem.

Checks the unknown-dependent first bounded vector completion and measures
the remaining native nonlogarithmic 1/r source after the known log terms.
Every vector/tensor derivative below is Cartesian, derivative indices last.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from hyperboloidal_curved_verify import longitudinal_from_jets, metric_geometry_from_jets
from hyperboloidal_grid import _real_harmonics
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
from hyperboloidal_puncture_log import puncture_log_jets


def radial_vector_jets(x, P, f, fp, fpp):
    """Exact jets of f(r)[P+n(P.n)] for arbitrary supplied radial jets."""
    r = np.linalg.norm(x, axis=-1)
    n, s, eye = x/r[:, None], x@P, np.eye(3)
    B = P+x*s[:, None]/r[:, None]**2
    dB = np.empty((len(x), 3, 3))
    ddB = np.empty((len(x), 3, 3, 3))
    for i in range(3):
        for j in range(3):
            dB[:, i, j] = (eye[i, j]*s+x[:, i]*P[j])/r**2-2*x[:, i]*s*x[:, j]/r**4
            for k in range(3):
                ddB[:, i, j, k] = (eye[i, j]*P[k]+eye[i, k]*P[j])/r**2
                ddB[:, i, j, k] -= 2*(eye[i, j]*s*x[:, k]+eye[i, k]*s*x[:, j]
                    +x[:, i]*P[j]*x[:, k]+x[:, i]*P[k]*x[:, j]+x[:, i]*s*eye[j, k])/r**4
                ddB[:, i, j, k] += 8*x[:, i]*s*x[:, j]*x[:, k]/r**6
    df = fp[:, None]*n
    ddf = fpp[:, None, None]*n[:, :, None]*n[:, None, :]
    ddf += (fp/r)[:, None, None]*(eye-n[:, :, None]*n[:, None, :])
    return (f[:, None]*B,
            df[:, None, :]*B[:, :, None]+f[:, None, None]*dB,
            ddf[:, None, :, :]*B[:, :, None, None]
            +df[:, None, :, None]*dB[:, :, None, :]
            +df[:, None, None, :]*dB[:, :, :, None]+f[:, None, None, None]*ddB)


def by_divergence(x, P, h, dh, inverse, Gamma):
    """Projected upper-first BY divergence, avoiding cancellation with spin M."""
    r = np.linalg.norm(x, axis=-1)
    n, eye = x/r[:, None], np.eye(3)
    pn = n@P
    dn = (eye-n[:, :, None]*n[:, None, :])/r[:, None, None]
    dpn = np.einsum('i,nij->nj', P, dn)
    B = P[None, :, None]*n[:, None, :]+n[:, :, None]*P[None, None, :]
    B -= (eye-n[:, :, None]*n[:, None, :])*pn[:, None, None]
    dB = P[None, :, None, None]*dn[:, None, :, :]+dn[:, :, None, :]*P[None, None, :, None]
    dB += (dn[:, :, None, :]*n[:, None, :, None]+n[:, :, None, None]*dn[:, None, :, :])*pn[:, None, None, None]
    dB -= (eye-n[:, :, None]*n[:, None, :])[..., None]*dpn[:, None, None, :]
    T = 1.5*B/r[:, None, None]**2
    dT = 1.5*dB/r[:, None, None, None]**2-3*B[..., None]*n[:, None, None, :]/r[:, None, None, None]**3
    tr = np.einsum('nij,nij->n', h, T)
    dtr = np.einsum('nijk,nij->nk', dh, T)+np.einsum('nij,nijk->nk', h, dT)
    dinverse = -np.einsum('nia,nabk,nbj->nijk', inverse, dh, inverse)
    A = T-inverse*tr[:, None, None]/3
    dA = dT-(dinverse*tr[:, None, None, None]+inverse[..., None]*dtr[:, None, None, :])/3
    return np.einsum('nijj->ni', dA)+np.einsum('nijk,nkj->ni', Gamma, A)+np.einsum('njjk,nik->ni', Gamma, A)


def leading_metric(x, a):
    r, eye = np.linalg.norm(x, axis=-1), np.eye(3)
    h = eye+a*x[:, :, None]*x[:, None, :]/r[:, None, None]
    dh = np.empty((len(x), 3, 3, 3)); ddh = np.empty((len(x), 3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                dh[:, i, j, k] = a*((eye[i, k]*x[:, j]+eye[j, k]*x[:, i])/r-x[:, i]*x[:, j]*x[:, k]/r**3)
                for l in range(3):
                    ddh[:, i, j, k, l] = a*((eye[i, k]*eye[j, l]+eye[j, k]*eye[i, l])/r
                        -((eye[i, k]*x[:, j]+eye[j, k]*x[:, i])*x[:, l]
                          +(eye[i, l]*x[:, j]+eye[j, l]*x[:, i])*x[:, k]
                          +x[:, i]*x[:, j]*eye[k, l])/r**3+3*x[:, i]*x[:, j]*x[:, k]*x[:, l]/r**5)
    return h, dh, ddh


def second_metric(x, a, b, d, axis):
    """Liu/QI expansion through r^2; both second-order terms are quadratic."""
    h, dh, ddh = leading_metric(x, a)
    eye = np.eye(3)
    C = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    z = np.einsum('ij,nj->ni', C, x)
    h += b*x[:, :, None]*x[:, None, :]+d*z[:, :, None]*z[:, None, :]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                dh[:, i, j, k] += b*(eye[i, k]*x[:, j]+eye[j, k]*x[:, i])+d*(C[i,k]*z[:,j]+C[j,k]*z[:,i])
                for l in range(3):
                    ddh[:, i, j, k, l] += b*(eye[i,k]*eye[j,l]+eye[i,l]*eye[j,k])+d*(C[i,k]*C[j,l]+C[i,l]*C[j,k])
    return h, dh, ddh


def second_metric_by_source(n, P, b, d, axis):
    """Exact coefficient of 1/r in the BY divergence linear in h2."""
    pn, mu, ps = np.einsum('ni,i->n',n,P), np.einsum('ni,i->n',n,axis), np.dot(P,axis)
    return b/2*(P+5*n*pn[:,None])+d*(5*(1-mu**2)[:,None]*P+n*pn[:,None]
        +.5*mu[:,None]*axis*pn[:,None]+1.5*mu[:,None]*n*ps-3*axis*ps)


def audit(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    mu, weight = np.polynomial.legendre.leggauss(12)
    angle = 2*np.pi*np.arange(25)/25
    mu, angle = np.meshgrid(mu, angle, indexing='ij')
    mu, angle = mu.ravel(), angle.ravel()
    # Polar axis is the prolate x axis, so m labels diagnose that basis.
    n = np.column_stack((mu, np.sqrt(1-mu**2)*np.cos(angle), np.sqrt(1-mu**2)*np.sin(angle)))
    weight = np.repeat(weight, 25)*(2*np.pi/25)
    modes, harmonics, _, _ = _real_harmonics(8, np.arccos(mu), angle)
    a, c = 2.3, np.array([.2, -.3, .1])
    homogeneous = []
    for rho in (1e-3, 1e-4, 1e-5):
        x = rho*n
        h, dh, ddh = leading_metric(x, a)
        constant = np.broadcast_to(c, x.shape).copy()
        zero1, zero2 = np.zeros((len(x),3,3)), np.zeros((len(x),3,3,3))
        defect = longitudinal_from_jets(h, dh, ddh, constant, zero1, zero2)['div_L']
        fix = radial_vector_jets(x, c, np.full(len(x), -a*rho/2), np.full(len(x), -a/2), np.zeros(len(x)))
        complete = longitudinal_from_jets(h, dh, ddh, constant+fix[0], fix[1], fix[2])['div_L']
        expected = 8*a/3*(c-n*(n@c)[:, None])
        homogeneous.append(dict(rho=rho, raw_scaled_error=float(np.max(abs(rho*defect-expected))),
            completed_scaled_defect=float(np.max(abs(rho*complete))),
            completed_unscaled_defect=float(np.max(abs(complete)))))
    provider = HiSpIDHyperboloidalFreeData(scalar_seed='sum', background_vector='core-zero')
    puncture = provider.punctures[0]
    a, P = puncture['liu_metric_linear'], puncture['orbital_momentum_compact']
    center, scale = puncture['center'], provider.log_scale
    hole = provider.holes[0]
    spin_length = np.linalg.norm(hole.spin)/hole.mass
    c_liu = hole.liu_coefficient
    rminus = spin_length**2/(4*c_liu)
    b = -rminus*(2*c_liu-rminus)/(c_liu**4*provider.k**2)
    d = spin_length**2/(c_liu**4*provider.k**2)
    axis = np.asarray(hole.spin)/np.linalg.norm(hole.spin)
    radii = np.array([2e-5, 1e-5, 5e-6, 2.5e-6])
    remaining, raw, leading_only, second_order, geometry_errors, by_errors = [], [], [], [], [], []
    for rho in radii:
        x = rho*n
        free = provider.isolated(center+x, 0)
        divBY = by_divergence(x, P, free['h'], free['dh'], free['hinv'], free['Gamma'])
        log = puncture_log_jets(center+x, (puncture,), log_scale=scale)
        residual = divBY+longitudinal_from_jets(free['h'], free['dh'], free['ddh'], log['W0'], log['dW0'], log['ddW0'])['div_L']
        f = 3*a*a/32*rho*np.log(rho/scale)
        fp = 3*a*a/32*(np.log(rho/scale)+1)
        fpp = 3*a*a/(32*rho)
        W1 = radial_vector_jets(x, P, np.full(len(x),f), np.full(len(x),fp), np.full(len(x),fpp))
        after = residual+longitudinal_from_jets(free['h'], free['dh'], free['ddh'], *W1)['div_L']
        raw.append(rho*residual); remaining.append(rho*after)
        full_native = provider.sample(center+x)
        by_errors.append(float(np.max(abs(divBY-(full_native['divM']-free['divM'])))/np.max(abs(divBY))))
        for label, jets in ((leading_only, leading_metric(x,a)), (second_order, second_metric(x,a,b,d,axis))):
            h, dh, ddh = jets
            geo = metric_geometry_from_jets(*jets)
            value = by_divergence(x,P,h,dh,geo['inverse'],geo['Gamma'])
            value += longitudinal_from_jets(*jets,log['W0'],log['dW0'],log['ddW0'])['div_L']
            value += longitudinal_from_jets(*jets,*W1)['div_L']
            label.append(rho*value)
        h2 = second_metric(x,a,b,d,axis)
        geometry_errors.append([float(np.max(abs(free[key]-value))) for key,value in zip(('h','dh','ddh'),h2)])
    raw, remaining = np.array(raw), np.array(remaining)
    # Extrapolation is a diagnostic, not an assumed exact source formula.
    design = np.column_stack((np.ones(len(radii)), radii*np.log(radii/scale), radii))
    source = np.linalg.lstsq(design, remaining.reshape(len(radii), -1), rcond=None)[0][0].reshape(n.shape)
    analytic_source = a*a/32*(-3*P+21*n*np.einsum('ni,i->n',n,P)[:,None])
    analytic_source += second_metric_by_source(n,P,b,d,axis)
    coefficients = np.einsum('n,nm,ni->mi', weight, harmonics, source)
    power = np.sum(coefficients**2, axis=1)
    ell_power = [float(sum(power[j] for j,(ell,m) in enumerate(modes) if ell==l)) for l in range(9)]
    m_power = [float(sum(power[j] for j,(ell,m) in enumerate(modes) if abs(m)==l)) for l in range(9)]
    reconstruction = np.einsum('nm,mi->ni', harmonics,coefficients)
    report = dict(status='local-asymptotic-control-only; no binary solve or accuracy qualification',
        homogeneous_completion=homogeneous,
        native_puncture=dict(a=float(a), b=float(b), d=float(d), P=P.tolist(), log_scale=scale), radii=radii.tolist(),
        native_vs_independent_BY_relative_error=by_errors,
        native_metric_minus_second_expansion_jets_linf=geometry_errors,
        residual_r_times_norm_before_W1=[float(np.max(np.linalg.norm(v,axis=-1))) for v in raw],
        residual_r_times_norm_after_W1=[float(np.max(np.linalg.norm(v,axis=-1))) for v in remaining],
        successive_after_W1_differences=[float(np.max(abs(remaining[i+1]-remaining[i]))) for i in range(len(radii)-1)],
        extrapolated_nonlog_source_max=float(np.max(np.linalg.norm(source,axis=-1))),
        analytic_nonlog_source_max=float(np.max(np.linalg.norm(analytic_source,axis=-1))),
        extrapolated_vs_analytic_nonlog_source_relative_linf=float(np.max(abs(source-analytic_source))/np.max(abs(analytic_source))),
        leading_metric_after_W1_r_norm=[float(np.max(np.linalg.norm(v,axis=-1))) for v in leading_only],
        second_metric_after_W1_r_norm=[float(np.max(np.linalg.norm(v,axis=-1))) for v in second_order],
        native_minus_second_metric_r_residual_linf=[float(np.max(abs(v-w))) for v,w in zip(remaining,second_order)],
        extrapolated_source_ell_power=ell_power, extrapolated_source_abs_m_power=m_power,
        angular_reconstruction_relative_linf=float(np.max(abs(source-reconstruction))/np.max(abs(source))),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), ROOT/'python/hyperboloidal_hispid.py', ROOT/'python/hyperboloidal_curved_verify.py')})
    np.savez_compressed(output/'profiles.npz', radii=radii, directions=n, weight=weight,
        before_W1=raw, after_W1=remaining, leading_metric_after_W1=leading_only,second_metric_after_W1=second_order,
        nonlog_source=source, analytic_nonlog_source=analytic_source, harmonic_coefficients=coefficients, modes=modes)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    audit(parser.parse_args().output)
