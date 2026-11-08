"""Bounded actual-export Cartesian ADM crossing audit at every shell join.

Read-only: no elliptic solve, coefficient mutation, or production edit.
One-sided CTT selectors diagnose represented jet limits; only the separate
physical gamma/K Cartesian observer supplies independent constraints.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_curved_verify import cartesian_adm_constraints


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selector(sampler, points, field=None):
    field = sampler.conformal(points) if field is None else field
    free = sampler.free_data.sample(points)
    op = CurvedCTTOperator(operator_data(free))
    v = np.column_stack((field['phi'], field['W']))
    g = np.concatenate((field['grad_phi'][:, None], field['grad_W']), axis=1)
    h = np.concatenate((field['hess_phi'][:, None], field['hess_W']), axis=1)
    H, M = op.physical_constraints(op.residual(v, g, h), field['phi'])
    gi = free['hinv']*(field['omega']**2/field['phi']**4)[:, None, None]
    Mn = np.sqrt(np.maximum(0., np.einsum('nij,ni,nj->n', gi, M, M)))
    return H, M, Mn


def maxabs(a):
    return float(np.max(np.abs(a)))


def run(archive, output):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    sources = sorted((ROOT/'python').glob('hyperboloidal*.py'))
    sources += [Path(__file__).resolve()]
    before = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    sampler = BinaryCTTSampler.from_archive(archive)
    if sampler.blend_radii is None:
        raise ValueError('the final smooth export must declare its blend interval')
    sources += [ROOT/name for name in sampler.free_data.source_hashes]
    before.update({str(p.relative_to(ROOT)): digest(p) for p in sources})
    joins = np.asarray(sampler.exterior.radial_bounds[1:-1])
    generic = np.array([[1,2,3], [-2,1,3], [3,-2,1], [-1,-3,2], [2,3,-1], [-3,2,-1]], dtype=float)
    generic /= np.linalg.norm(generic, axis=1)[:, None]
    directions = np.concatenate((np.eye(3), -np.eye(3), generic))
    points = (joins[:, None, None]*directions[None]).reshape(-1, 3)
    normals = np.tile(directions, (len(joins), 1))
    steps = np.array([2e-4, 1e-4, 5e-5, 2.5e-5])
    epsilons = np.array([1e-8, 1e-10, 1e-12])
    Hs, Ms, Mns = [], [], []
    per_step = []
    for step in steps:
        # Auto path only, no patch bypass or join-avoidance step clipping.
        data = cartesian_adm_constraints(sampler.physical, points, step)
        H, M, Mn = data['H'].reshape(len(joins), -1), data['M'].reshape(len(joins), -1, 3), data['M_norm'].reshape(len(joins), -1)
        Hs.append(H); Ms.append(M); Mns.append(Mn)
        row = dict(step=float(step), H_linf=maxabs(H), M_norm_linf=maxabs(Mn), by_join=[])
        for j, radius in enumerate(joins):
            v = dict(radius=float(radius), H_linf=maxabs(H[j]), M_norm_linf=maxabs(Mn[j]), M_covector_linf=maxabs(M[j]))
            if len(Hs)>1:
                v.update(H_previous_step_difference_linf=maxabs(H[j]-Hs[-2][j]),
                         M_previous_step_difference_linf=maxabs(M[j]-Ms[-2][j]))
            row['by_join'].append(v)
        per_step.append(row)
        print(json.dumps(row), flush=True)
    Hs, Ms, Mns = map(np.asarray, (Hs, Ms, Mns))
    arrays = dict(joins=joins, directions=directions, points=points, steps=steps,
                  independent_H=Hs, independent_M=Ms, independent_M_norm=Mns,
                  epsilons=epsilons)
    limits = []
    for eps in epsilons:
        left_points, right_points = points-eps*normals, points+eps*normals
        left, right = sampler.conformal(left_points), sampler.conformal(right_points)
        checks = {}
        for value, grad, hess in [('phi','grad_phi','hess_phi'), ('W','grad_W','hess_W')]:
            dv = right[value]-left[value]-eps*np.einsum('n...i,ni->n...', left[grad]+right[grad], normals)
            dg = right[grad]-left[grad]-eps*np.einsum('n...ij,nj->n...i', left[hess]+right[hess], normals)
            dh = right[hess]-left[hess]
            checks[value+'_value_jump_after_smooth_drift'] = dv.reshape((len(joins),len(directions))+dv.shape[1:])
            checks[value+'_gradient_jump_after_smooth_drift'] = dg.reshape((len(joins),len(directions))+dg.shape[1:])
            checks[value+'_hessian_jump'] = dh.reshape((len(joins),len(directions))+dh.shape[1:])
        pl, pr = sampler.physical(left_points), sampler.physical(right_points)
        dgamma = pr['gamma']-pl['gamma']-eps*np.einsum('nijk,nk->nij', pl['dgamma']+pr['dgamma'], normals)
        checks['physical_gamma_jump_after_smooth_drift'] = dgamma.reshape(len(joins),len(directions),3,3)
        checks['physical_K_cov_raw_jump'] = (pr['K_cov']-pl['K_cov']).reshape(len(joins),len(directions),3,3)
        lh, lm, ln = selector(sampler, left_points, left)
        rh, rm, rn = selector(sampler, right_points, right)
        row = dict(epsilon=float(eps), by_join=[])
        for j, radius in enumerate(joins):
            v = dict(radius=float(radius), **{k+'_linf':maxabs(a[j]) for k,a in checks.items()})
            sl = slice(j*len(directions),(j+1)*len(directions))
            v['one_sided_selector'] = dict(left_H_linf=maxabs(lh[sl]), right_H_linf=maxabs(rh[sl]),
                H_jump_linf=maxabs(rh[sl]-lh[sl]), left_M_norm_linf=maxabs(ln[sl]), right_M_norm_linf=maxabs(rn[sl]),
                M_covector_jump_linf=maxabs(rm[sl]-lm[sl]))
            row['by_join'].append(v)
        for key,value in checks.items():
            arrays.setdefault(key,[]).append(value)
        arrays.setdefault('left_selector_H',[]).append(lh.reshape(len(joins),-1))
        arrays.setdefault('right_selector_H',[]).append(rh.reshape(len(joins),-1))
        arrays.setdefault('left_selector_M',[]).append(lm.reshape(len(joins),-1,3))
        arrays.setdefault('right_selector_M',[]).append(rm.reshape(len(joins),-1,3))
        limits.append(row)
    after = {name:digest(ROOT/name) for name in before}
    changes = {name:dict(before=before[name],after=after[name]) for name in before if before[name]!=after[name]}
    report = dict(status='bounded-join-crossing-diagnostic-not-global-C2-or-evolution-qualification',
        archive=str(archive.resolve()), archive_sha256=digest(archive),
        export_receipt_sha256=digest(archive.parent/'export-receipt.json'),
        configuration=sampler.archive_config, automatic_blend_radii=list(sampler.blend_radii),
        normalization='Raw physical H and sqrt(gamma^ij M_i M_j); no M0^2 scaling.',
        method='All internal shell joins; six Cartesian axes and six declared nonsymmetric directions; actual automatic sampler; Cartesian ADM FD4 crossing joins at four fixed spacings. No explicit-patch bypass or shell-margin clipping.',
        independent_steps=per_step, one_sided_limits=limits,
        one_sided_note='Selectors use the CTT operator only to characterize one-sided represented limits, not as independent physical evidence. Value and gradient limits subtract trapezoidal smooth radial drift; Hessian and K jumps are raw and retain O(epsilon) smooth drift.',
        qualification='Finite directions/steps only. Finite C2 mismatches and roundoff floors are recorded, not replaced by a generic C2 claim. Very small FD steps can amplify metric-value cancellation. Smooth export coefficients are unchanged; no solve or evolution was run.',
        source_sha256=before, source_changes_during_audit=changes,
        native_bridge_sha256=digest(sampler.free_data.library_path), elapsed_seconds=time.monotonic()-started)
    for name in before:
        destination=output/'source_snapshot'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,destination)
    np.savez_compressed(output/'profiles.npz', **{k:np.asarray(v) for k,v in arrays.items()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if changes:
        raise RuntimeError('Sources changed during audit; inspect saved receipt before qualification')
    print(json.dumps(dict(output=str(output), seconds=report['elapsed_seconds'], source_changes=changes)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.archive,args.output)
