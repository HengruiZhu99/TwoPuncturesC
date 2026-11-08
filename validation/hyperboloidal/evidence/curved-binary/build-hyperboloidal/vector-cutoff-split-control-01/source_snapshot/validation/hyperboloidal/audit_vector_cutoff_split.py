"""Single before/after control of the logarithmic-vector representation.

This diagnostic never edits the provider, solves a binary, or changes free
geometry. The proposed wider window is evaluated through the existing
standalone jet API, with the logarithm scale held fixed at .005.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import betainc

from hyperboloidal_binary_solver import add_fixed_fields, operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_curved_verify import longitudinal_from_jets
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
from hyperboloidal_puncture_log import puncture_log_jets


def audit(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    free = HiSpIDHyperboloidalFreeData(background_vector='core-zero', scalar_seed='sum')
    old_window, wide_window, log_scale = (.005, .012), (.04, .12), .005
    n = np.array([[.3, .4, .5], [-.4, .2, .6], [.1, -.7, .3], [.7, .1, -.4]])
    n /= np.linalg.norm(n, axis=-1)[:, None]
    radial = np.array([.003, .006, .009, .013, .025, .05, .08, .11, .14])
    points = np.concatenate([p['center']+(radial[:, None, None]*n[None]).reshape(-1, 3) for p in free.punctures])
    fields = free.sample(points)
    old = puncture_log_jets(points, free.punctures, old_window, log_scale)
    wide = puncture_log_jets(points, free.punctures, wide_window, log_scale)
    raw = dict(values=np.zeros((len(points), 4)), gradient=np.zeros((len(points), 4, 3)),
               hessian=np.zeros((len(points), 4, 3, 3)))
    raw['values'][:, 0] = .03
    raw['values'][:, 1:] = .02*points
    raw['gradient'][:, 1:] = .02*np.eye(3)
    old_free = dict(fields, **old)
    wide_free = dict(fields, **wide)
    shifted = {name: np.array(value, copy=True) for name, value in raw.items()}
    for name, key in (('values', 'W0'), ('gradient', 'dW0'), ('hessian', 'ddW0')):
        shifted[name][:, 1:] += old[key]-wide[key]
    old_total = add_fixed_fields(raw, old_free)
    wide_total = add_fixed_fields(shifted, wide_free)
    op = CurvedCTTOperator(operator_data(fields))
    old_residual = op.residual(*old_total)
    wide_residual = op.residual(*wide_total)
    H_old, M_old = op.physical_constraints(old_residual, old_total[0][:, 0])
    H_new, M_new = op.physical_constraints(wide_residual, wide_total[0][:, 0])
    equivalence = dict(
        total_value_linf=float(np.max(abs(wide_total[0]-old_total[0]))),
        total_gradient_linf=float(np.max(abs(wide_total[1]-old_total[1]))),
        total_hessian_linf=float(np.max(abs(wide_total[2]-old_total[2]))),
        H_residual_relative=float(np.max(abs(wide_residual[:, 0]-old_residual[:, 0]))/max(1., np.max(abs(old_residual[:, 0])))),
        M_residual_relative=float(np.max(abs(wide_residual[:, 1:]-old_residual[:, 1:]))/max(1., np.max(abs(old_residual[:, 1:])))),
        physical_H_difference_linf=float(np.max(abs(H_new-H_old))),
        physical_M_covector_difference_linf=float(np.max(abs(M_new-M_old))))
    assert equivalence['H_residual_relative'] < 2e-12, equivalence
    assert equivalence['M_residual_relative'] < 2e-12, equivalence
    core = np.concatenate([p['center']+.003*n for p in free.punctures])
    old_core = puncture_log_jets(core, free.punctures, old_window, log_scale)
    wide_core = puncture_log_jets(core, free.punctures, wide_window, log_scale)
    assert all(np.array_equal(old_core[k], wide_core[k]) for k in old_core)
    scri = n.copy()
    old_scri = puncture_log_jets(scri, free.punctures, old_window, log_scale)
    wide_scri = puncture_log_jets(scri, free.punctures, wide_window, log_scale)
    assert all(np.count_nonzero(v) == 0 for v in tuple(old_scri.values())+tuple(wide_scri.values()))
    transition_reports, arrays = {}, dict(equivalence_points=points)
    puncture = free.punctures[0]
    for name, window in (('old', old_window), ('wide', wide_window)):
        r = np.linspace(*window, 257)
        xyz = puncture['center']+(r[:, None, None]*n[None]).reshape(-1, 3)
        cut = puncture_log_jets(xyz, (puncture,), window, log_scale)
        raw_log = puncture_log_jets(xyz, (puncture,), (.2, .3), log_scale)
        eta = np.repeat(1-betainc(7, 7, (r-window[0])/(window[1]-window[0])), len(n))
        first = cut['dW0']-eta[:, None, None]*raw_log['dW0']
        second = cut['ddW0']-eta[:, None, None, None]*raw_log['ddW0']
        f = free.sample(xyz)
        cut_operator = longitudinal_from_jets(f['h'], f['dh'], f['ddh'], cut['W0'], cut['dW0'], cut['ddW0'])['div_L']
        raw_operator = longitudinal_from_jets(f['h'], f['dh'], f['ddh'], raw_log['W0'], raw_log['dW0'], raw_log['ddW0'])['div_L']
        product_terms = cut_operator-eta[:, None]*raw_operator
        transition_reports[name] = dict(window=list(window),
            cutoff_gradient_linf=float(np.max(abs(first))), cutoff_hessian_linf=float(np.max(abs(second))),
            cutoff_vector_operator_linf=float(np.max(abs(product_terms))))
        arrays.update({name+'_radii': r, name+'_cutoff_gradient': first.reshape(len(r), len(n), 3, 3),
                       name+'_cutoff_hessian': second.reshape(len(r), len(n), 3, 3, 3),
                       name+'_cutoff_vector_operator': product_terms.reshape(len(r), len(n), 3)})
    separation = float(np.linalg.norm(free.punctures[0]['center']-free.punctures[1]['center']))
    report = dict(status='representation-control-only-no-new-binary-solve', log_scale=log_scale,
        windows=dict(old=list(old_window), wide=list(wide_window)),
        supports_disjoint=bool(2*wide_window[1] < separation), compact_separation=separation,
        maximum_global_support_radius=float(max(np.linalg.norm(p['center'])+wide_window[1] for p in free.punctures)),
        identical_inner_jets=True, zero_scri_jets=True, equivalence=equivalence,
        cutoff_product_derivative_terms=transition_reports,
        note='Only the fixed vector representation changes. The correction must shift by old_W0-new_W0, including derivatives. Finite-grid transfer can introduce interpolation error; this continuum-jet equivalence is not a claim of discrete convergence.')
    assert report['supports_disjoint']
    assert report['maximum_global_support_radius'] < free.outer_window[0]
    assert transition_reports['wide']['cutoff_hessian_linf'] < transition_reports['old']['cutoff_hessian_linf']/10
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), root/'python/hyperboloidal_puncture_log.py', root/'python/hyperboloidal_hispid.py']
    report['source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    np.savez_compressed(output/'profiles.npz', **arrays)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output), indent=2))
