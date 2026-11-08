"""Bounded off-grid selector scan followed by independent physical checks.

The dense selector USES the elliptic operator on exact represented jets.
Only the subsequent gamma/K-only Cartesian ADM observer supplies independent
constraint evidence. This diagnostic does not solve, evolve, or qualify data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_curved_verify import cartesian_adm_constraints


def sphere_directions(u):
    mu, angle = 2*u[:, 0]-1, 2*np.pi*u[:, 1]
    return np.stack((np.sqrt(1-mu*mu)*np.cos(angle), np.sqrt(1-mu*mu)*np.sin(angle), mu), axis=-1)


def stratified_points(sampler, seed=97133, core_count=256, overlap_count=128, shell_count=256):
    """Default: 1240 distinct positions, 1368 patch-specific sample records."""
    free, core, shell = sampler.free_data, sampler.core, sampler.exterior
    positions, patches, regions = [], [], []
    def add(x, patch, region):
        positions.append(x); patches.extend([patch]*len(x)); regions.extend([region]*len(x))
    n = sphere_directions(qmc.LatinHypercube(2, seed=seed).random(10))
    radii = np.unique(np.concatenate((np.geomspace(3e-4, .16, 20),
        np.linspace(*free.log_window, 5), np.linspace(*free.companion_window, 5))))
    for index, puncture in enumerate(free.punctures):
        add(puncture['center']+(radii[:, None, None]*n[None]).reshape(-1, 3), 'core', f'puncture-{index}')
    u = qmc.LatinHypercube(3, seed=seed+1).random(core_count)
    t = core.tmax*(.001+.998*u[:, 0]); eta = 1.998*u[:, 1]-.999; angle = 2*np.pi*u[:, 2]
    xi = (1+t)/(1-t)
    transverse = core.b*np.sqrt((xi*xi-1)*(1-eta*eta))
    add(np.stack((core.b*xi*eta, transverse*np.cos(angle), transverse*np.sin(angle)), axis=-1), 'core', 'prolate-volume')
    u = qmc.LatinHypercube(3, seed=seed+2).random(overlap_count)
    lo, hi = shell.radial_bounds[0], core.transverse_radius
    radial = lo+(hi-lo)*(.01+.98*u[:, 0])
    x = radial[:, None]*sphere_directions(u[:, 1:])
    add(x, 'core', 'overlap-core'); add(x, 'shell', 'overlap-shell')
    u = qmc.LatinHypercube(3, seed=seed+3).random(shell_count)
    intervals = [(lo, min(hi, .95)) for lo, hi in zip(shell.radial_bounds[:-1], shell.radial_bounds[1:]) if lo < .95]
    block = np.arange(shell_count) % len(intervals)
    bounds = np.asarray(intervals)[block]
    radial = bounds[:, 0]+(bounds[:, 1]-bounds[:, 0])*(.01+.98*u[:, 0])
    add(radial[:, None]*sphere_directions(u[:, 1:]), 'shell', 'shell-interiors')
    x = np.concatenate(positions)
    if np.any(np.linalg.norm(x, axis=-1) > .95):
        raise ValueError('bounded scan must remain at coordinate radius <=.95')
    return x, np.asarray(patches), np.asarray(regions)


def selector(sampler, points, patches, chunk_size=256):
    """Operator-based selection only; never label these independent residuals."""
    H, M, norm = np.empty(len(points)), np.empty_like(points), np.empty(len(points))
    for patch in ('core', 'shell', 'auto'):
        indices = np.flatnonzero(patches == patch)
        for start in range(0, len(indices), chunk_size):
            selected = indices[start:start+chunk_size]
            x = points[selected]
            field = sampler.conformal(x, patch=None if patch == 'auto' else patch)
            free = sampler.free_data.sample(x)
            op = CurvedCTTOperator(operator_data(free))
            value = np.concatenate((field['phi'][:, None], field['W']), axis=1)
            gradient = np.concatenate((field['grad_phi'][:, None], field['grad_W']), axis=1)
            hessian = np.concatenate((field['hess_phi'][:, None], field['hess_W']), axis=1)
            residual = op.residual(value, gradient, hessian)
            H[selected], M[selected] = op.physical_constraints(residual, field['phi'])
            physical_inverse = free['hinv']*(field['omega']**2/field['phi']**4)[:, None, None]
            norm[selected] = np.sqrt(np.maximum(0., np.einsum('nij,ni,nj->n', physical_inverse, M[selected], M[selected])))
    return H, M, norm


def worst_distinct(points, H, Mnorm, count=12, mandatory=()):
    """Alternate descending H and physical-M rankings, excluding same location."""
    rankings = [np.argsort(-abs(H)), np.argsort(-Mnorm)]
    cursor, selected = [0, 0], []
    for index in mandatory:
        if not selected or np.min(np.linalg.norm(points[selected]-points[index], axis=-1)) >= 1e-10:
            selected.append(int(index))
    while len(selected) < min(count, len(points)):
        before = len(selected)
        for metric in range(2):
            while cursor[metric] < len(points):
                index = int(rankings[metric][cursor[metric]])
                cursor[metric] += 1
                if selected and np.min(np.linalg.norm(points[selected]-points[index], axis=-1)) < 1e-10:
                    continue
                selected.append(index)
                break
            if len(selected) >= count:
                break
        if len(selected) == before:
            break
    return np.asarray(selected, dtype=int)


def local_steps(sampler, points, patches, base):
    nearest = np.min(np.stack([np.linalg.norm(points-p['center'], axis=-1) for p in sampler.free_data.punctures]), axis=0)
    length = np.minimum(nearest, 1-np.linalg.norm(points, axis=-1))
    radius = np.linalg.norm(points, axis=-1)
    automatic = patches == 'auto'
    blend = getattr(sampler, 'blend_radii', None)
    c = (patches == 'core') | (automatic & (radius < (blend[0] if blend else sampler.switch_radius)))
    if np.any(c):
        axes = np.array([sampler.core.major_radius, sampler.core.transverse_radius, sampler.core.transverse_radius])
        # A lower bound on distance to the spheroid boundary, preserving all
        # mixed Cartesian FD offsets inside the explicitly selected patch.
        boundary_margin = np.min(axes)*(1-np.linalg.norm(points[c]/axes, axis=-1))
        length[c] = np.minimum(length[c], boundary_margin)
    # In an automatic blend, stencils may cross its C6 endpoints. Keep the
    # separate radial shell-join margin for selecting local smooth probes;
    # dedicated continuity checks deliberately cross those joins instead.
    s = (patches == 'shell') | (automatic & ~c)
    if np.any(s):
        margin = np.min(abs(radius[s, None]-sampler.exterior.radial_bounds[None, :]), axis=-1)
        length[s] = np.minimum(length[s], margin)
    if np.any(length <= 0):
        raise ValueError('observer selection lies on or outside a patch boundary')
    return base*np.minimum(1., length/.01)


def scan(archive, output, seed=97133, worst_count=12, steps=(2e-4, 1e-4, 5e-5, 2.5e-5)):
    if not 4 <= worst_count <= 24:
        raise ValueError('bounded verification requires 4<=worst_count<=24')
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sampler = BinaryCTTSampler.from_archive(archive)
    points, patches, regions = stratified_points(sampler, seed)
    blend = getattr(sampler, 'blend_radii', None)
    if blend is not None:
        # An explicit patch is a diagnostic, not the blended export. Sample
        # every distinct location again through the actual automatic path.
        distinct = np.sort(np.unique(points, axis=0, return_index=True)[1])
        auto_points, auto_regions = points[distinct].copy(), regions[distinct].copy()
        points = np.concatenate((points, auto_points))
        patches = np.concatenate((patches, np.full(len(distinct), 'auto')))
        regions = np.concatenate((regions, np.array(['auto/'+str(r) for r in auto_regions])))
    H, M, Mnorm = selector(sampler, points, patches)
    radius = np.linalg.norm(points, axis=-1)
    auto = patches == 'auto' if blend is not None else (((radius < sampler.switch_radius) & (patches == 'core')) | ((radius >= sampler.switch_radius) & (patches == 'shell')))
    automatic_indices = np.flatnonzero(auto)
    mandatory = (automatic_indices[np.argmax(abs(H[auto]))], automatic_indices[np.argmax(Mnorm[auto])])
    selected = worst_distinct(points, H, Mnorm, worst_count, mandatory)
    x, patch = points[selected], patches[selected]
    observer_H, observer_M, observer_norm, spacings = [], [], [], []
    for base in steps:
        spacing = local_steps(sampler, x, patch, base)
        hh, mm, norm = np.empty(len(x)), np.empty_like(x), np.empty(len(x))
        for name in ('core', 'shell', 'auto'):
            ids = np.flatnonzero(patch == name)
            if not len(ids):
                continue
            chosen_patch = None if name == 'auto' else name
            data = cartesian_adm_constraints(lambda y: sampler.physical(y, patch=chosen_patch), x[ids], spacing[ids])
            hh[ids], mm[ids], norm[ids] = data['H'], data['M'], data['M_norm']
        observer_H.append(hh); observer_M.append(mm); observer_norm.append(norm); spacings.append(spacing)
        print(json.dumps(dict(base_step=base, independent_H_linf=float(np.max(abs(hh))),
                              independent_M_norm_linf=float(np.max(norm)))), flush=True)
    observer_H, observer_M, observer_norm, spacings = map(np.asarray, (observer_H, observer_M, observer_norm, spacings))
    report = dict(status='diagnostic-only-no-acceptance-gates', archive=str(Path(archive).resolve()),
        archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(), configuration=sampler.archive_config,
        seed=seed, sampled_patch_records=len(points), distinct_positions=len(np.unique(points, axis=0)),
        point_counts_by_region={region: int(np.count_nonzero(regions == region)) for region in dict.fromkeys(regions)},
        selection_method='Exact represented phi/W jets and native free data evaluated through CurvedCTTOperator; these selector values are NOT independent physical validation.',
        selector_maxima=dict(H_linf=float(np.max(abs(H))), M_covector_linf=float(np.max(abs(M))), M_norm_linf=float(np.max(Mnorm))),
        composite_switch_radius=sampler.switch_radius,
        composite_blend_radii=None if blend is None else list(blend),
        composite_selector_maxima=dict(H_linf=float(np.max(abs(H[auto]))), M_covector_linf=float(np.max(abs(M[auto]))), M_norm_linf=float(np.max(Mnorm[auto]))),
        patch_note='Explicit core/shell records diagnose patch closure and overlap. When blending is enabled, composite maxima use only actual automatic-export records at every distinct location. Otherwise they use the selected hard-switch branch. Composite H and M worst locations are mandatory independent checks.',
        selector_regions={region: dict(H_linf=float(np.max(abs(H[regions == region]))), M_norm_linf=float(np.max(Mnorm[regions == region]))) for region in dict.fromkeys(regions)},
        independent_method='Physical gamma,K sampled by a separate Cartesian ADM FD4 observer at distinct selected locations; four locally scaled steps; patch labels distinguish explicit core/shell diagnostics from actual auto export.',
        observer_step_rule='base*min(1,nearest_puncture_distance/.01,distance_to_scri/.01,selected_patch_or_shell_join_margin/.01)',
        independent_steps=[], selected_points=[])
    for index, base in enumerate(steps):
        row = dict(base_step=float(base), actual_step_min=float(spacings[index].min()), actual_step_max=float(spacings[index].max()),
                   H_linf=float(np.max(abs(observer_H[index]))), M_covector_linf=float(np.max(abs(observer_M[index]))),
                   M_norm_linf=float(np.max(observer_norm[index])))
        if index:
            row.update(H_previous_step_difference_linf=float(np.max(abs(observer_H[index]-observer_H[index-1]))),
                       M_previous_step_difference_linf=float(np.max(abs(observer_M[index]-observer_M[index-1]))))
        report['independent_steps'].append(row)
        active = auto[selected]
        row['composite_selected_H_linf'] = float(np.max(abs(observer_H[index, active])))
        row['composite_selected_M_norm_linf'] = float(np.max(observer_norm[index, active]))
    for k, index in enumerate(selected):
        report['selected_points'].append(dict(scan_index=int(index), xyz=x[k].tolist(), patch=str(patch[k]), region=str(regions[index]),
            selected_by_automatic_composite=bool(auto[index]),
            selector_H=float(H[index]), selector_M_norm=float(Mnorm[index]),
            independent_H_by_step=observer_H[:, k].tolist(), independent_M_norm_by_step=observer_norm[:, k].tolist(),
            finest_H_minus_selector=float(observer_H[-1, k]-H[index]),
            finest_M_component_difference_from_selector=float(np.max(abs(observer_M[-1, k]-M[index])))))
    report['interpretation'] = ('This finite stratified scan can reveal maxima missed by fixed probes; it is not a global error bound. '
        'Independent physical evidence is confined to the selected points and their FD-step study. '
        'Large selector/observer disagreement or unresolved step dependence must be investigated before qualification. Scri is handled by the separate standard validator.')
    report['elapsed_seconds'] = time.monotonic()-started
    root = Path(__file__).resolve().parents[2]
    names = ('hyperboloidal_binary_sampler.py', 'hyperboloidal_binary_solver.py', 'hyperboloidal_curved.py',
             'hyperboloidal_curved_verify.py', 'hyperboloidal_hispid.py', 'hyperboloidal_prolate.py', 'hyperboloidal_spherical_patch.py')
    files = [Path(__file__)]+[root/'python'/name for name in names]
    report['source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    report['native_bridge_source_sha256'] = sampler.free_data.source_hashes
    np.savez_compressed(output/'profiles.npz', scan_points=points, scan_patches=patches, scan_regions=regions,
        selected_by_automatic_composite=auto,
        selector_H=H, selector_M=M, selector_M_norm=Mnorm, selected_indices=selected, independent_steps=spacings,
        independent_H=observer_H, independent_M=observer_M, independent_M_norm=observer_norm)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=97133)
    parser.add_argument('--worst-count', type=int, default=12)
    args = parser.parse_args()
    result = scan(args.archive, args.output, args.seed, args.worst_count)
    print(json.dumps(dict(sampled_records=result['sampled_patch_records'], distinct_positions=result['distinct_positions'],
                          selector=result['selector_maxima'], independent=result['independent_steps'][-1]), indent=2))
