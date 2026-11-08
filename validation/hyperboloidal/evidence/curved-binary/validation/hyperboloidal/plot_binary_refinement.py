"""Plot saved, matched off-grid ADM constraint samples; no new evaluations.

The two inputs must have identical free data and observer points. Each radius
has three saved directions per puncture, six samples total. The maximum is
over those samples, not a spherical maximum, volume norm or horizon cut.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


STAGES = ('binary-focus-cap-one-sum-01', 'binary-refinement-01')
# Affine core map x=k X in the frozen SchwarzschildReference for this dataset.
COMPACT_SCALE = 0.10116863541976967


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_stage(directory):
    report_path = directory/'report.json'
    profile_path = directory/'independent-validation-01/profiles.npz'
    validation_path = directory/'independent-validation-01/report.json'
    report = json.loads(report_path.read_text())
    validation = json.loads(validation_path.read_text())
    with np.load(profile_path, allow_pickle=False) as archive:
        data = {k: np.array(archive[k]) for k in
                ('physical_points', 'physical_region_labels', 'physical_steps',
                 'physical_actual_steps', 'physical_H', 'physical_M_norm')}
    if validation['archive_sha256'] != digest(directory/'solution.npz'):
        raise ValueError('observer report does not match the saved solution')
    return report, validation, data, dict(
        solution_sha256=validation['archive_sha256'],
        solve_report_sha256=digest(report_path),
        validation_report_sha256=digest(validation_path),
        profiles_sha256=digest(profile_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', type=Path, required=True,
                        help='curved-binary package root, containing build-hyperboloidal')
    parser.add_argument('--output', type=Path, required=True,
                        help='new output directory for PNG, PDF and numerical provenance')
    parser.add_argument('--compact-scale-k', type=float, default=COMPACT_SCALE)
    args = parser.parse_args()
    records = [load_stage(args.evidence_root/'build-hyperboloidal'/name) for name in STAGES]
    configurations = [record[0]['configuration'] for record in records]
    first, second = configurations
    if first['binary'] != second['binary'] or first['free_data'] != second['free_data']:
        raise ValueError('only identical binary/free-data configurations may be compared')
    for key in ('transverse_radius', 'radial_stretch', 'polar_stretch', 'focus_order', 'mmax'):
        if first['core'][key] != second['core'][key]:
            raise ValueError(f'core map or basis changed: {key}')
    if first['shell']['radial_bounds'] != second['shell']['radial_bounds']:
        raise ValueError('outer domain boundaries changed')
    free = first['free_data']
    if free.get('scalar_seed') != 'sum' or tuple(free.get('log_window', (.005, .012))) != (.005, .012):
        raise ValueError('this comparison is exclusively native scalar sum and narrow log window')
    a, b = records[0][2], records[1][2]
    for key in ('physical_points', 'physical_region_labels', 'physical_steps', 'physical_actual_steps'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'fixed observer samples differ: {key}')
    steps = a['physical_steps']
    finest = int(np.argmin(steps))
    mass = float(first['binary']['total_mass'])
    separation = mass*float(first['binary']['separation_over_mass'])
    k = args.compact_scale_k
    if mass <= 0 or not np.isfinite(k) or k <= 0:
        raise ValueError('positive finite mass and compact scale required')
    centers = np.array([[-k*separation/2, 0., 0.], [k*separation/2, 0., 0.]])
    labels, points = a['physical_region_labels'], a['physical_points']
    selected = np.array([bool(re.fullmatch(r'puncture-[01]-.+', str(label))) for label in labels])
    x = points[selected]
    distance = np.min(np.linalg.norm(x[:, None]-centers[None], axis=-1), axis=1)
    radii = np.unique(np.round(distance, 12))
    masks = [selected & (np.min(np.linalg.norm(points[:, None]-centers[None], axis=-1), axis=1)
                         >= radius-2e-12) &
             (np.min(np.linalg.norm(points[:, None]-centers[None], axis=-1), axis=1)
                         <= radius+2e-12) for radius in radii]
    counts = [int(mask.sum()) for mask in masks]
    if any(count != 6 for count in counts):
        raise ValueError(f'expected three directions per hole at every radius: {counts}')
    curves = []
    for name, (_, _, data, hashes), cfg in zip(STAGES, records, configurations):
        H = mass**2*np.array([np.max(abs(data['physical_H'][finest, mask])) for mask in masks])
        M = mass**2*np.array([np.max(data['physical_M_norm'][finest, mask]) for mask in masks])
        curves.append(dict(stage=name, configuration=cfg, hashes=hashes,
                           M2_H_max=H.tolist(), M2_Mnorm_max=M.tolist()))
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.labelsize': 12, 'axes.titlesize': 12,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharex=True)
    styles = [('o', '#2864a8'), ('s', '#d05a22')]
    normalized_radii = radii/(k*mass)
    for curve, cfg, (marker, color) in zip(curves, configurations, styles):
        core, shell = cfg['core'], cfg['shell']
        label = (rf"Core ${core['radial_points']}\times{core['polar_points']}$, $m_{{\max}}=4$; "
                 rf"shell $N_r={shell['radial_points']}$, $\ell_{{\max}}={shell['lmax']}$")
        for ax, key in zip(axes, ('M2_H_max', 'M2_Mnorm_max')):
            ax.loglog(normalized_radii, curve[key], marker=marker, markersize=4.6,
                      linewidth=1.6, color=color, label=label)
    for ax in axes:
        ax.set_xlabel(r'Coordinate distance from puncture $\rho/(kM)$')
        ax.grid(True, which='major', linewidth=.6, alpha=.28)
        ax.grid(True, which='minor', linewidth=.35, alpha=.12)
    axes[0].set_ylabel(r'$M^2\,\max_{\mathrm{sampled}}|\mathcal{H}|$')
    axes[1].set_ylabel(r'$M^2\,\max_{\mathrm{sampled}}\sqrt{\gamma^{ij}\mathcal{M}_i\mathcal{M}_j}$')
    axes[0].set_title('Physical Hamiltonian constraint')
    axes[1].set_title('Physical momentum norm')
    fig.suptitle('Unqualified initial data: matched refinement diagnostics', y=.98, fontsize=13)
    handles, labels_for_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_for_legend, loc='upper center', bbox_to_anchor=(.5, .92),
               frameon=False, ncol=1, fontsize=9.4)
    fig.text(.5, .015, 'Same free data and fixed points: 3 directions per hole (6 samples/radius). '
             'Saved finest FD4 observer; no volume norm or horizon exclusion.', ha='center', fontsize=8.6)
    fig.subplots_adjust(left=.085, right=.98, bottom=.19, top=.73, wspace=.30)
    stem = args.output/'binary-refinement-constraints'
    fig.savefig(stem.with_suffix('.png'), dpi=220)
    fig.savefig(stem.with_suffix('.pdf'), metadata={'Title': 'Unqualified binary constraint refinement diagnostics',
                  'Creator': 'plot_binary_refinement.py', 'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    receipt = dict(qualification='Unqualified initial-data truncation diagnostics only. Two resolutions do not establish asymptotic convergence; no L2, spherical maximum, horizon excision or evolution claim.',
        script_sha256=digest(__file__), mass=mass, compact_scale_k=k,
        normalization_source_sha256={name:digest(args.evidence_root/'build-hyperboloidal'/STAGES[1]/'source_snapshot'/name)
            for name in ('hyperboloidal_reference.py','hyperboloidal_hispid.py',
                         'hyperboloidal_binary_sampler.py','hyperboloidal_curved_verify.py')},
        coordinate_normalization='core affine map x=k X; rho/(k M)=|X-X_p|/M',
        constraint_normalization='Physical H=R+K^2-KijK^ij; physical momentum norm=sqrt(gamma^ij M_i M_j), M_i=D_j K^j_i-D_i K. Both have inverse-length-squared dimension; multiply by total seed mass M squared. No extra k squared.',
        observer_base_step=float(steps[finest]), observer_actual_step_range=[float(a['physical_actual_steps'][finest, selected].min()),float(a['physical_actual_steps'][finest, selected].max())],
        points_identical=True, free_data_identical=True, samples_per_radius=counts,
        directions_per_hole=3, holes=2, compact_radii=radii.tolist(), rho_over_kM=normalized_radii.tolist(),curves=curves,
        figures={suffix:dict(file=stem.with_suffix(suffix).name,sha256=digest(stem.with_suffix(suffix))) for suffix in ('.png','.pdf')})
    (args.output/'figure-provenance.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),radii=len(radii),samples=int(selected.sum()),mass=mass,k=k),indent=2))


if __name__ == '__main__':
    main()
