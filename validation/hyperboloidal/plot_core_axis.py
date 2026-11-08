"""Plot completed core-only shared-plan refinement diagnostics.

The comparison must contain one fixed basis with increasing core resolution.
No fitted order, physical acceptance, or global error bound is inferred.
"""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--legacy-comparison', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.comparison.read_text())
    if not data['same_basis'] or len(data['rows']) < 2:
        raise ValueError('Need at least two levels with an unchanged basis')
    rows = data['rows']
    xx = np.arange(len(rows))
    labels = [f"{r['configuration']['core']['radial_points']}×"
              f"{r['configuration']['core']['polar_points']}\n"
              f"m≤{r['configuration']['core']['mmax']}" for r in rows]
    legacy = None
    if args.legacy_comparison:
        old = json.loads(args.legacy_comparison.read_text())
        legacy = old['rows'][0]
        if legacy['plan_sha256'] != rows[0]['plan_sha256']:
            raise ValueError('Legacy reference uses a different point set')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8))
    for ax, key, ylabel in zip(axes, ('H', 'M_norm'),
                               (r'$\max |\mathcal{H}|$',
                                r'$\max\sqrt{\gamma^{ij}\mathcal{M}_i\mathcal{M}_j}$')):
        ax.semilogy(xx, [r['independent_' + key] for r in rows],
                    'o-', color='#145b92', label='Shared axis / rod / puncture probes')
        ax.semilogy(xx, [r['standard_fixed'][key + '_linf'] for r in rows],
                    's--', color='#b55c17', markerfacecolor='white', label='Standard fixed probes')
        dense_key = 'composite_selected_' + key + '_linf'
        ax.semilogy(xx, [r['standard_dense_composite'][dense_key] for r in rows],
                    '^-.', color='#477238', markerfacecolor='white', label='Dense C6-export probes')
        if legacy:
            oldcore = legacy['configuration']['core']
            ax.axhline(legacy['independent_' + key], color='.45', ls=':', lw=1.6,
                       label=f"Legacy {oldcore['radial_points']}×{oldcore['polar_points']}, m≤{oldcore['mmax']}")
        ax.set_xticks(xx, labels)
        ax.set_xlabel('Core truncation; shell and physical free data fixed')
        ax.set_ylabel(ylabel + ' (raw physical residual)')
        ax.grid(True, which='both', alpha=.18)
        ax.margins(x=.15)
    axes[0].legend(fontsize=8, loc='best', frameon=True, framealpha=1.,
                   facecolor='white', edgecolor='white')
    core = rows[0]['configuration']['core']
    fields = core.get('low_mode_fields', 'all')
    basis_title = ('Vector-only core correction' if fields == 'vector'
                   else 'All-field core correction') if core.get('constrained_low_modes', False) else 'Legacy core basis'
    fig.suptitle(basis_title + ': bounded C6-export refinement test', fontsize=12)
    fig.text(.5, .018, 'Independent Cartesian FD4 at selected extrema; finite sampled maxima, not global bounds or binary acceptance.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .055, 1, .95])
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(args.output / ('core-axis-refinement.' + extension), dpi=180)
    source = [args.comparison, Path(__file__)]
    if args.legacy_comparison:
        source.append(args.legacy_comparison)
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    provenance = dict(sources={str(f.resolve()): sha(f) for f in source},
                      figures={p.name: sha(p) for p in args.output.glob('core-axis-refinement.*')},
                      qualification=data['qualification'])
    (args.output / 'figure-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    main()
