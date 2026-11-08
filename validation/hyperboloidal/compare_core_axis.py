"""Compare completed shared-plan observations, without running a solver.

Inputs use LABEL=PATH. This tool checks the frozen point union and all physical,
shell, map and export invariants before tabulating the measured differences.
It does not turn sampled maxima into bounds or assign an acceptance threshold.
"""
from pathlib import Path
import argparse
import hashlib
import json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(config):
    config = json.loads(json.dumps(config))
    for key in ('radial_points', 'polar_points', 'mmax', 'azimuth_points',
                'constrained_low_modes', 'low_mode_fields'):
        config['core'].pop(key, None)
    return config


def collect(label, folder):
    axis_path = folder / 'axis-report.json'
    axis = json.loads(axis_path.read_text())
    complete = json.loads((folder / 'completion.json').read_text())
    if not complete['source_unchanged']:
        raise ValueError(f'{label}: runtime changed during validation')
    fd = axis['independent_steps'][-1]
    band = {k: v for k, v in axis['families'].items()
            if k not in ('two_puncture_neighborhood', 'interpuncture_rod')}
    row = dict(label=label, directory=str(folder.resolve()),
               report_sha256=digest(axis_path),
               archive_sha256=axis['archive_sha256'],
               configuration=axis['configuration'],
               plan_sha256=axis['plan_sha256'],
               selector_H=axis['selector_H_linf'],
               selector_M_norm=axis['selector_M_norm_linf'],
               independent_H=fd['H_linf'],
               independent_M_norm=fd['M_norm_linf'],
               independent_H_selector_difference=fd['H_minus_selector_linf'],
               independent_M_component_selector_difference=fd['M_component_minus_selector_linf'],
               band_selector_H=max(f['H_linf'] for f in band.values()),
               band_selector_M_norm=max(f['M_norm_linf'] for f in band.values()),
               families=axis['families'],
               source_unchanged=True, validation_seconds=complete['seconds'])
    if complete['standard_checks']:
        fixed_path = folder / 'standard-fixed/report.json'
        dense_path = folder / 'standard-dense/report.json'
        fixed = json.loads(fixed_path.read_text())
        dense = json.loads(dense_path.read_text())
        row.update(standard_fixed=fixed['physical_observer'][-1],
                   standard_dense_composite=dense['independent_steps'][-1],
                   scri=fixed['scri'], overlap=fixed['overlap'],
                   standard_report_sha256={str(p): digest(p)
                                           for p in (fixed_path, dense_path)})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [collect(*[s.split('=', 1)[0], Path(s.split('=', 1)[1])])
            for s in args.input]
    if len({r['plan_sha256'] for r in rows}) != 1:
        raise ValueError('Point plans differ; a shared-plan comparison is required')
    if any(normalized(r['configuration']) != normalized(rows[0]['configuration'])
           for r in rows[1:]):
        raise ValueError('Physical free data, shell, mapping or export differs')
    def basis(config):
        core = config['core']
        return (bool(core.get('constrained_low_modes', False)),
                core.get('low_mode_fields', 'all') if core.get('constrained_low_modes', False)
                else 'none')
    same_basis = len({basis(r['configuration']) for r in rows}) == 1
    result = dict(status='bounded-sampled-diagnostic-not-acceptance',
                  same_basis=same_basis, rows=rows,
                  invariant=normalized(rows[0]['configuration']),
                  qualification=('All rows use the identical probe union and physical '
                      'free data/shell/map/C6 export. A basis change is not resolution '
                      'convergence. Selectors locate maxima; independent ADM FD4 '
                      'checks cover saved selected points only. Raw H and physical '
                      'momentum norm are not L2 norms or horizon-exterior measures. '
                      'Finite samples establish neither global error bounds nor an '
                      'asymptotic order. Tight transverse-spacing cancellation '
                      'controls remain in the source reports.'),
                  script_sha256=digest(__file__))
    if same_basis and len(rows) >= 2:
        result['observed_ordered_decrease'] = {
            key: all(b[key] < a[key] for a, b in zip(rows, rows[1:]))
            for key in ('selector_H', 'selector_M_norm', 'independent_H',
                        'independent_M_norm', 'band_selector_H', 'band_selector_M_norm')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps([{k: r[k] for k in ('label', 'independent_H', 'independent_M_norm',
                                       'band_selector_H', 'band_selector_M_norm')}
                      for r in rows], indent=2))


if __name__ == '__main__':
    main()
