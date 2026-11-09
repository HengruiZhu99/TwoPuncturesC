"""Summarize the bounded solve/FastFlow/AKV replay without summing nested times."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    p, b = args.profiles, args.baseline
    result = {'profiles': str(p.resolve()), 'baseline': str(b.resolve()),
              'timings': {}, 'verification': {}}
    choices = {
        'solve': [('hyperboloidal_binary_core.py', 'field_jets'),
                  ('hyperboloidal_curved.py', 'longitudinal'),
                  ('hyperboloidal_curved.py', 'tensor_product'),
                  ('hyperboloidal_binary_solver.py', 'jvp'),
                  ('hyperboloidal_binary_solver.py', 'build_binary_problem'),
                  ('hyperboloidal_binary_solver.py', 'apply')],
        'horizon': [('hyperboloidal_fastflow.py', 'find'),
                    ('hyperboloidal_fastflow.py', 'batch_callback'),
                    ('hyperboloidal_binary_sampler.py', '_free'),
                    ('hyperboloidal_binary_sampler.py', '_raw'),
                    ('hyperboloidal_binary_sampler.py', 'from_archive'),
                    ('hyperboloidal_hispid.py', '_native')],
        'akv': [('hyperboloidal_binary_sampler.py', 'from_archive'),
                ('hyperboloidal_akv.py', 'measure_akv')],
    }
    for phase, functions in choices.items():
        folder = p/(phase+'-profile')
        rows = read(folder/'functions.json')
        result['timings'][phase] = dict(
            summary=read(folder/'summary.json'),
            selected_functions=[r for r in rows
                if (Path(r['file']).name, r['function']) in functions])
    old, new = read(b/'solve/report.json'), read(p/'solve/report.json')
    v = result['verification']['solve'] = dict(
        status=new['status'], source_changes=new['source_changes_during_run'],
        exact_matches={k:old[k] == new[k] for k in
            ('history', 'native_weighted_linf', 'implementation_sha256',
             'native_krylov_sha256', 'native_bridge_sha256', 'physical_residuals')})
    with np.load(b/'solve/solution.npz') as x, np.load(p/'solve/solution.npz') as y:
        v['arrays'] = {k: dict(equal=np.array_equal(x[k], y[k]),
            max_absolute_difference=float(np.max(np.abs(x[k]-y[k]))))
            for k in x.files if np.issubdtype(x[k].dtype, np.number)}
    old = read(b/'native-horizons/horizons.json')
    new = read(p/'horizons/horizons.json')
    v = result['verification']['fastflow'] = dict(
        valid=new['valid'], source_changes=new['source_changes'],
        archive_equal=old['archive_sha256'] == new['archive_sha256'],
        holes=[], surfaces=[])
    for x, y in zip(old['horizons'], new['horizons']):
        v['holes'].append(dict(index=x['hole_index'],
            differing_fields=[k for k in set(x) | set(y)
                if k not in ('seconds', 'provenance') and x.get(k) != y.get(k)],
            library_equal=x['provenance']['library_sha256'] == y['provenance']['library_sha256']))
    for i in range(2):
        name = f'hole-{i}.last_trial.json'
        x, y = (b/'native-horizons'/name).read_bytes(), (p/'horizons'/name).read_bytes()
        v['surfaces'].append(dict(index=i, bytes_equal=x == y,
                                 sha256=hashlib.sha256(y).hexdigest()))
    old, new = read(b/'horizons/horizons.json'), read(p/'akv/horizons.json')
    keys = ('akv', 'mass', 'area', 'irreducible_mass', 'signed_spin',
            'spin_magnitude', 'dimensionless_spin', 'reported')
    result['verification']['akv'] = dict(valid=new['valid'],
        source_changes=new['akv_source_changes'],
        settings_equal=old['akv_settings'] == new['akv_settings'],
        seconds=new['akv_seconds'],
        holes=[dict(index=x['hole_index'], differing_fields=[k for k in keys if x[k] != y[k]])
               for x, y in zip(old['horizons'], new['horizons'])])
    result['timing_caveat'] = ('Selected inclusive functions overlap; use caller attribution '
        'before combining. ctypes self time includes native execution. Timings include profiling.')
    (p/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result['verification'], indent=2))


if __name__ == '__main__':
    main()
