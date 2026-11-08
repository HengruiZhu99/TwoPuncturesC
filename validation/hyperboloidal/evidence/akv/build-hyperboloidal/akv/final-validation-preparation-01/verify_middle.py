"""Bind the finished middle archive to the predeclared fine/middle audit plan."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive', required=True, type=Path)
p.add_argument('--validation', required=True, type=Path)
p.add_argument('--middle-angular-resolution', type=int, nargs=2,
               metavar=('MMAX', 'NPHI'))
a = p.parse_args()
archive = a.archive.resolve(); base = a.validation.resolve()
prepared = json.loads((base / 'preparation-receipt.json').read_text())
fine = Path(next(r['archive'] for r in prepared['archives'] if r['level'] == 'fine'))
fm = json.loads((fine.parent / 'report.json').read_text())
mm = json.loads((archive.parent / 'report.json').read_text())
if mm.get('status') != 'converged' or mm.get('source_changes_during_run'):
    raise ValueError('Middle solve must converge with frozen sources')
if fm['implementation_sha256'] != mm['implementation_sha256']:
    raise ValueError('The final fine and middle source snapshots differ')
if fm['native_bridge_sha256'] != mm['native_bridge_sha256']:
    raise ValueError('The final fine and middle native seed libraries differ')
for name, expected in mm['implementation_sha256'].items():
    if sha(archive.parent / 'source_snapshot' / name) != expected:
        raise ValueError('Middle snapshot mismatch: ' + name)
with np.load(archive, allow_pickle=False) as z:
    config = json.loads(str(z['configuration'].item()))
planned = json.loads((base / 'planned-middle-configuration.json').read_text())
resolved = json.loads(json.dumps(planned))
resolution_clarification = {}
if a.middle_angular_resolution:
    for key, value in zip(('mmax', 'azimuth_points'), a.middle_angular_resolution):
        resolution_clarification[key] = dict(preparation_assumption=planned['core'][key], actual_declared=value)
        resolved['core'][key] = value
if config != resolved:
    raise ValueError('Middle configuration differs from the predeclared plan')
for name, expected in prepared['runtime_source_sha256'].items():
    if sha(base / 'runtime' / name) != expected:
        raise ValueError('Prepared observer runtime changed: ' + name)
result = dict(status='passed-identical-runtime-and-planned-configuration',
    archive=str(archive), archive_sha256=sha(archive),
    fine_archive=str(fine), fine_archive_sha256=sha(fine),
    implementation_sha256=mm['implementation_sha256'],
    native_library_sha256=mm['native_bridge_sha256'],
    planned_configuration_sha256=sha(base / 'planned-middle-configuration.json'),
    angular_resolution_clarification=resolution_clarification,
    angular_clarification_note='The initial preparation inherited fine angular resolution. Explicit middle angular values correct only resolution metadata; all Cartesian probe positions/labels and the plan physical-data invariant are unchanged.',
    preparation_sha256=sha(base / 'preparation-receipt.json'),
    script_sha256=sha(__file__), source_unchanged=True,
    qualification='Only source and identical physical-data configuration checks; no new field evaluation.')
path = base / 'middle-archive-identity.json'
if path.exists():
    raise FileExistsError(path)
path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
libraries = [p for p in (base / 'runtime/build-hyperboloidal/hispid-bridge').glob('*.so')
             if sha(p) == mm['native_bridge_sha256']]
if len(libraries) != 1:
    raise ValueError('Require exactly one matching frozen seed library')
context = dict(solution=str(archive), archive_sha256=sha(archive),
    source_snapshot=str(archive.parent / 'source_snapshot'),
    native_seed_library=str(libraries[0].resolve()),
    native_seed_library_sha256=sha(libraries[0]),
    qualification='Archive-only geometry context for fixed-cut Bondi/Hawking diagnostics; no horizon measurement or finding is asserted.')
context_path = base / 'middle-bondi-context.json'
if context_path.exists():
    raise FileExistsError(context_path)
context_path.write_text(json.dumps(context, indent=2, allow_nan=False) + '\n')
print(json.dumps(dict(status=result['status'], archive_sha256=result['archive_sha256'])))
