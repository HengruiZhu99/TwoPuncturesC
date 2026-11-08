"""Prepare a new immutable bounded validation context for selected AKV data.

No elliptic solve, horizon iteration, RHS, or evolution is performed. This
copies existing native bytes and verifies a fresh plan against the baseline
physical positions without bypassing the new free-data invariant.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', type=Path, required=True)
    middle_group = p.add_mutually_exclusive_group(required=True)
    middle_group.add_argument('--middle-archive', type=Path)
    middle_group.add_argument('--planned-middle-core', type=int, nargs=2,
                              metavar=('RADIAL', 'POLAR'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[3]
    controller = read(args.controller)
    if controller['status'] != 'converged' or controller.get('source_changes'):
        raise ValueError('A completed source-stable AKV calibration is required')
    if controller['spin_definition'] != 'cook-whiting-akv':
        raise ValueError('This preparation is explicitly for AKV-calibrated data')
    fine = Path(controller['selected_archive']).resolve()
    if sha(fine) != controller['selected_archive_sha256']:
        raise ValueError('Selected archive bytes differ from the controller receipt')
    records = []
    inputs = [('fine', fine)]
    if args.middle_archive:
        inputs.insert(0, ('middle', args.middle_archive.resolve()))
    for level, archive in inputs:
        meta = read(archive.parent / 'report.json')
        if meta.get('status') != 'converged' or meta.get('source_changes_during_run'):
            raise ValueError('Both elliptic solves must have completed with stable sources')
        snapshot = archive.parent / 'source_snapshot'
        for name, expected in meta['implementation_sha256'].items():
            if sha(snapshot / name) != expected:
                raise ValueError('Snapshot mismatch: ' + str(snapshot / name))
        with np.load(archive, allow_pickle=False) as z:
            configuration = json.loads(str(z['configuration'].item()))
        records.append(dict(level=level, archive=str(archive), archive_sha256=sha(archive),
                            snapshot=str(snapshot), metadata=meta, configuration=configuration))
    if len(records) == 2 and records[0]['metadata']['implementation_sha256'] != records[1]['metadata']['implementation_sha256']:
        raise ValueError('Middle/fine implementation snapshots must match')
    for r in records:
        for name, expected in r['metadata']['implementation_sha256'].items():
            key = 'python/' + name
            if name.startswith('hyperboloidal_') and controller['source_sha256'].get(key) != expected:
                raise ValueError('Snapshot does not match the calibrated runtime: ' + key)

    baseline = root / 'build-hyperboloidal/parameter-control'
    old_runtime = baseline / 'final-validation-runtime-01'
    old_receipt = read(old_runtime / 'freeze-receipt.json')
    for relative, expected in old_receipt['files'].items():
        if sha(old_runtime / relative) != expected:
            raise ValueError('Baseline runtime changed: ' + relative)
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = args.output / 'runtime'
    shutil.copytree(old_runtime, runtime, ignore=shutil.ignore_patterns('__pycache__'))
    (runtime / 'freeze-receipt.json').unlink()
    for path in Path(records[-1]['snapshot']).glob('hyperboloidal_*.py'):
        shutil.copy2(path, runtime / 'python' / path.name)
    scripts = ['audit_core_axis.py', 'check_core_axis_plan.py', 'compare_core_axis.py']
    for name in scripts:
        shutil.copy2(root / 'validation/hyperboloidal' / name,
                     runtime / 'validation/hyperboloidal' / name)
    library = next((runtime / 'build-hyperboloidal/hispid-bridge').glob('*.so'))
    if any(r['metadata']['native_bridge_sha256'] != sha(library) for r in records):
        raise ValueError('The copied existing native library does not match the solves')

    configs = []
    if args.planned_middle_core:
        planned = json.loads(json.dumps(records[-1]['configuration']))
        planned['core']['radial_points'], planned['core']['polar_points'] = args.planned_middle_core
        path = args.output / 'planned-middle-configuration.json'
        write(path, planned); configs.append(str(path.resolve()))
    for record in records:
        path = args.output / (record['level'] + '-configuration.json')
        write(path, record['configuration']); configs.append(str(path.resolve()))
    plan = args.output / 'shared-plan'
    audit = runtime / 'validation/hyperboloidal/audit_core_axis.py'
    subprocess.run([sys.executable, str(audit), 'prepare', '--configurations', *configs,
                    '--output', str(plan)], check=True)
    subprocess.run([sys.executable, str(runtime / 'validation/hyperboloidal/check_core_axis_plan.py'),
                    '--plan', str(plan), '--runtime-root', str(runtime),
                    '--output', str(plan / 'geometric-check.json')], check=True)
    baseline_points = baseline / 'final-shared-plan-01/points.npz'
    with np.load(plan / 'points.npz', allow_pickle=False) as new, np.load(baseline_points, allow_pickle=False) as old:
        if not np.array_equal(new['points'], old['points']) or not np.array_equal(new['families'], old['families']):
            raise ValueError('Final validation positions differ from the baseline point set')
        point_count = len(new['points'])
    files = {str(path.relative_to(runtime)): sha(path) for path in runtime.rglob('*')
             if path.is_file() and '__pycache__' not in path.parts}
    commands = {}
    for record in records:
        commands[record['level']] = [sys.executable, str(audit.resolve()), 'run',
            '--archive', record['archive'], '--plan', str(plan.resolve()),
            '--runtime-root', str(runtime.resolve()), '--output',
            str((args.output / ('constraints-' + record['level'])).resolve()), '--seconds', '360']
    receipt = dict(status='prepared-new-frozen-observer-context',
        controller=str(args.controller.resolve()), controller_sha256=sha(args.controller),
        archives=[{k: r[k] for k in ('level', 'archive', 'archive_sha256')} for r in records],
        planned_middle_core=args.planned_middle_core,
        runtime_source_sha256=files, native_library_sha256=sha(library),
        baseline_runtime_receipt_sha256=sha(old_runtime / 'freeze-receipt.json'),
        baseline_point_archive_sha256=sha(baseline_points), shared_point_archive_sha256=sha(plan / 'points.npz'),
        points=point_count, baseline_positions_and_families_identical=True,
        commands=commands, script_sha256=sha(__file__), evolution_steps=0, rhs_calls=0,
        qualification='Preparation and source/plan checks only; no new physical acceptance.')
    write(args.output / 'preparation-receipt.json', receipt)
    print(json.dumps(dict(status=receipt['status'], points=point_count, commands=commands), indent=2))


if __name__ == '__main__':
    main()
