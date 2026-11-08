"""Preserve the bounded AKV campaign separately from the coordinate-spin baseline.

The final index binds the completed scientific checks. Historical paths in
reports are retained verbatim; relocation must use a separate writable copy.
This collector performs no solves, horizon searches or evolution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(root, destination, index_path):
    index = json.loads(index_path.read_text())
    if index.get('status') != 'completed-bounded-initial-data-validation':
        raise ValueError('completed final validation index required')
    for item in index['receipts'].values():
        if sha(root / item['path']) != item['sha256']:
            raise ValueError('changed final receipt: ' + item['path'])
    stage = root / 'build-hyperboloidal/akv'
    calibration = json.loads((stage / 'calibration-01/report.json').read_text())
    if calibration['status'] != 'converged' or calibration['source_changes']:
        raise ValueError('source-stable completed calibration required')
    final = json.loads((root / index['receipts']['horizon_qualification']['path']).read_text())
    if not final['qualified'] or not final['targets_satisfied'] or not final['targets_required']:
        raise ValueError('final independent measurement and target qualification required')
    destination.mkdir(parents=True, exist_ok=False)
    copied, omitted = {}, []

    def copy(source):
        relative = source.relative_to(root)
        record = dict(path=str(relative), bytes=source.stat().st_size, sha256=sha(source))
        reason = None
        if source.name == 'checkpoint.npz' and (source.parent / 'solution.npz').is_file():
            if sha(source) == sha(source.parent / 'solution.npz'):
                reason = 'Byte-identical checkpoint; final solved archive retained'
        if '.horizon_ylm_' in source.name:
            reason = 'Bulky per-iteration harmonic text; final coefficients and scalar histories retained'
        elif source.name.startswith('hole-') and source.name.endswith('.iterations.jsonl'):
            reason = 'Per-iteration surface stream; final coefficients, scalar history and reports retained'
        if reason:
            omitted.append(dict(record, reason=reason))
            return
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != record['sha256']:
            raise ValueError('copy mismatch: ' + str(relative))
        copied[str(relative)] = record

    for name in ('akv', 'akv-module-tests-01', 'akv-analytic-check-01', 'akv-mode-audit-unit-01'):
        for source in sorted((root / 'build-hyperboloidal' / name).rglob('*')):
            if source.is_file() and '__pycache__' not in source.parts:
                copy(source)
    sources = list((root / 'python').glob('hyperboloidal*.py'))
    sources += [root / 'validation/hyperboloidal' / name for name in (
        'control_binary_parameters.py', 'measure_binary_akv.py', 'measure_binary_horizons.py',
        'compare_akv_modes.py', 'qualify_akv_measurements.py', 'run_binary.py',
        'diagnose_bondi.py', 'diagnose_hawking_mass.py', 'package_akv.py')]
    sources += list((root / 'tests').glob('test_hyperboloidal*akv*.py'))
    sources += [root / 'tests/test_hyperboloidal_parameter_control_cli.py',
                root / 'docs/HYPERBOLOIDAL_AKV.md',
                root / 'validation/hyperboloidal/configurations/curved-binary-akv-calibrated.json']
    for source in sorted(sources):
        copy(source)
    baseline = root / 'validation/hyperboloidal/evidence/parameter-control/manifest.json'
    (destination / 'collection-receipt.json').write_text(json.dumps(dict(
        status='collected-completed-bounded-evidence', source_root=str(root),
        final_index=dict(path=str(index_path.relative_to(root)), sha256=sha(index_path)),
        preserved_coordinate_baseline=dict(path=str(baseline.relative_to(root)), sha256=sha(baseline),
                                           git_commit='22deb2d6e10f99e0cbc13badeebd9dd02cd6f6ca'),
        copied_sources=copied, omitted_files=omitted,
        qualification='No evolution or production-readiness claim; failures and final arrays retained.'
    ), indent=2) + '\n')
    return len(copied), len(omitted)


def seal(destination):
    manifest = destination / 'manifest.json'
    if manifest.exists():
        raise FileExistsError('refusing to reseal an existing immutable bundle')
    if not (destination / 'collection-receipt.json').is_file():
        raise ValueError('collect and document the completed evidence before sealing')
    files = {str(p.relative_to(destination)): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(destination.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    manifest.write_text(json.dumps(dict(status='sealed-bounded-akv-evidence', files=files,
        file_count=len(files), total_bytes=sum(row['bytes'] for row in files.values())), indent=2) + '\n')
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--final-index', type=Path)
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal:
        print(json.dumps(dict(sealed_files=seal(args.output.resolve()))))
    else:
        if args.final_index is None:
            parser.error('--final-index is required when collecting')
        count, omitted = collect(args.repository_root.resolve(), args.output.resolve(), args.final_index.resolve())
        print(json.dumps(dict(copied_files=count, omitted_files=omitted)))


if __name__ == '__main__':
    main()
