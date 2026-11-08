"""Collect completed axis-correction evidence into a new immutable bundle.

Collection excludes bulky reproducible N12 raw field dumps and redundant
successful-solve checkpoints. Every omission is named and hashed. The previous
sealed curved-binary evidence is referenced without modification.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def collect(root, destination):
    stage = root / 'build-hyperboloidal/axis-fix'
    for size in ('40x52', '48x62', '56x72'):
        run = stage / ('vector-' + size)
        observation = stage / ('vector-validation-' + size + '-01')
        assert (run / 'solution.npz').is_file() and (run / 'report.json').is_file()
        assert json.loads((observation / 'completion.json').read_text())['source_unchanged']
    assert json.loads((stage / 'vector-fine-coupled-n12-01/launch-receipt.json').read_text())['status'] == 'completed'
    assert (stage / 'vector-refinement-figure-01/figure-provenance.json').is_file()
    destination.mkdir(parents=True, exist_ok=False)
    omitted, copied = [], {}
    sources = [stage, root / 'build-hyperboloidal/axis-collocation-causal-audit',
               root / 'build-hyperboloidal/axis-manufactured-audit',
               root / 'build-hyperboloidal/scalar-axis-regression']
    for directory in sources:
        for source in sorted(directory.rglob('*')):
            if not source.is_file() or '__pycache__' in source.parts:
                continue
            relative = source.relative_to(root)
            reason = None
            if 'validation-baseline' in source.relative_to(directory).parts:
                reason = 'Already sealed original baseline: see baseline-reference.json'
            elif source.name == 'checkpoint.npz':
                reason = 'Redundant checkpoint of a completed solve; final solution and history retained'
            elif source.suffix == '.bin' or source.name == 'coupled-initial-probe':
                reason = 'Reproducible N12 raw field dump/executable; complete launch, source, configuration and hash receipts retained'
            elif source.name == 'solution.npz' and 'vector-fine-coupled-n12-01' in source.parts:
                reason = 'Identical to vector-56x72/smooth-export-01/solution.npz'
                assert sha(source) == sha(stage / 'vector-56x72/smooth-export-01/solution.npz')
            record = dict(path=str(relative), bytes=source.stat().st_size, sha256=sha(source))
            if reason:
                omitted.append(dict(record, reason=reason))
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            assert sha(target) == record['sha256']
            copied[str(relative)] = record
    scripts = ['audit_core_axis.py', 'compare_core_axis.py', 'check_core_axis_plan.py',
               'freeze_core_axis_runtime.py', 'plot_core_axis.py', 'package_axis_fix.py',
               'run_binary.py', 'prepare_binary_export.py', 'audit_coupled_initial.py', 'export_coupled_initial.cpp',
               'audit_evolution_scri.py', 'validate_binary.py', 'scan_binary.py']
    tests = ['test_hyperboloidal_binary_core.py', 'test_hyperboloidal_binary_solver.py',
             'test_hyperboloidal_binary_transfer.py',
             'test_hyperboloidal_prolate_focus.py', 'test_hyperboloidal_axis_cusp.py']
    for relative in ([Path('validation/hyperboloidal') / p for p in scripts] +
                     [Path('tests') / p for p in tests] +
                     [Path('docs') / name for name in ('HYPERBOLOIDAL_AXIS_FIX.md',
                       'HYPERBOLOIDAL_BINARY.md', 'HYPERBOLOIDAL_CURVED_MATH.md')] +
                     [Path(p) for p in ('Makefile.hyperboloidal', 'src/PunctureKrylov.c',
                       'src/PunctureKrylov_controller.inc', 'include/PunctureKrylov.h',
                       'build-hyperboloidal/libHyperboloidalKrylov.dylib')] +
                     [Path('validation/hyperboloidal/configurations') /
                      ('curved-binary-axis-' + level + '.json')
                      for level in ('coarse', 'middle', 'fine')]):
        source, target = root / relative, destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[str(relative)] = dict(path=str(relative), bytes=source.stat().st_size, sha256=sha(source))
    old_manifest = stage / 'validation-baseline/manifest.json'
    shutil.copy2(old_manifest, destination / 'baseline-manifest.json')
    baseline = json.loads(old_manifest.read_text())
    references = {}
    for name in ('coarse/parent-solution.npz', 'fine-reference/parent-solution.npz'):
        record = baseline['files'][name]
        source = Path(record['source'])
        assert sha(source) == record['sha256']
        references[name] = dict(record, sealed_repository_path=str(source.relative_to(root)))
    (destination / 'baseline-reference.json').write_text(json.dumps(dict(
        qualification='Referenced pre-axis evidence remains sealed and unchanged; raw baseline arrays need not be duplicated.',
        archives=references, original_manifest_sha256=sha(old_manifest)), indent=2) + '\n')
    (destination / 'collection-receipt.json').write_text(json.dumps(dict(
        status='collected-completed-evidence-not-physical-acceptance',
        source_root=str(root), copied_sources=copied, omitted_files=omitted,
        qualification='Checkpoint/raw-output omissions are explicit; scientific failures and unqualified controls are preserved.'), indent=2) + '\n')
    print(json.dumps(dict(copied_files=len(copied), omitted_files=len(omitted), destination=str(destination))))


def seal(destination):
    files = {}
    for p in sorted(destination.rglob('*')):
        if p.is_file() and p != destination / 'manifest.json':
            files[str(p.relative_to(destination))] = dict(bytes=p.stat().st_size, sha256=sha(p))
    result = dict(status='sealed-reproducible-evidence-not-binary-acceptance',
                  file_count=len(files), total_bytes=sum(x['bytes'] for x in files.values()), files=files)
    (destination / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    assert all(sha(destination / rel) == rec['sha256'] for rel, rec in files.items())
    print(json.dumps({k: result[k] for k in ('status', 'file_count', 'total_bytes')}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository-root', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seal', action='store_true')
    args = p.parse_args()
    if args.seal:
        seal(args.output)
    else:
        collect(args.repository_root.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
