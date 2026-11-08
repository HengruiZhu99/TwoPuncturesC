"""Freeze a tested current runtime for bounded archive observation.

This copies source and an existing source-matched native bridge. It neither
builds nor runs a solver, and refuses to replace an existing snapshot.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import shutil


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository-root', type=Path, required=True)
    p.add_argument('--bridge-receipt', type=Path, required=True)
    p.add_argument('--bridge-library', type=Path, required=True)
    p.add_argument('--test-log', action='append', default=[], type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = args.repository_root.resolve()
    receipt = json.loads(args.bridge_receipt.read_text())
    for rel, expected in receipt['sources'].items():
        if sha(root / rel) != expected:
            raise ValueError(f'Native receipt mismatch: {rel}')
    files = list(root.glob('python/hyperboloidal*.py'))
    files += [root / rel for rel in receipt['sources']]
    files += [root / 'validation/hyperboloidal' / name for name in
              ('prepare_binary_export.py', 'scan_binary.py', 'validate_binary.py')]
    files += [args.bridge_receipt.resolve(), args.bridge_library.resolve()]
    files = sorted(set(files))
    before = {str(f.relative_to(root)): sha(f) for f in files}
    args.output.mkdir(parents=True, exist_ok=False)
    for source in files:
        destination = args.output / source.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    assert before == {str(f.relative_to(root)): sha(f) for f in files}, 'Source changed during freeze'
    assert all(sha(args.output / rel) == value for rel, value in before.items())
    tests = []
    for log in args.test_log:
        destination = args.output / 'dated-test-receipts' / log.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, destination)
        tests.append(dict(source=str(log.resolve()), path=str(destination.relative_to(args.output)),
                          sha256=sha(log), bytes=log.stat().st_size))
    result = dict(status='frozen-runtime-for-observation',
                  created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  repository_root=str(root), files=before, test_logs=tests,
                  bridge_library_sha256=sha(args.bridge_library),
                  source_stable_during_copy=True,
                  qualification='Copied dated test logs retain their original scope; this freeze is not a test rerun or physical acceptance.',
                  script_sha256=sha(__file__))
    (args.output / 'freeze-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(files=len(files), runtime=str(args.output.resolve()),
                          bridge_library_sha256=result['bridge_library_sha256'])))


if __name__ == '__main__':
    main()
