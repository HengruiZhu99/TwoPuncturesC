"""Create an explicitly blended export view of unchanged solved coefficients.

This is postprocessing, not a new elliptic solve or an acceptance gate.
The actual automatic export requires independent constraint validation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hyperboloidal_binary_sampler import BinaryCTTSampler


def prepare(archive, output, blend_radii=(.41, .49)):
    archive, output = Path(archive).resolve(), Path(output)
    if output.exists():
        raise FileExistsError('export output must be new')
    with np.load(archive, allow_pickle=False) as saved:
        arrays = {name: np.array(saved[name]) for name in saved.files}
    configuration = json.loads(str(arrays['configuration'].item()))
    parent_configuration = json.loads(json.dumps(configuration))
    configuration['sampling'] = dict(configuration.get('sampling', {}),
                                      blend_radii=list(map(float, blend_radii)))
    # Validate geometry and sampling bounds before creating an output receipt.
    sampler = BinaryCTTSampler.from_archive(archive, config=configuration)
    arrays['configuration'] = np.array(json.dumps(configuration))
    output.mkdir(parents=True)
    destination = output/'solution.npz'
    np.savez_compressed(destination, **arrays)
    coefficient_identity = {}
    with np.load(archive, allow_pickle=False) as before, np.load(destination, allow_pickle=False) as after:
        for name in before.files:
            if name == 'configuration':
                continue
            if not np.array_equal(before[name], after[name]):
                raise RuntimeError('export preparation changed a numerical array')
            coefficient_identity[name] = dict(shape=list(after[name].shape), dtype=str(after[name].dtype),
                sha256=hashlib.sha256(np.ascontiguousarray(after[name]).tobytes()).hexdigest())
    root = Path(__file__).resolve().parents[2]
    files = list((root/'python').glob('hyperboloidal*.py'))+[Path(__file__).resolve(),
        root/'validation/hyperboloidal/validate_binary.py', root/'validation/hyperboloidal/scan_binary.py']
    files += [root/name for name in (sampler.free_data.source_hashes or {})]
    import hyperboloidal_cpu as cpu
    cpu_backend = cpu.provenance()
    files += [root/name for name in cpu_backend.get('sources', {})]
    hashes = {}
    for source in sorted(set(files)):
        relative = source.relative_to(root)
        target = output/'source_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        hashes[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
    report = dict(status='prepared-export-not-yet-physically-qualified', cpu_backend=cpu_backend,
        parent_archive=str(archive), parent_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        archive=str(destination.resolve()), archive_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        parent_configuration=parent_configuration, configuration=configuration,
        unchanged_numerical_arrays=coefficient_identity, source_sha256=hashes,
        native_bridge_sha256=hashlib.sha256(Path(sampler.free_data.library_path).read_bytes()).hexdigest(),
        operation='C6 partition-of-unity of total phi/W and coherent analytic baselines; Ahat reconstructed from total W derivatives; shared h/K/Omega unchanged',
        nonlinear_solve='none; original coefficients are bit-identical',
        qualification='validate the automatic blended export, including band extrema and endpoint/join-crossing stencils; explicit patch bounds alone are insufficient')
    (output/'export-receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blend-radii', type=float, nargs=2, default=(.41, .49))
    args = parser.parse_args()
    result = prepare(args.archive, args.output, args.blend_radii)
    print(json.dumps({key: result[key] for key in ('status', 'archive', 'archive_sha256')}, indent=2))
