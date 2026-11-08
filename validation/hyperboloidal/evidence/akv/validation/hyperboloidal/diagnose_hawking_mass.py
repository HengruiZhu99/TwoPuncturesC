"""Angularly resolved coordinate-sphere Hawking mass for a saved binary state."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_hawking import coordinate_sphere_hawking_mass


def diagnose(archive, output, radii=(.94, .97, .99), orders=(12, 24, 36)):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sampler = BinaryCTTSampler.from_archive(archive)
    report = dict(status='geometric-diagnostic-only-data-physically-unqualified',
        archive=str(Path(archive).resolve()), archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        configuration=sampler.archive_config, spheres=[], scri_limit=[])
    arrays = {}
    for radius in radii:
        rows = []
        for order in orders:
            row = coordinate_sphere_hawking_mass(sampler, radius, order, return_samples=True)
            samples = row.pop('samples')
            rows.append(row)
            if order == orders[-1]:
                key = f'r_{radius:.6f}'.replace('.', 'p')
                arrays.update({key+'_'+name: value for name, value in samples.items()})
        report['spheres'].append(dict(radius=float(radius), quadratures=rows,
                                     finest_quadrature_change=rows[-1]['hawking_mass']-rows[-2]['hawking_mass']))
    # In the exactly flat K=-3 collar with phi=1+Omega^3*w, the coordinate-
    # sphere Hawking limit is <8*w+Ahat_nn/2>. This retains angular data.
    for order in orders:
        samples = coordinate_sphere_hawking_mass(sampler, radii[-1], order, return_samples=True)['samples']
        n = samples['points']/radii[-1]
        free = sampler.conformal(n, patch='shell')
        if np.max(abs(free['h']-np.eye(3))) > 1e-13 or np.max(abs(free['K']+3)) > 1e-13:
            raise ValueError('scri coefficient mass formula requires the declared flat K=-3 collar')
        weights = samples['solid_angle_weights']/(4*np.pi)
        q = np.einsum('ni,nij,nj->n', n, free['Ahat'], n)
        scalar_piece = float(np.sum(weights*8*free['raw_scalar']))
        curvature_piece = float(np.sum(weights*q/2))
        report['scri_limit'].append(dict(ntheta=int(order), nphi=2*int(order)+1,
            mean_8w=scalar_piece, mean_half_radial_Ahat=curvature_piece,
            hawking_mass_limit=scalar_piece+curvature_piece))
        if order == orders[-1]:
            arrays.update(scri_directions=n, scri_solid_angle_weights=weights*4*np.pi,
                          scri_w=free['raw_scalar'], scri_radial_Ahat=q)
    report['interpretation'] = (
        'No spherical symmetry is assumed. Surface area, normals, mean curvature, and extrinsic-curvature expansions '
        'use the physical tensors and analytic first jets. For spherical CMC data q=2C/r^3, the relation is '
        'M=8w+C, not M=8w unless C=0. These masses do not certify a constraint-satisfying or calibrated binary.')
    root = Path(__file__).resolve().parents[2]
    files = [Path(__file__), root/'python/hyperboloidal_hawking.py', root/'python/hyperboloidal_binary_sampler.py']
    report['source_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    np.savez_compressed(output/'profiles.npz', **arrays)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--radii', nargs='+', type=float, default=[.94, .97, .99])
    parser.add_argument('--orders', nargs='+', type=int, default=[12, 24, 36])
    args = parser.parse_args()
    result = diagnose(args.archive, args.output, tuple(args.radii), tuple(args.orders))
    print(json.dumps(dict(spheres=result['spheres'], scri_limit=result['scri_limit']), indent=2))
