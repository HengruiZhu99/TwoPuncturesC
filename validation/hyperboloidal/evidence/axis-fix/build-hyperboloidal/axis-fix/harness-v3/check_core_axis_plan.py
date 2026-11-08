"""Check declared radial/polar coverage against the frozen production grid map.

No fields are evaluated. Cartesian positions are independently inverted using
their distances to the two foci and compared with native mapped roots/midpoints.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--runtime-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.runtime_root / 'python'))
    import hyperboloidal_prolate as native
    meta = json.loads((args.plan / 'plan.json').read_text())
    with np.load(args.plan / 'points.npz', allow_pickle=False) as z:
        xyz, labels = z['points'], z['families']
    b = meta['puncture_half_separation']
    plus = np.linalg.norm(xyz - [b, 0, 0], axis=1)
    minus = np.linalg.norm(xyz + [b, 0, 0], axis=1)
    xi = (plus + minus) / (2*b)
    eta = (minus - plus) / (2*b)
    t = (xi - 1) / (xi + 1)
    tm, er, em = [], [], []
    for config in meta['configurations']:
        c = config['core']
        # Only native map methods are needed; avoid allocating field operators.
        grid = native.ProlatePunctureGrid.__new__(native.ProlatePunctureGrid)
        grid.radial_stretch, grid.polar_stretch = c['radial_stretch'], c['polar_stretch']
        outer_xi = np.hypot(b, c['transverse_radius']) / b
        grid.tmax = (outer_xi - 1) / (outer_xi + 1)
        s = native._roots(c['radial_points'], 0., 1.)[0]
        z = native._roots(c['polar_points'], -1., 1.)[0]
        zm = np.r_[(-1 + z[0])/2, (z[:-1] + z[1:])/2, (z[-1] + 1)/2]
        tm.extend(grid._radial_map((s[:-1] + s[1:])/2)[0])
        er.extend(grid._polar_map(z)[0])
        em.extend(grid._polar_map(zm)[0])

    def mismatch(values, reference):
        return float(np.max(np.min(np.abs(values[:, None] - np.asarray(reference)[None]), axis=1)))

    checks = {}
    for family in ('radial_mid_native_polar', 'radial_mid_polar_mid',
                   'radial_mid_fixed_angle'):
        checks[family + '_native_radial_map_error'] = mismatch(t[labels == family], tm)
    checks['native_polar_root_error'] = mismatch(eta[labels == 'radial_mid_native_polar'], er)
    checks['native_polar_midpoint_error'] = mismatch(eta[labels == 'radial_mid_polar_mid'], em)
    checks['fixed_radius_polar_midpoint_error'] = mismatch(eta[labels == 'fixed_r_polar_mid'], em)
    assert max(checks.values()) < 3e-14, checks
    assert np.all(np.isfinite(xyz)) and min(plus.min(), minus.min()) > 1e-6
    for family in np.unique(labels):
        assert np.any(xyz[labels == family, 0] < 0) and np.any(xyz[labels == family, 0] > 0)
    report = dict(status='passed-geometric-plan-check', points=len(xyz),
                  checks=checks, both_signs_each_family=True,
                  plan_sha256=hashlib.sha256((args.plan / 'points.npz').read_bytes()).hexdigest(),
                  native_map_source_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  qualification='Only declared probe geometry and native map agreement; no PDE or solution validation.')
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
