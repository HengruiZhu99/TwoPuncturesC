# Independent fixed-surface angular qualification

`report.json` has `status="complete"` and `qualified=true`. This qualifies the
reported angular integration and expansion tests on the **fixed saved geometry**;
it does not qualify continuum elliptic accuracy, an approximate Killing vector
spin, or the final parameter-controlled state.

The observer uses SciPy complex harmonics and analytic angular derivatives,
independently of the native Wigner-sum evaluation. Cartesian level-set derivatives
give the unit normal, mean curvature, and outgoing expansion. The physical induced
metric supplies the area measure. Spin is the native coordinate-rotation integral
about each saved finder center, without a tangent projection. All nonspherical
coefficients are retained.

Both accepted L32 surfaces pass the expansion RMS threshold of `1e-8` on their
original 40-by-80 quadrature and independent 48-by-96 and 64-by-128 quadratures.
The largest native-versus-independent pointwise expansion discrepancy is
`6.76e-14`. Area, mass, and dimensionless spin changes under quadrature refinement
are at roundoff. The two accepted L36 surfaces also pass on their native
48-by-96 quadrature with independent expansion RMS about `9.55947e-9`.

The additional tangent-projected coordinate rotation integral changes each
`S_z` by about `2.06361e-6`. This is a convention sensitivity, not integration
error and not an AKV measurement. The controller target convention is unchanged.

Reproduce from the repository root with the recorded SciPy environment:

```sh
/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python build-hyperboloidal/parameter-control/fine-weighted-surface-audit-01/audit.py
```

The script loads the geometry source snapshot and native seed library recorded
by the accepted finder run; it performs no solve or flow iteration. Input archive,
trial, result, library, observer, and loaded geometry module hashes are recorded.
The original arrays are stored alongside the report as compressed NPZ files.
