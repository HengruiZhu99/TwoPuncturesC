# Read-only scalar-window diagnostic

These artifacts diagnose saved states; they do not contain a new solve or
an accepted alternative initial-data state. The script reconstructs each
archive with its frozen Python and a native library selected by exact source
receipt equality. Physical h, M, K, Omega and all vector data are unchanged.

For the current prolate core, Omega is constant and the scalar baseline is
`phi0_old = 1 + F*(sqrt(Omega)*psi_seed - 1)`. F begins at r=.45 and is C6 at
its endpoints. The prolate patch extends to r=.53939, so the one-dimensional
radial taper crosses its radial and polar coordinates obliquely. The same
spherical taper endpoints already coincide with exterior-domain boundaries.

We define `delta = phi0_old - sqrt(Omega)*psi_seed` and inspect the
Chebyshev coefficients of `u_old + I(delta)`, where I is the existing core
Fourier/Chebyshev interpolation. This is a diagnostic representation shift.
The total physical field changes by `I(delta)-delta` between nodes; therefore
it is not an exact transfer and is not a substitute for solving new rows.

## Findings

For the 40x52, mmax4, shell N36/ell8 refinement01 state:

- The last four radial scalar coefficients correlate with delta at -0.8759.
  Relabeling reduces their Euclidean norm to 0.490 of the original; the last
  20 percent falls to 0.587. The last four polar coefficients are unchanged.
- The constant baseline `sqrt(.42/k)-1 = 1.037519` accounts for approximately
  94 percent of delta's high-radial tail norm. This is a representation cost,
  independent of singular puncture behavior.
- Interpolating delta alone gives a 0.24348 maximum normal-gradient error on
  the saved overlap probes, compared with the original 0.36080 core/shell
  mismatch. Their correlation is -0.94689. Its Laplacian interpolation error
  reaches 46.50.
- A nodal-matched relabeling, evaluated through the unchanged curved CTT
  operator, reduces Hmax at r=.50 from 15.27 to 3.56, at r=.52 from 16.11 to
  4.29, and at r=.535 from 10.54 to 1.87. These outer-core probes are outside
  the automatic composite switch .46; they diagnose patch/overlap closure,
  not the exported composite maximum. At r=.24 Hmax changes .210 to .0435.
- The earlier 28x36 state gives a similar radial-tail correlation (-.8775)
  and a tail norm ratio .529; its r=.52 selector changes 48.12 to 12.26.

The radial selectors use the same represented-field jets and curved CTT
operator as the solver. They are not independent ADM constraint validation.
The unchanged polar tail and remaining error are consistent with separate
puncture/cutoff resolution limitations, not evidence that the scalar split
alone will qualify the binary data.

## Recommended bounded next test

At the same resolution and geometry, move only the scalar baseline taper to
[.60, r0=.6402906611935943], leaving the physical metric/tensor/trace data
and narrow Wlog split unchanged. Extend the unattenuated native scalar sum
on the new support; do not substitute the bridge's zero scalar output after
the metric cutoff. Apply the analytic baseline difference when transferring
the saved unknown. Validate physical equality of that transfer to its
interpolation accuracy, JVP, overlap values and derivatives, and the same
independent ADM/off-grid selector point sets. Fixed nonlinear row weights
may change with the baseline but must not replace physical error criteria.

This is smaller and more causally targeted than shrinking the entire core
and increasing exterior angular order. If genuine metric-cutoff error
persists afterward, the proposed minor radius .38 (major .4305) with shell
inner radius .32 and ell12 remains a geometry-only follow-up.

## Reproduction

Run `audit.py --repository-root REPO --archive ARCHIVE --output OUT` with the
NumPy/SciPy environment. Archives used are `binary-focus-cap-one-sum-01`
and `binary-refinement-01` under `build-hyperboloidal`. Match source snapshots
and native bridge receipts; never load an old bridge ABI with a new library.
