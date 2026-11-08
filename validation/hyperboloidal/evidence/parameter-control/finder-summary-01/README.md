# Built-in FastFlow measurements before seed control

The corrected fine C6 archive is SHA256
`47a7f99ae8895259042483ba8b353057c844ae5e15c9e18bfc1b429fc96dcf70`.
Both holes are found independently about their prescribed puncture centers.
No reflection, axial, equal-mass, or equal-spin symmetry is imposed on the
surface expansion or the measurements.

| Initial-data grid | Surface lmax / Ntheta | Hole | Christodoulou mass | Coordinate-rotation chi | Expansion RMS |
|---|---|---:|---:|---:|---:|
| 56 x 72 | 32 / 40 | 0 | 0.16848933273113073 | 0.6849371232397448 | 9.77018265e-9 |
| 56 x 72 | 32 / 40 | 1 | 0.16848933273284594 | 0.6849371232257849 | 9.77020510e-9 |
| 56 x 72 | 36 / 48 | 0 | 0.16848933273117875 | 0.6849371232393520 | 9.55946533e-9 |
| 56 x 72 | 36 / 48 | 1 | 0.16848933273289418 | 0.6849371232253909 | 9.55946591e-9 |
| 48 x 62 | 32 / 40 | 0 | 0.16848937589393234 | 0.6849369539281588 | 9.49822085e-9 |
| 48 x 62 | 32 / 40 | 1 | 0.16848937589466983 | 0.6849369539221614 | 9.49822115e-9 |

These are unscaled physical code units. The targets are mass 1/6 and aligned
dimensionless spin 0.7 for each hole. Spin is the native integral
`S_i = integral K_ab phi_i^a s^b dA / (8 pi)`, with Cartesian coordinate rotation
fields about each fixed finder center. It is **not an approximate-Killing-vector
spin**. The prescribed K is zero throughout these horizon neighborhoods.
The reported mass is `sqrt(A/(16 pi) + 4 pi |S|^2/A)`, and chi is `|S|/M_H^2`.
All three spin components are preserved in the underlying reports.

The previous stalls are diagnosed, not hidden by changing the stopping gate.
On this corrected geometry, lmax12/Ntheta16 and lmax20/Ntheta24 stop above the
unchanged RMS 1e-8 gate at 2.5665e-7 and 2.1280e-7. Their retained standard-flow
harmonic residual is nearly zero while unresolved angular power remains.
Independent SciPy surface harmonics reproduce the L20 expansion within 5.8e-14;
Cartesian finite differences of the physical metric reproduce it within
5.6e-10. Increasing surface angular order resolves this represented structure.
No gauge, initial-data equations, layer, interpolation, or dissipation change
was made to obtain these horizons.

The optional native batch callback preserves the existing flow, quadrature,
ownership checks and pointwise ABI. The 32/40 surface has 3200 geometry points;
batching sends these in one callback per iteration. Exact displaced/rotated
Kerr, per-iteration batch/pointwise parity, and partial-budget handling pass in
`../fastflow-batch-01/tests.log`. The native files' preexisting bytes and diff
are retained in that directory's `before` subdirectory.

The authoritative two-hole baseline is
`../fine-baseline-l32-n40-accepted/horizons.json`; it aggregates two independent
hole receipts only after matching archive, source, native library and every
finder setting. Angular and grid comparison reports are
`../fine-angular-l36-n48-01/horizons.json` and
`../middle-angular-l32-n40-01/horizons.json`.
The middle C6 view changes configuration metadata only, preserving all arrays;
both horizons lie far inside the C6 overlap band.

Final qualification additionally requires the separately recorded independent
weighted-surface/oversampled-quadrature check. `../finder-qualification.json`,
when present, binds all report hashes and reports measured sensitivities.
Finite differences between resolutions are not rigorous error bounds, and
the initial qualification must not substitute for checks of final calibrated
data. No evolution or eccentricity assessment is included.
