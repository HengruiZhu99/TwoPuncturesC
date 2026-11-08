# Bounded AKV calibration evidence

This bundle preserves the normalized Cook–Whiting AKV measurements and one
accepted initial-data parameter correction. The built-in FastFlow finder
supplies both independently found surfaces; no axisymmetry or inter-hole
average is imposed. There were no evolution steps or initial-RHS calls.
The [coordinate-spin baseline](../parameter-control/README.md) remains unchanged.

The fixed reporting mass unit is M0=1/3 in the original code units. Targets
are M_A/M0=M_B/M0=1/2 and signed chi_A=chi_B=.7. The code configuration,
compact chart, orbital momenta, slicing and layer retain their original units.
Only the two seed masses and aligned seed spins were calibrated; dividing by
the measured mass sum is never used to hide the mass residual.

| Component | M_H/M0 | Signed AKV chi |
| --- | ---: | ---: |
| Positive x | .5000001935720416 | .6999997126393296 |
| Negative x | .5000001935719752 | .6999997126395145 |

These digits record the fixed-resolution measurements, not their accuracy.
The maximum target residual is 3.87144e-7, against a declared 1e-5 tolerance.
Middle/fine core-grid changes are 2.47125e-7 in mass relative to its component
target and 2.04375e-7 in chi. The ten-times-sensitivity operational tolerance
floor is 2.47125e-6; it is not a rigorous error bound. Angular charge changes
are much smaller. The enlarged-space AKV residual remains nonzero.

`build-hyperboloidal/akv/final-acceptance-index.json` binds the completed
checks. Its linked receipts include final horizon/target qualification,
same-surface coordinate-spin comparison, rotated and affine-coordinate Kerr
controls, eigenfunction and weak-residual audits, and the common 32,353-point
constraint/scri/Bondi comparison. All seven final negative controls reject.
The current eight AKV unit tests and fifteen controller tests pass.

The selected fine state is
`build-hyperboloidal/akv/calibration-01/evaluation-01/solve/solution.npz`, SHA-256
`5f12381a4a06d5712f42ed58737dd8020a5a263c85de8a350e9b8bbc7c720f3b`.
The matched middle state is
`build-hyperboloidal/akv/final-middle-48x62-01/solution.npz`, SHA-256
`da7eb22afe7fc3b4ea43afbd19dcd0c5c42acf5c8a5484ef9319ea3d849f3d3c`.
The exact [accepted configuration](../../configurations/curved-binary-akv-calibrated.json)
is also available outside the bundle.

Run `python3 verify_manifest.py` in this directory to check every retained
file. Exact bounded command arguments, environment details and frozen sources
are under `build-hyperboloidal/akv/`. The initial qualifier's exact source is
retained separately from the final qualifier, whose last negative test checks
a deliberately incorrect target. The bulk and measurement runtime did not
change during the completed solves or measurements.

Historical absolute paths are preserved in reports. A relocated replay must
provide matching archive contexts, source snapshots and native ABI receipts;
an NPZ alone is insufficient. Use a separate writable copy and new output
directories. The manuscript's reproduction records, including the unchanged
native FastFlow dependency snapshot and the new AKV source overlay, are in
[the paper repository](https://github.com/HengruiZhu99/hyperboloidal/tree/main/initial-data/reproduction).
The optional native finder requires an externally configured Kokkos build.

`collection-receipt.json` hashes every copied source and names every omission.
Large per-iteration native harmonic dumps, unused surface streams and identical
successful checkpoints are omitted; final surface coefficients, scalar
histories, solved arrays, failed development checks and source receipts remain.

See the [AKV method note](../../../../docs/HYPERBOLOIDAL_AKV.md) for the
potential-averaged period normalization, sign/axis conventions and refusal of
degenerate or nonpositive-curvature cases. Constraint values are sampled
actual-export maxima, not volume norms; forced-patch controls remain separate.
Two core resolutions do not establish an asymptotic convergence order. The
Bondi quantities use the stated fixed collar and cut, and these tests do not
establish full scri regularity, production evolution or orbital eccentricity.
