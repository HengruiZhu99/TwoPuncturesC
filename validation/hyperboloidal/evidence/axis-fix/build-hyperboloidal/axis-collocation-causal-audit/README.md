# Near-axis core error: radial interpolation pollution

This frozen-state diagnostic uses the original fine rational companion archive. It changes neither runtime source nor physical free data and runs no nonlinear solve. The sampled CTT residual is complete and coupled; angular projection is examined only after recording the unprojected Cartesian residual.

## Decisive row/midpoint control

Eight radial rows have positive-axis coordinates .368875–.496044. The first four polar rows adjacent to each ordinary axis, their computational-coordinate midpoints, and the exact axes are sampled at all 33 azimuths. Radial midpoints are inserted between the same eight rows.

| Radial location | Polar location | Maximum physical momentum norm |
|---|---|---:|
| Native row | Native row | 5.03e−12 |
| Native row | Polar midpoint | 8.10e−7 |
| Native row | Exact axis | 7.80e−7 |
| Radial midpoint | Native polar row | .0149253 |
| Radial midpoint | Polar midpoint | .0196143 |
| Radial midpoint | Exact axis | .00126613 |

The leading defect is radial between-row interpolation, concentrated near the polar endpoints. It is not a failure to impose a separate ordinary-axis boundary condition. The larger newly sampled peak at (-.37665795,.00594057,0) is independently reproduced by four Cartesian ADM spacings: .01961432936→.01961433708. It is below the existing shell inner radius .4; moving the export handoff within the current overlap cannot remove the whole defect.

## Alternatives excluded by direct controls

- The native `field_jets` path and arbitrary-point sampler agree in physical momentum to 8.0e−15 at the inspected collocation rows.
- Independent differentiation in tensor-product Chebyshev coefficient space agrees with the interpolate-nodal-derivatives path to 1.05e−12 in physical momentum, including the previously identified peak. The off-grid residual is therefore not a derivative interpolation implementation mismatch.
- Increasing azimuthal observation from 33 to 67 points changes the weighted retained residual by 4.86e−15. The unprojected physical momentum remains about 5e−12 on those meridional rows. Angular aliasing and Fourier row normalization do not explain this layer.
- Cartesian vector components use the correct ordinary-axis factors q^|m|. Different helicity factors would apply to cylindrical components, not these Cartesian components. No unsupported axis parity condition is introduced.

At the new peak, covariant M_x contributions are prescribed seed −9.65e−5, fixed analytic W0 −.028865, and numerical W correction −.191827, summing −.220788. The defect is in the represented correction inside the constant-Omega, K=0 region, before the outer metric taper.

## Existing constrained numerator basis: causal control

Re-express m=0,±1 unknowns using the existing optional D-denominator basis, D=(r_plus r_minus)/b². Nodal numerators are multiplied by D, preserving field values at collocation points before rounding. This changes the off-grid interpolant and its derivatives. A separate, documented low-degree lift enforces the existing focus numerator value/wedge conditions; the unlifted and lifted cases are both retained.

| Diagnostic | Legacy | Raw numerator control | Focus-lifted control |
|---|---:|---:|---:|
| Radial-mid/polar-mid momentum maximum | .0196143 | .000720355 | .000726152 |
| Native radial/polar momentum maximum | 5.03e−12 | .00240533 | .00238431 |
| m=1 radial last 4 coefficient norm | 1.11743 | .00285804 | .00285804 |
| m=1 polar last 4 coefficient norm | .927279 | .000264170 | .000264170 |

The off-grid improvement is strong but does **not** yield solved data: collocation residuals are introduced and require a new coupled solve. The raw off-grid W change is .002282; after the focus lift it is .009302. The corresponding phi changes are 8.8e−9 and 5.2e−7. Constraint defects and lift amplitudes are fully reported.

Absolute coefficient tails are representation-dependent. Normalized by each representation's full m=1 vector coefficient norm, radial and polar last 4 fractions still improve by about 68× and 611×. This supports puncture-corner regularity as the source of global low-mode interpolation pollution. It supports a controlled retry of the existing constrained-low-mode option with the current fixed physical data; it does not prove that option will converge before solving and repeating independent checks.

## Evidence and reproduction

- `fine01/report.json`, `profiles.npz`: complete native-row, angular oversampling, crossed row/midpoint, source and coefficient-tail diagnostics.
- `reexpression01/report.json`, `profiles.npz`: original/raw/lifted representation controls and independent observation of the original maximum.
- `audit_rows.py`, `audit_reexpression.py`: reproduction drivers; each completed directory contains a script snapshot.
- `source_snapshot/hyperboloidal_binary_sampler.py`: frozen actual sampler, with dependency snapshot/native library hashes in the reports.

Run with `--repository-root REPO --archive REPO/build-hyperboloidal/binary-rational-refinement-01 --output NEW_DIRECTORY`. The re-expression driver reads the completed sibling `fine01` point set, so it does not adapt the probes to favor the new representation. These are bounded causal controls, not global error bounds or a replacement for resolution convergence.
