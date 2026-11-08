# Actual C6 export: unresolved ordinary-axis momentum layer

**The refined state is not qualified by the current constraint evidence.** The C6 sampler fixes the hard core/shell discontinuity, and generic probe errors decrease, but a targeted check exposes a narrow momentum-error layer just off the ordinary prolate axis. Its maximum decreases only from 0.02196914 to 0.01445860 between the two resolutions. This is finite matched evidence, not a global-convergence claim.

All numbers are **unscaled physical code units**: Hamiltonian H and momentum norm sqrt(gamma^ij M_i M_j). No M0² multiplier is used.

## Actual implementation and frozen provenance

These audits call the actual `BinaryCTTSampler` with explicit `blend_radii=(.41,.49)`. There is no custom blending callback. The frozen implementation is `source_snapshot/hyperboloidal_binary_sampler.py`; both coarse and fine reports record its original path, SHA256, native ABI3 library/path/hash, exact bridge source receipt, solution hash, and dependency snapshot.

- Coarse state: `binary-rational-companion-01/solution.npz`, core 40×52 with |m|≤4, shell N36 with ell≤8.
- Fine state: `binary-rational-refinement-01/solution.npz`, core 56×72 with |m|≤6, shell N44 with ell≤10.
- The physical free-data family, blend interval and C6 weight are identical. No nonlinear solve or runtime source modification was performed here.

## Matched observations

| Probe family | Coarse H | Fine H | Coarse momentum norm | Fine momentum norm |
|---|---:|---:|---:|---:|
| 17,876 matched broad-band points | 6.05609e−4 | 1.23291e−4 | 1.86145e−3 | 7.36845e−4 |
| 2,394 matched near-axis points | 3.31312e−4 | 4.54473e−5 | **2.196914e−2** | **1.445860e−2** |

The first band contains 41 radii and 436 fixed directions, including exact axes and the earlier coarse extrema. Both endpoints and the r=.45 internal shell join are crossed by independent Cartesian ADM stencils on every direction; the selected band extrema are also checked. Each state has 1,320 endpoint/join/extremum positions checked at four spacings. These values agree with the represented-jet selectors to the expected finite-difference/roundoff floor.

The later near-axis check was triggered by a new maximum on the fine x-axis. It reuses the same 21 radii r=.42–.44 and 114 directions on both states, with angles 0,.0025,.005,.01,.02,.04,.08,.12 and eight azimuths. It finds much larger errors just **off** the axis:

- Coarse peak: r=.423, angle .02, x=(-.42291540282,-.00845943601,0), momentum norm .0219691439664.
- Fine peak: r=.430, angle .01, x=(.42997850018,-.00429992833,0), momentum norm .0144585986470.
- Four independent fine ADM spacings reproduce .01445859477, .01445859840, .01445859863, .01445859865. This is a represented-field defect, not a finite-difference observer artifact.

The largest observed actual-export H values in these audits are the broad-band maxima; the largest observed momentum values are the near-axis maxima. Generic/fixed-probe improvements must be reported separately from this negative result. Neither scan supplies a global bound.

## Causal localization at the fine peak

| Representation or contribution | Momentum norm |
|---|---:|
| Explicit prolate core | .01455963107 |
| Explicit spherical shell | 1.96516e−6 |
| Actual C6 export | .01445859865 |
| Weighted inherited branch residual, at blended phi | .01420601039 |
| Weight-derivative commutator | .00025385214 |

The weight-derivative contribution is only about 1.76% of the total norm; the error is overwhelmingly inherited from the core. Norms of vector contributions are not additive. The decomposition preserves the shared geometry and evaluates the momentum operator linearly in W at the same blended phi.

Local core-correction mode contributions are dominated by |m|=1 (norm .01549), followed by m=0 (.00493) and |m|=2 (about .002). Terms with |m|≥3 contribute less than 5e−7 at the peak. These are local linear contributions in curved geometry, not orthogonal Fourier-power fractions. Simply raising azimuthal mmax is not supported as the primary remedy.

The existing full q^|m| factors retain ordinary-axis smoothness: the focus denominator D is about 3.5166 here, away from either puncture. The fine peak at angle .01 lies between the first two polar rows, which correspond to angles .00737 and .02215 at r=.43. The matched peak shifts into a smaller sampled angular bin upon refinement. This supports a meridional collocation/interpolation layer; it does not prove a missing parity condition or identify a unique correction. A smooth axis limit alone does not control this finite-angle error.

The shell is accurate at the tested peak, so using it earlier is a plausible candidate. It is not yet a justified replacement interval: narrowing the blend increases first/second weight derivatives, and this audit does not establish the radial extent of the core layer below r=.42. Any earlier handoff or smaller prolate domain requires a separate bounded check. No such change was tried here.

## Hard switch versus C6 export

Refinement reduces but does not eliminate the hard switch. At r=.46, 2628-direction traces show fine jumps phi 4.43e−7, W 5.52e−5, radial dphi 4.17e−5, radial dW 3.36e−3. On identical earlier high-jump directions, independent hard-switch H grows 1.385→5.531→22.105→88.384 as h halves 2e−4→2.5e−5. The C6 sampler stays at H≈3.4e−5 and momentum≈2.23e−5 on those directions. Thus smoothing the export switch remains necessary, but it does not repair the interior core layer.

C6 endpoint blending preserves each patch's available smoothness. It is not a statement of exact global C2 regularity across all shell radial joins. The separate all-shell-joins audit belongs to the parent task.

## Files and reproduction

- `comparison.json`: machine-readable matched statistics and precise ratios.
- `actual-export-refinement.png/.pdf`: hard/PU crossing behavior and the broad/near-axis matched errors. The unresolved layer is shown prominently.
- `coarse01`, `fine01`: actual sampler band, endpoint, shell-join and hard/PU switch evidence.
- `coarse-axis01`, `fine-axis01`: matched near-axis negative control and independent extrema checks.
- `fine-axis-branches01`: explicit core/shell/PU physical observer localization.
- `fine-decomposition01`: inherited versus commutator and low-mode attribution at already identified points.

Each completed directory has its script snapshot. The top-level scripts are `audit_actual_sampler.py`, `axis_peak_control.py`, `axis_branch_audit.py`, and `momentum_decomposition.py`. Supply `--repository-root REPO --archive ARCHIVE_DIRECTORY --output NEW_DIRECTORY`, with single-thread BLAS and the NumPy/SciPy environment. Native libraries are selected by exact archive source receipt, not rebuilt from an unrelated current ABI. `plot_comparison.py` regenerates the figure from saved reports and profiles only.
