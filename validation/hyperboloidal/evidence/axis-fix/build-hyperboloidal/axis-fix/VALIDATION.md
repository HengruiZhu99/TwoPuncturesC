# Core-axis validation protocol

This work area preserves the earlier sealed curved-binary evidence unchanged.
Nothing here is a horizon search, evolution, vacuum-accuracy acceptance, or a
global error bound. The baseline's full 151-test receipt is dated evidence,
not a claim about subsequent runtime changes.

`validation-baseline/manifest.json` hashes the frozen prior coarse/fine archives,
source bundles, ABI3 native bridge and test receipt. `validation-baseline/runtime`
is the observer/runtime snapshot used for the new comparisons. Each observation
records that its runtime source hashes remained unchanged. The nonlinear solves
and their source receipts live separately in the parent run directories.

## Shared points and invariants

`shared-corrected-plan-01` contains 41,983 distinct positions shared by the
corrected 40x52 m4, 48x62 m5 and 56x72 m6 configurations. The shell remains
N44 ell10 in all three. The free geometry, puncture momenta/spins, physical
layers, radial/polar maps and actual C6 export blend [.41,.49] are fixed. The
configuration guard permits only core resolution and the explicitly labeled
low-mode basis flag/field selection to differ. Comparing different bases is a causal
control, not a resolution sequence.

The union includes exact computational radial root midpoints with native polar
roots and polar midpoints from *each* resolution, fixed physical angles,
shrinking polar end-cap samples, both punctures and both local axial sides,
and the inter-puncture prolate rod. The band spans compact radius .3 through
.49; puncture and rod points provide separate interior coverage. No symmetry
is imposed on field values. Cardinal and offset azimuths are both included.

| Family | Positions |
|---|---:|
| Fixed radii, physical near-axis angles | 5,994 |
| Radial midpoints, native polar roots | 7,312 |
| Radial and polar midpoints | 7,440 |
| Radial midpoints, fixed physical angles | 5,136 |
| Fixed radii, polar midpoints | 4,488 |
| Fixed radii, shrinking polar caps | 10,656 |
| Both puncture neighborhoods | 660 |
| Inter-puncture rod | 297 |

`shared-axis-plan-01` is the earlier 26,525-position causal-control plan.
Its original coarse baseline already found |M|=.1034, larger than the earlier
incomplete axis audit's .02197. The final union also finds old fine |M|=.06283,
larger than its earlier .01446 sample. These larger values reflect expanded
coverage; older smaller maxima are not reused as global accuracy claims.

## Observer and finite-difference controls

The analytic operator selector locates family maxima. At at most 24 selected
positions, the independent Cartesian ADM observer differentiates the actual
exported physical metric and extrinsic curvature with four FD4 spacings. Primary
spacings are [2e-4,1e-4,5e-5,2.5e-5] times min(1,d_puncture/.01). Reports retain
the selector/observer discrepancy and successive-spacing changes. Only the
selected locations have independent FD4 measurements; the rest are selectors.

Very small transverse positions are not by themselves a known physical
variation scale. A separate tighter h<=rho/4 study is retained where relevant;
its second-derivative cancellation floor must not replace the primary H study.
The older v1 causal outputs used this tighter scaling directly. Their exact
scripts are preserved both in `harness-v1` and beside each output. The v2 final
comparisons separate the two series. No old result is overwritten.

Each complete run also invokes the unchanged standard fixed-probe observer,
stratified dense selector/observer, overlap, puncture, angular and exact-scri
checks on the same actual C6 sampler. Explicit forced-patch diagnostics remain
separate from automatically selected composite diagnostics. Raw H and
sqrt(gamma^ij M_i M_j) are pointwise physical residuals, not L2 norms or
horizon-exterior measurements.

## Bounded reproduction

Use the project's NumPy/SciPy interpreter. From the repository root:

```sh
python validation/hyperboloidal/audit_core_axis.py prepare \
  --configurations build-hyperboloidal/axis-fix/configurations/corrected-40x52.json \
  build-hyperboloidal/axis-fix/configurations/corrected-48x62.json \
  build-hyperboloidal/axis-fix/configurations/corrected-56x72.json \
  --output NEW_PLAN_DIRECTORY

python validation/hyperboloidal/audit_core_axis.py run \
  --archive build-hyperboloidal/axis-fix/corrected-56x72/solution.npz \
  --plan build-hyperboloidal/axis-fix/shared-corrected-plan-01 \
  --runtime-root build-hyperboloidal/axis-fix/validation-baseline/runtime \
  --output NEW_VALIDATION_DIRECTORY --seconds 360
```

The launcher enforces one BLAS/OpenMP thread and a process-group wall cap,
retains failures, and refuses existing output directories. The plan has a
45,000-point bound; observation chunks are 128 points. The initial complete
final-plan validations took approximately 39–49 seconds locally. No solve or
production-source mutation occurs. `compare_core_axis.py` only reads completed
reports and checks identical plans and physical/shell/export invariants.

The intended test is independent, monotone sampled improvement across the
three corrected core resolutions, disappearance of the old narrow momentum
peak, no comparably large newly found off-grid peak, and unchanged boundary
compatibility. The corrected coarse scalar increase must be reported until
the refinement sequence resolves it. Three finite sample levels alone do not
establish an asymptotic convergence order or global binary readiness.

## Preserved all-field correction control

The original low-mode correction was applied to all four elliptic unknowns.
On the identical final point union, the completed endpoint results were:

| Basis/core | Independent sampled max abs(H) | Independent sampled max abs(M) |
|---|---:|---:|
| Legacy, 56x72 m6 | .00145233 | .0628307 |
| All-field correction, 40x52 m4 | .0159822 | .00164617 |
| All-field correction, 56x72 m6 | .00330979 | .000401573 |

Here abs(M) denotes the physical norm, not a Cartesian component maximum.
The corrected endpoint sequence improves both residuals, and the corrected
fine momentum is about 156 times smaller than the legacy fine value. However,
the fine Hamiltonian remains 2.28 times larger than legacy fine. This scalar
tradeoff is independently reproduced, not dismissed as observer noise.
`comparison-corrected-endpoints-01.json` records the endpoint resolution
comparison; `comparison-basis-change-fine-01.json` labels the basis control
separately. No intermediate all-field solve is requested or implied.

A subsequent vector-only representation was implemented separately.
Its metadata is `constrained_low_modes=true, low_mode_fields="vector"`;
legacy archives with the flag but no field key mean `"all"`. The validator
recognizes this distinction. Its `runtime-vector-v3` and `shared-vector-plan-01`
were frozen after the nine component tests and 24 integration tests passed;
the all-field output scripts and `harness-v2` remain unchanged. The later full
suite passed 163 tests. The new runtime reproduces all legacy-fine selector and
four-spacing observer arrays bit for bit (`legacy-runtime-parity-01.json`).

## Completed vector-only refinement

The three core resolutions use identical physical free data, shell N44 ell10,
maps, analytic splits and actual C6 export. Each completed solve's 24 native
and implementation hashes match the frozen observation runtime. All three
observations preserve the shared point union and source hashes.

| Core | Shared-plan H | Shared-plan physical M norm | Dense C6 H | Dense C6 physical M norm |
|---|---:|---:|---:|---:|
| 40x52 m4 | 5.90963e-4 | 1.64617e-3 | 4.32735e-4 | 5.57376e-3 |
| 48x62 m5 | 2.49918e-4 | 7.32445e-4 | 2.59894e-4 | 5.14462e-3 |
| 56x72 m6 | 1.17056e-4 | 4.01573e-4 | 1.17688e-4 | 5.74077e-4 |

These are independent FD4 measurements at selector-selected extrema. They
decrease monotonically for all three resolutions. The fine shared-plan H and
M maxima are respectively 12.41 and 156.46 times smaller than the legacy fine
values on exactly the same point set. The standard fixed-probe residuals also
decrease. No asymptotic order is fitted: radial, polar and Fourier truncations
all vary, and the broad momentum reduction is not uniform between intervals.

Fine exact-scri scalar jets remain phi=1, grad(phi)=0 and Hessian(phi)=0;
null/shear errors are 2.22e-16, outer Robin error 7.00e-13. The production
coupled initial-RHS audit is reported separately and is not a time evolution.
No horizon, mass/spin calibration, eccentricity, or evolution acceptance is
established by these bounded tests.

`vector-56x72/smooth-export-01/solution.npz` is the explicit metadata-defined
fine C6 archive. `final-export-observation-link.json` proves its numerical
arrays are unchanged, its sampling configuration equals the one validated,
and its 27 relevant source hashes match. The three-level figure and exact
source receipts are in `vector-refinement-figure-01`.
