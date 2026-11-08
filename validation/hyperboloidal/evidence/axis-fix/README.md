# Core-axis correction evidence

This bundle records the vector-only low-mode core correction and its bounded
validation. The identified off-grid axis/rod momentum defect is strongly
reduced, and independently checked errors decrease across three core
resolutions. This does **not** establish accepted binary accuracy, horizon
mass/spin calibration, low eccentricity, or evolution readiness. The prior
sealed `curved-binary` bundle is unchanged.

Start with [the selected archive and reports](SELECTED_CANDIDATE.md) and
[the implementation, cause and limits](docs/HYPERBOLOIDAL_AXIS_FIX.md).

## What changed and what was tested

The scalar representation is retained. Only the vector low-mode core basis
and its focus conditions change; physical CTT equations, free geometry,
puncture splits, maps, shell truncation, hyperboloidal layer, C6 export,
lapse and shift are held fixed. Old archives retain their previous behavior.
The fine legacy archive reproduces every saved selector and independent FD4
array bit for bit under the updated runtime.

The same 41,983 physical positions are used at all three resolutions. They
include the union of native radial/polar midpoint locations, shrinking-angle
axis probes, both punctures and the inter-puncture rod. Independent Cartesian
ADM FD4 checks cover at most 24 selected extrema per axis scan at four
spacings, with additional standard fixed and stratified observers. Values
below are raw physical sampled maxima, not L2 norms, horizon-exterior norms,
or global error bounds.

| Core; fixed shell N44 ell10 | Shared-plan abs(H) | Shared-plan physical M norm | Dense actual-C6 abs(H) | Dense actual-C6 physical M norm |
|---|---:|---:|---:|---:|
| 40x52, m<=4 | 5.90963e-4 | 1.64617e-3 | 4.32735e-4 | 5.57376e-3 |
| 48x62, m<=5 | 2.49918e-4 | 7.32445e-4 | 2.59894e-4 | 5.14462e-3 |
| 56x72, m<=6 | 1.17056e-4 | 4.01573e-4 | 1.17688e-4 | 5.74077e-4 |

The physical momentum norm is sqrt(gamma^ij M_i M_j). Multiplication by the
specified seed-mass squared, M0^2=1/9, gives dimensionless residuals. The
last two columns select actual composite-export observations; forced
extensions of unused patches are retained separately in the raw reports.

The fine shared-plan Hamiltonian and momentum maxima are 12.4 and 156.5 times
smaller than the legacy fine values on identical points. This improvement
is not pointwise uniform: some standard fixed-set errors are modestly larger
than the old fine solution. All three corrected resolutions decrease in the
axis, fixed and dense sets separately. No asymptotic order is fitted.

![Three-level constraints](build-hyperboloidal/axis-fix/vector-refinement-figure-01/core-axis-refinement.png)

The dotted reference is the old fine solution on the expanded shared plan,
not the old baseline on every other probe set. Lines only connect samples.

## Preserved causal and negative evidence

- `build-hyperboloidal/axis-collocation-causal-audit` separates radial
  midpoint pollution from native rows and polar-only midpoint effects.
  Its final repeat reduces the same midpoint momentum maximum by 170 times.
- `build-hyperboloidal/axis-manufactured-audit` supplies an independent
  Cartesian vector cusp operator control, including failed early controls.
- `build-hyperboloidal/scalar-axis-regression` records why correcting all
  four fields was rejected: the scalar m=0 transverse Hessian worsened.
- `build-hyperboloidal/axis-fix` preserves the pure-polar control, all-field
  solves, scalar regression, exact scripts, three vector solutions, shared
  plans, observer outputs and source-matched runtime. The previous smaller
  axis scans are not promoted to global error estimates.
- `harness-v1` preserves the overly small transverse-spacing observer
  control. Later reports keep its cancellation floor separate from the
  primary four-spacing H evidence; no old result is overwritten.

The full 163-test log, nine component tests, 24 integration tests, exact
permanent configurations, relevant test sources and native-library receipts
are included. A passed nonlinear residual or test suite alone is not a
physical-constraint accuracy statement.

## Production boundary regression

`build-hyperboloidal/axis-fix/vector-fine-coupled-n12-01` records one complete
N12 initial-RHS comparison using the actual shared CPU production operators:
34 Cartesian leaves, 72 shell blocks, 229,392 volume points, 864 scri points,
inclusive radial nodes and current KO=.1. Surface reconstruction, adjacent
rows, angular derivatives and interface interpolation are exercised.

The complete audit took 74.65 seconds, including setup and export. The two
RHS/diagnostic intervals took 3.17 and 3.14 seconds. There were zero evolution
steps. Candidate defects were clock 8.9567e-11, geometric pole 7.0731e-10,
null 8.8818e-16, normal 6.4372e-16 and differential-D 0. Outer lapse/shift match
the native reference byte for byte; all reported interface-adjacent RHS
values are finite. Their differences from the physically distinct native
Schwarzschild state are **not interpolation errors**. N12 does not resolve
the binary horizons, and this CPU audit does not test GPU execution or
time-step stability.

## Reproduction and integrity

The versioned configurations are in `validation/hyperboloidal/configurations`.
`audit_core_axis.py`, `check_core_axis_plan.py`, `compare_core_axis.py`,
`prepare_binary_export.py` and `plot_core_axis.py` reproduce observation and
plotting from saved coefficients. The frozen observation runtime is
`build-hyperboloidal/axis-fix/runtime-vector-v3`; matching native geometry
sources/library and receipts are included. See the detailed document for
bounded solve/observation commands. A full test run also uses the repository's
existing accepted Schwarzschild fixture.

The production RHS reproduction additionally requires the recorded production
checkout and Kokkos environment. Its 39 cache/dependency checks, full input,
source snapshot, exact commands, compiler caveat and timings are retained.
Bulky reproducible raw field dumps and the cached executable are omitted;
`collection-receipt.json` names and hashes each omission. Redundant successful
solve checkpoints are omitted in favor of final solutions and histories.
The repeated N12 solution is an explicitly recorded identical alias of the
selected fine C6 archive.

`baseline-reference.json` links the original coarse/fine archives to the
unchanged earlier sealed bundle. `baseline-manifest.json` records the frozen
pre-correction baseline. `manifest.json` hashes every file in this new bundle.
