# Horizon measurements and initial-data parameter control

This document records the preserved **coordinate-rotation** calibration. The
current controller defaults to the [Cook–Whiting AKV
measurement](HYPERBOLOIDAL_AKV.md), which consistently replaces both the spin
and Christodoulou mass entering the residuals. Legacy runs require the explicit
`--spin-definition coordinate-rotation` option. Both conventions use the same
bulk equations and independent two-hole searches; their numerical spin values
must not be mixed.

Current reported masses use the fixed reference unit `M0=1/3`: the target
`--target-mass .5 --mass-unit 0.3333333333333333` still means each component has
code-unit mass `1/6`. Lengths and momenta divide by M0, angular momenta and areas
by M0 squared. This preserves the physical binary, separation d/M0=12 and
orbital P/M0. No trial is renormalized by its measured mass sum. Numerical
values below remain in their original code units unless stated otherwise.

The controller surrounds the existing curved CTT solve with measurement of
two component horizons. It changes the two Kerr seed masses and aligned
dimensionless spin parameters independently. Physical puncture positions,
orbital momenta, the reference compactification, prescribed K, scalar and
vector approximation spaces, shell grids, and export are fixed. No time
evolution is part of this workflow.

The selected targets are MA=MB=1/6 and chi_Az=chi_Bz=.7. The user specified
that the mass scale 1/3 is the sum of horizon masses, rather than Bondi
energy. The measured spin functional is the existing built-in FastFlow
coordinate-rotation integral about each fixed puncture center. It is not an
approximate-Killing-vector (AKV) spin. The Christodoulou mass uses that same
spin definition and the measured area.

## Admitted measurements before calibration

The corrected fine C6 archive has SHA-256
`47a7f99ae8895259042483ba8b353057c844ae5e15c9e18bfc1b429fc96dcf70`.
The two independently found horizons give:

| Hole | Christodoulou mass | Signed dimensionless z spin |
| --- | ---: | ---: |
| Positive x | .16848933273113073 | .6849371232397448 |
| Negative x | .16848933273284594 | .6849371232257849 |

These digits preserve the numerical records; they are not an accuracy claim.
Both searches pass the original expansion RMS tolerance 1e-8 at angular
lmax32/ntheta40, after 197 iterations. Lower lmax12 and lmax20 searches
stall at 2.57e-7 and 2.13e-7. Their unresolved angular source power, rather
than incomplete low-mode iteration, explains the stalls. No tolerance was
relaxed and no symmetry average was used.

The finder uses the production FastFlow equations and harmonic update. An
optional batch callback supplies all surface geometry samples together;
the existing pointwise callback and production-mesh path remain unchanged.
Independent analytic Kerr and pointwise/batch tests check this adapter.
It is a standalone CPU, one-rank measurement, not a GPU or distributed
finder benchmark.

Independent SciPy harmonics and Cartesian surface geometry reproduce the
accepted surface expansions to 6.76e-14 pointwise. The same fixed surfaces
retain expansion RMS below 1e-8 on ntheta40,48,64 quadratures. Separate
lmax36/ntheta48 searches change normalized masses and spin vectors by
less than 4e-13. Changing the initial-data grid from 48x62/m5 to 56x72/m6
changes masses normalized by 1/6 by at most 2.59e-7 and spin vectors by
1.70e-7. These are measured sensitivities, not rigorous global error bounds.

Spin conventions matter more than integration error here. On the same
surface, projecting the coordinate rotation vectors tangent to the horizon
changes Sz by about +2.064e-6. Recomputing the Christodoulou mass with this
different spin gives delta M about +2.427e-6 and delta chi_z about +5.30e-5.
This alternate projection is not an AKV solve or a correction to the native
integral. The controller consistently targets the existing native definition.

## Controller and safeguards

The dimensionless parameter vector is

\[
x=(m_A^{\rm seed}/M_*,m_B^{\rm seed}/M_*,
   \chi_{Az}^{\rm seed},\chi_{Bz}^{\rm seed}),\qquad M_*=1/6,
\]
\[
F=(M_A/M_*-1,M_B/M_*-1,\chi_{Az}-.7,\chi_{Bz}-.7).
\]

`python/hyperboloidal_parameter_control.py` provides explicit independent
seed overrides, bounded steps, and the full good-Broyden update
J_new=J+(delta F-J delta x) delta x^T/(delta x^T delta x). The initial
diagonal Jacobian is a heuristic: measured horizon-to-seed mass ratios
for the mass gains and unit spin gains. Accepted secants learn cross
couplings. A nearly symmetric calibration does not measure every column
of the four-dimensional response matrix.

The driver requires a hash-bound initial horizon report and qualification
receipt, with all finder settings explicit and identical across control
evaluations. The operational control-tolerance floor is ten times the
largest measured angular/grid sensitivity, no smaller than 1e-8. For the
initial measurements the floor is 2.59e-6; the chosen tolerance is 1e-5.
This tolerance applies to the defined measured functionals at the chosen
resolution, not to invariant spins or continuum accuracy.

The bounded fine-grid calibration converged after two accepted corrections
(1545.82 seconds including solves, two-hole measurements and Bondi monitors).
Both trial nonlinear solves reached the unchanged 1e-8 stopping tolerance,
and every horizon passed the unchanged expansion threshold. The selected
seed masses are approximately .164938071780 and .164938071778, with aligned
seed spins .714746405968 and .714746405981. The independently measured
component masses are .166666086720059 and .166666086720078; the signed
dimensionless spins are .700002063735110 and .700002063734960. The maximum
relative mass and absolute spin target residuals are 3.48e-6 and 2.07e-6.
These are control residuals; separate angular/grid and physical-constraint
checks determine the validation scope of the selected data.

The original S_z was already nearly .7*(1/6)^2. Its dimensionless-spin
deficit largely followed from the excess measured mass in S_z/M_H^2.
Correcting seed mass and spin together avoids confusing a seed spin label
with a measured dimensionless horizon spin.

Every proposal triggers a new nonlinear CTT solve and both horizon
searches. Incomplete or unconverged surfaces, excessive expansion,
unexpected transverse spin, changed sources, and nondecreasing control
residuals are rejected. Rejections retain the last accepted state and do
not update the Jacobian. Singular control Jacobians raise an explicit
failure rather than silently dropping a target. All attempted states and
failed measurements remain separate artifacts.

The final driver also binds the native finder library bytes and complete
dependency hashes at baseline, trial-report and per-hole levels, plus the
Python adapter and measurement-driver hashes across reports. This guard
was added after the recorded calibration; applying it to all recorded trials
passes, as does a focused negative test for binary/dependency drift. The exact
historical running driver remains in calibration-01/controller-source-snapshot,
and finder-identity-new-driver-02.json records the post-run check. This is a
provenance safeguard, not a change to the numerical measurements or flow.

An explicit parameter warm start copies the old regular correction
coefficients while using the new analytic seed fields. It does not
preserve the old physical fields or bypass a solve. The older
same-physics analytic-split continuation still rejects physical seed
changes unless this separate mode is requested.

## Bondi monitors and scope

For the exact flat K=-3, unit-scri collar, the direct charge evaluator uses

\[
m_B=8u_{\mathscr I}+\widehat A_{nn}/2,\quad
E_B=\langle m_B\rangle,\quad P_B^i=\langle m_B n^i\rangle,
\]
\[
J_B={1\over8\pi}\int n\times(\widehat A n)\,d\omega.
\]

The derivation, sign conventions, frame restrictions and references are in
[HYPERBOLOIDAL_PARAMETER_CONTROL_MATH.md](HYPERBOLOIDAL_PARAMETER_CONTROL_MATH.md).
On the uncalibrated selected fine state, E_B=.3346931026,
norm(P_B)=3.67e-9, and J_Bz=.1606878812. The energy agrees with an
independently evaluated finite-radius Hawking-mass limit. Angular
quadrature changes are near roundoff, but the existing initial-data grid
changes are substantially larger and do not demonstrate asymptotic charge
convergence.

Bondi energy is not constrained to equal the sum of component masses.
Its difference includes binding, orbital and exterior-field contributions.
The mass-aspect dipole is linear momentum, not center of mass. No Bondi
center-of-mass control or eccentricity reduction is implemented here.
No extra Bondi targets are appended to the same four horizon controls.

## Post-control measurement validation

The selected archive passes the same full two-hole horizon checks after
calibration. Independent weighted surface observers reproduce native
expansions to 7.21e-14 pointwise, with RMS below 1e-8 on the denser angular
quadratures. Separate lmax36/ntheta48 searches differ in normalized masses
and dimensionless spins by about 2e-13. A new same-physics middle-grid solve
converges to 9.08e-9 with no source changes. Comparing its lmax32/ntheta40
horizons with the fine data gives normalized mass sensitivity 2.48e-7 and
spin-vector sensitivity 2.03e-7. `final-horizon-qualification.json` binds
the final target, angular, grid and independent-observer checks.

The calibrated fine initial cut has E_B=.331331925049688 and
J_Bz=.1617577286086291, with norm(P_B)=4.07e-9. On the middle grid,
E_B=.33134070370676055 and J_Bz=.16175812601070041. The absolute differences
8.78e-6 and 3.98e-7 dominate angular quadrature sensitivity and limit the
reported charge accuracy. These two resolutions do not establish an
asymptotic convergence order. The finite-radius Hawking mass at r=.995
differs from each grid's own Bondi energy by about 5.9e-9. Fine Robin and
trace defects are 1.05e-12 and 2.84e-13; the fixed collar and scalar-chart
checks pass to roundoff. No calibrated evolution or initial-RHS test was run.

The complete middle/fine constraint audits use the same 32,353-point
selector plan, with independent FD4 checks at selected extrema and the
bundled fixed/dense probes. Across the checked actual C6-export samples,
max(abs(H)) decreases from 2.69284e-4 to 1.23955e-4 and the physical momentum
norm from 6.18822e-3 to 6.46789e-4. These are raw inverse-length-squared
quantities (multiply by M0^2=1/9 for dimensionless values), sampled maxima,
not L2 norms or global error bounds. The measured reduction factors are
2.17 and 9.57, without an asymptotic-order claim from two resolutions.
Endpoint phi value/gradient/Hessian defects vanish in the regular chart;
null-normal and leading umbilic-shear defects are 2.22e-16.

The dense audit retains forced separate-core/shell measurements as well as
the actual automatic export. Its raw all-route maximum is not necessarily
an actual-export error. For example, the middle raw H maximum 1.63210e-3
forces the core at r=.499672, outside the blend's .49 outer endpoint. The
same-coordinate automatic-shell selector is 1.85e-6; that particular auto
value was not independently FD-observed. All 1,240 distinct dense positions
retain automatic selectors, and global automatic H/M extrema are mandatory
independent checks. Exact selection details and retained raw values are in
final-independent-validation-summary-01/dense-route-clarification.json.
The collected report in that directory binds all final constraint, horizon,
Bondi and boundary receipts. Both full audits used unchanged frozen sources.

## Reproduction

The completed coordinate-spin calibration, accepted coefficient archives and
validation receipts are preserved in
[the sealed parameter-control package](../validation/hyperboloidal/evidence/parameter-control/README.md).
Its manifest lists retained files and explicitly omitted scratch histories;
the previous curved-binary and axis-fix bundles remain unchanged.

Artifacts are under `build-hyperboloidal/parameter-control/`. The
`finder-qualification.json` file binds the original selected archive,
admitted two-hole report, angular/grid comparisons and independent surface
observer. `calibration-01/report.json` records the bounded control attempt,
its accepted/rejected stages, measured charges and exact selected archive.
A controller status of `converged` alone is not final physical qualification:
the selected data also require renewed angular/grid horizon and independent
constraint checks.

Use `validation/hyperboloidal/control_binary_parameters.py --help` for the
explicit solve, finder, target and budget inputs. The exact invocation and
sources are retained with the run. Use `measure_binary_horizons.py` for a
measurement without a solve, and `diagnose_bondi.py` for asymptotic charges.
The second PRD draft is in the manuscript repository's `initial-data/`
directory, preserving the original evolution paper.

The exact first-party FastFlow dependencies and generated Athena configuration
used by this measurement adapter are published in the
[manuscript reproduction package](https://github.com/HengruiZhu99/hyperboloidal/tree/4c3b810eeb5d413d1998978df95cbd48490cd820/initial-data/reproduction).
That package includes a standalone build helper and documents the external
configured Kokkos prerequisite. It avoids requiring access to the historical
unpublished AthenaK checkout. The CTT construction itself does not require
AthenaK or Kokkos. The numerical branch keeps the original source hashes in
historical evidence; a new build must receive fresh measurement qualification.
