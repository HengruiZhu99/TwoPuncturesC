# Curved binary development evidence — 2026-11-07

**There is no accepted binary initial-data solution in this bundle.** Every
binary state remains physically unqualified. A report saying `converged` means
that its declared nonlinear stopping criterion passed; it does not supersede
the independent physical-constraint checks. No binary evolution is included.
The previously accepted Schwarzschild baseline and its evidence are unchanged.

**Latest export limitation:** a dedicated fine-grid check of the C6 blended
export finds a narrow near-axis physical momentum peak about 1.45e-2 at
r=.43 and angle .01 radians from the prolate axis. Four independent Cartesian FD steps reproduce it.
The smaller generic-scan maximum 6.54e-4 misses this peak. Neither the selected
fixed-point improvement nor the successful scri audit below establishes
general constraint convergence or a qualified interior export. The completed matched comparison reduces this peak only from 0.0219691
to 0.0144586 (1.52 times), and separate branches identify the inherited
core field as its source. The export remains physically unqualified.

The common target is two equal seed masses with total mass 1/3, separation
12 times that mass, aligned seed spins 0.7, unboosted Liu conformal metrics and
spin seeds, and explicit orbital Bowen–York momentum. PN parameters are seed
choices, not measured binary horizon charges or an eccentricity result.

## Completed stages

Paths in this table are under `build-hyperboloidal/` in this bundle. Original
reports, logs and arrays are copied byte for byte; their historical status and
failure labels have not been rewritten.

| Directory | Meaning and limitation |
| --- | --- |
| `binary-pilot-01` | Failed physical stopping / Newton line search. Small weighted residual coexists with large physical and off-grid errors. Includes two independent diagnostics and Hawking-mass profiles. |
| `binary-refined-01` | Initialization failed on a unit-sphere radius rounding slightly above 1. No solve ran. |
| `binary-refined-02` | Stopped after negligible Newton progress while investigating the vector boundary choice. The receipt explicitly states that no accepted-array checkpoint exists. |
| `binary-core-zero-pilot` | Explicit core-zero vector background; native weighted residual reached 4.07e-9. Physically unqualified: collocation H max 1.18 and momentum-covector max 7.19. Includes independent constraints, overlap comparisons and Hawking diagnostics. |
| `binary-focused-01` | Legacy focus basis, finer focused mesh; the first Newton line search failed. Saved solution/checkpoint is the unchanged initial state. |
| `binary-focused-01-step-audit` | Exactly reproduced the failed linear direction. Includes scalar spectra/conditioning, angular localization, finite-difference linearization checks, and physical field increments. A successful linear residual did not make this an acceptable nonlinear step. |
| `binary-focused-01-geometric-weight-audit` | One bounded linear solve changed only core row weights. It recovered almost the same enormous direction and did not cure the problem. No nonlinear update was accepted. |
| `focus-order-one-controls` | Flat vector and analytic-product preconditioner diagnostics. These isolate discretization/preconditioner behavior; they do not qualify binary physics. |
| `binary-focus-cap-one-01` | The focus-order-one basis accepted one full Newton step, then the next linear solve exhausted 500 iterations. `accepted-iteration-01.npz` means an accepted Newton step, not accepted initial data. Its independent validation is included. |
| `binary-focus-cap-one-02` | Resumed that same saved state with the analytic-product preconditioner; native weighted residual reached 3.59e-9 in 54.5 s. Still physically unqualified: collocation H max 0.00501 / momentum-covector max 0.234; independent off-grid H max 6.48 and momentum norm max 0.607. Scalar overlap mismatch remains substantial. |
| `binary-focus-cap-one-sum-01` | Native scalar-sum split; native weighted residual reached 4.30e-9. Independent H max decreased to 1.11, but physical momentum norm remains 0.616 and scalar overlap mismatch remains large. Physically unqualified. Includes independent validation and a separate spectral audit. |
| `vector-cutoff-split-control-01` | Analytic representation control only, no binary solve. Exact correction-field shifts preserve total fields and physical constraints to roundoff. Smaller prescribed cutoff derivative terms do not establish smaller numerical error. |
| `binary-focus-cap-one-broad-01` | Wider vector logarithm cutoff; native weighted residual reached 4.41e-9. **Not a numerical improvement:** physical momentum norm and vector overlap errors worsened. Retained as an unsuccessful trial, not the next selected fix. |
| `binary-refinement-01` | Same narrow-window, native-sum free data as sum01, with core 40×52 / mmax4 and shell Nr36 / ellmax8. Native weighted residual reached 5.03e-9 in 154.3 s. Fixed-probe H max 0.5713 and physical momentum norm max 0.3880 improve, but remain physically unqualified; denser composite probes give H 0.7734 / momentum norm 0.3768. |
| `binary-scalar-window-01` | Same finer grid, with only the analytic scalar split moved to [.60,r0]. Native weighted residual 1.87e-9; fixed-probe H max 0.2186 / momentum norm 0.3872, denser composite H 0.3525 / momentum norm 0.3761. Scalar overlap improves substantially; near-puncture momentum remains unresolved. This is a split change, not a third resolution. |
| `scalar-window-causal-audit` | Fixed-state scalar relabeling and tail sensitivity that motivated the scalar-window trial. No new solve or filtered-state acceptance. |
| `puncture-completion-control-01/02/03` | Progressive local asymptotic theory controls, including native-metric expansions and angular source reconstruction. These do not constitute a solved or accepted binary correction. The current driver matches control03; earlier report hashes preserve their history. |
| `vector-completion-causal-audit` | Negative fixed-state narrow-completion control. The represented-field momentum selector worsens from 0.387 to 4.991 on fixed points and 0.376 to 8.773 on the dense set. This is not independent validation of an improved state; no completion was promoted into the solver. |
| `new-coordinate-control` | Manufactured interpolation/focus-constraint controls, with frozen implementation and before/after errors. The `with-horizon` filenames add near-horizon-radius sample points; they do not contain a horizon search or binary horizon result. |
| `binary-low-mode-focus-01` | Constrained low-mode focus basis trial. Projected nonlinear residual reached 9.97e-10 in 126.46 s and focus tau conditions reach 5.82e-16, yet fixed physical H only changes 0.2186 to 0.2172 while momentum norm worsens from 0.3872 to 0.4108. Dense independent values are H 0.3338 / momentum norm 0.4216. This is a negative physical-improvement result despite accurate focus conditions; the original scalar-window01 archive remains selected for the bounded horizon diagnostic. |
| `binary-core-zero-pilot-coupled-n12-01` | One native plus one binary production CPU RHS evaluation, zero timesteps. Export/scri compatibility only, on the unqualified coarse state. Null and shift-normal compatibility are at roundoff; clock defect 1.45e-8 and pole max 1.12e-7. Large interior rates remain. |

The cap-one02 independent comparison is in
`binary-focus-cap-one-02/independent-validation-01/`. It distinguishes physical
constraint norms, core/shell overlap mismatch and retained/discarded angular
content. Small unresolved Fourier tails do not establish radial convergence.

For the broad-window comparison, the same 87 off-grid probes give H maxima
1.11351 (narrow) and 1.12500 (broad), and physical momentum-norm maxima 0.615816
and 0.686432. The broad run's extra 30 active-window probes raise its reported
all-point H maximum to 1.29188; that 117-point maximum must not be compared
directly with the narrow 87-point maximum. On identical overlap points, the
normal-W derivative mismatch worsens from 0.1273 to 1.2651 and the Ahat mismatch
from 0.1469 to 1.2492. The scalar mismatch remains essentially unchanged.
The cutoff control's roughly 31-fold reduction in prescribed Hessian terms was
therefore not a reduction in total-field numerical error.

The sum01 spectral audit examines the existing unqualified state without a
new solve. Tail-filter contributions are sensitivity measurements, not
corrected or accepted solutions. The now-completed `binary-refinement-01`
retains the native scalar sum and previous narrow vector cutoff. It was added
only after its standard independent validation and stratified scan completed.

The sum01 `stratified-scan-02` and refinement `stratified-scan-01` each record
1368 patch samples at 1240 positions, followed by independent FD4 checks of
selected points. They distinguish forced core/shell extension diagnostics from
the automatic composite field that would be exported. In particular, the
coarse all-patch H maximum 45.59 and refined 13.50 occur in a forced core
extension and must not be presented as composite-export errors. Independently
checked composite-selected maxima are instead H 1.6366 / momentum norm 0.7704
for sum01 and H 0.7734 / momentum norm 0.3768 for refinement01. These remain
finite sampled diagnostics, not global bounds or acceptance tests.

The refinement01 outer Hawking-mass diagnostic used its frozen source and
the recorded native bridge, with angular orders 12, 24 and 36 and no spherical
symmetry assumption. At coordinate radii .94, .97 and .99 the finest masses
are 0.319535108842, 0.319544196980 and 0.319545378454. The flat K=-3 collar
coefficient limit is
`<8w> + <Ahat_nn/2> = -0.41576842446641 + 0.73531384685359 = 0.31954542238718`.
This is 0.9586363 times the total input seed mass 1/3. The final angular
changes are at most 2.1e-12, but this is quadrature accuracy, not a physical
acceptance or horizon-mass result. The earlier core-zero coarse result was
1.31019 from the much larger cancellation 61.1662 minus 59.8560; that cancellation
is absent in refinement01. The historical runs differ in resolution and
representation, so this alone does not isolate a convergent mass error,
calibrated binding energy or anomalous free transverse-traceless content.
Reports, samples and the historical comparison are preserved under
`binary-refinement-01/hawking-diagnostic-01/`; the frozen execution environment
is recorded in `binary-refinement-01-hawking-launch-01/`.

The narrow vector-completion failure does not isolate the cutoff as its sole
cause. The separate native second-order metric/Bowen–York source control is
substantial, so the local completion is also incomplete. The saved negative
trial rejects a claim of demonstrated numerical improvement, not the local
asymptotic mathematics itself.

## Physical-constraint figures

Updated comparison: [PNG](figures/refinement-and-scalar-window-01/binary-refinement-constraints.png) ·
[PDF](figures/refinement-and-scalar-window-01/binary-refinement-constraints.pdf) ·
[Values and provenance](figures/refinement-and-scalar-window-01/figure-provenance.json)

The blue and orange curves are the matched two-resolution pair. The dashed
green curve uses the same finer grid with the scalar split moved to [.60,r0];
it is explicitly a separate representation change, not a third point in a
resolution-convergence sequence. Hamiltonian errors improve while the
momentum curves nearly overlap. All three use the same saved points and FD
spacings, and all three remain physically unqualified.

The original two-curve figure is retained unchanged:

[PNG](figures/matched-refinement-01/binary-refinement-constraints.png) ·
[PDF](figures/matched-refinement-01/binary-refinement-constraints.pdf) ·
[Numerical values and provenance](figures/matched-refinement-01/figure-provenance.json)

The two panels compare only sum01 and refinement01 on their identical fixed
observer points. Each radius uses the maximum over three directions per
puncture, six samples total; no spherical average or volume norm is inferred.
The saved finest locally scaled FD4 observation is used. Core radial/polar
resolution and shell radial/harmonic resolution change together, so this
two-run comparison does not isolate an order of convergence.

The horizontal coordinate is rho/(k M), using the affine core map x=k X,
k=0.10116863541976967 and total input seed mass M=1/3. Both physical H and
sqrt(gamma^ij M_i M_j) have inverse-length-squared dimension and are multiplied
by M^2; no extra k^2 factor is applied. The physical metric conversion already
accounts for the coordinate rescaling. This M is not a measured horizon mass.

Reproduce the plot without solving or resampling any fields:

```sh
python validation/hyperboloidal/plot_binary_refinement.py \
  --evidence-root validation/hyperboloidal/evidence/curved-binary \
  --output /tmp/binary-refinement-figure-new
```

Add `--include-scalar-window` to produce the updated three-curve comparison.
Its exact script is also stored alongside the new figure; the earlier script
under the package's `validation/hyperboloidal/` remains frozen for the original
two-curve artifact.

The script checks equal free data for the refinement pair, identical observer
coordinates and FD spacings for all curves, and that only scalar_outer_window
changes between the two finer-grid configurations. It refuses the broader
vector cutoff or older companion-attenuated scalar split. Both PNG and
one-page PDF variants were visually checked for readable labels and layout.

## Earlier scalar-window horizon diagnostics

`binary-scalar-window-01/horizon-readiness-01/` is a callback preflight, with
**zero finder calls and zero horizon searches**. All 84 sampled physical
geometry jets around the two isolated-Liu seed radius guesses were finite;
the metric was positive definite with maximum condition number 1.36. The set
includes six ordinary-axis points per hole. Analytic first metric derivatives
agree with a Cartesian FD4 check at relative error below 1e-11. These sampled
neighborhoods lie within the automatic core patch (global radius below .212;
core/shell switch .46), and the recorded production FastFlow/Kokkos dependency
hashes remain unchanged from the validated native build.

This preflight established mechanical readiness for the separately bounded
built-in FastFlow diagnostic below. The nearby physical momentum defect around
0.387 means that even a converged marginally outer trapped surface would
describe this unqualified represented slice, not certify a vacuum binary or
calibrated individual masses/spins. Initial seed radii and centers are only
search guesses, not measured horizons or evolved puncture tracks. The native
spin uses coordinate rotational fields, not a separate approximate-Killing-
vector solve. No physical binary horizon result is claimed here.

The subsequent authorized diagnostic is preserved in
`binary-scalar-window-01/fastflow-diagnostic-01/`, with its frozen execution
snapshot in `binary-scalar-window-01-fastflow-launch-01/`. It used the original
scalar-window archive (`constrained_low_modes=false`), lmax=8, ntheta=12,
300 maximum iterations and 120 seconds per hole. Both searches reached the
wall budget, after 66,029 and 66,197 physical-geometry callbacks respectively.
Neither returned a completed surface; the callbacks themselves reported no
geometry errors. No radius/flow tuning, extended limit or retry was performed.

The current bridge's budget exception occurs before native `GetResult`, so
iteration counts, last expansion, horizon masses and spins are unavailable.
This failure does not distinguish slow convergence from nonconvergence. The
launch subprocess returned zero after writing the per-hole failures; its
`completed` receipt must not be interpreted as a successful horizon search.
All frozen sampler/native dependencies were hash-checked unchanged afterward.
There is no measured binary horizon charge or physical acceptance from this run.

The two identical 4.95 MB `horizon_ylm` tables are deterministic constructor
basis/quadrature output, not iteration histories or found surfaces. Their
originals remain in the build directory; the compact audit summary records
both hashes and sizes instead of duplicating those tables. All result JSON,
header-only horizon summaries, launch receipts and logs, frozen sampler source,
native bridge/source dependencies and compiled bridge are retained.

## Latest rational-family evidence

`binary-core-global-log-01` records the same-grid split change that continues
the puncture logarithm through the prolate core while retaining the older
shell split and matching total fields. Fixed-probe momentum decreases from
0.3872 to 0.003895, whereas Hamiltonian error stays near 0.2153. The preceding
`wlog-global-causal-audit` retains the unsuccessful shared core/shell change,
the core-only control, and independent observer checks. The figures and
reproduction script in `core-global-log-evidence` are a same-grid comparison,
not a spatial convergence sequence.

`companion-rational-control-01` and `binary-rational-companion-01` then introduce
an explicitly different free-data family, `companion_profile='rational4'`.
This is not an analytic-split equivalence. The native-control source, ABI3
library/provenance, default-branch parity checks and physical diagnostics are
preserved. `binary-rational-refinement-01` retains that family and refines from
core40x52, m<=4 / shell36, ell<=8 to core56x72, m<=6 / shell44, ell<=10.
The projected nonlinear residuals are 2.83e-9 and 3.65e-9, respectively.

Both stages have separate `smooth-export-01` archives. Their elliptic arrays
are byte-identical to the parent solutions; the configuration selects a C6
partition of unity in [.41,.49] for total phi/W and coherent analytic
baselines, and reconstructs Ahat from the total W derivatives. The earlier
hard switch has a material derivative-crossing failure, preserved in
`export-continuity-audit/wide01`. Smoothness of the new blend is not equivalent
to solving the constraints in that band. The new near-axis peak highlighted
above prevents treating the generic scan as a global maximum or accepting the
export on the strength of smaller ordinary probes.

The matched fixed-probe figure is retained with its exact reproduction script:
[PNG](figures/smooth-export-refinement-01/binary-export-refinement.png) ·
[PDF](figures/smooth-export-refinement-01/binary-export-refinement.pdf) ·
[Provenance](figures/smooth-export-refinement-01/figure-provenance.json).
It depicts only its stated saved probes and is not a global error bound.
The separate fine outer Hawking diagnostic gives a CMC limit
0.334692927009. This is a geometric surface diagnostic of the represented
slice, not a calibrated horizon mass or binding energy.

The two rational N40 FastFlow searches at lmax8/ntheta12 each completed 300
iterations within 191 seconds; neither met the unchanged 1e-8 expansion RMS
tolerance. Their final RMS was 1.3994e-5. Last 100 native rows show no printed
variation in trial area, spin magnitude or mean radius, at increments 1e-7,
1e-9 and 1e-10, while integrated hmean decays by about 4900 times. These are
unaccepted trial integrals, not measured black-hole charges. A single hole 0
angular check at lmax12/ntheta16 reduces RMS to 3.8524e-6 in 334 seconds, still
unsuccessful after 300 iterations. Flow coefficient, initial guess, geometry
and tolerances were unchanged. This establishes an angular-resolution
contribution, not convergence or a unique cause of the remaining residual.
The verbose log has no per-iteration RMS spectrum. No further finder search
or tolerance relaxation is included. Complete failure receipts and frozen
sources are under the rational stage and its two `fastflow-...launch-01`
directories. Static constructor harmonic tables are omitted with hashes;
the actual iteration histories are retained.

## Fine smooth-export production RHS audit

`binary-rational-fine-smooth-coupled-n12-01` uses the hash-verified fine blended
archive in two complete N12 CPU shared-operator RHS calls, with zero timesteps.
The saved executable, all 30 dependency hashes, input.cfg and Kokkos artifacts
match the earlier pilot, so no rebuild was needed. Historical compiler hashes
were not recorded; current compiler identities are preserved without claiming
historical compiler-byte equality.

The candidate scri clock defect is 8.97e-11, null residual 8.88e-16, shift-normal
compatibility 7.04e-16, differential-D defect 0, pole 7.08e-10 and regularity
trace 3.54e-10. The native Schwarzschild baseline reproduces its roundoff
results. Shift values match native bytes everywhere, lapse values match
outside r=.60 and on scri, and initial D-Lambda is exactly zero. Surface
materialization changes fields by at most 2.22e-16. This exercises actual
surface reconstruction, adjacent rows, angular/mixed derivatives and
interface interpolation, not an analytic radial replacement.

All inspected interface-adjacent rates are finite, but Cartesian-block boundary
rates reach 1373.3. These rates/differences from a physically distinct reference
are not interpolation errors or evidence of evolution stability. In particular,
this audit does not exclude the separately observed interior near-axis
constraint peak. The N12 grid does not resolve the individual horizons.

The complete launch took 76.03 seconds. Direct timing separates 23.52 seconds
sampler setup, 19.77 seconds mesh setup, 24.74 seconds batched field export,
3.60 seconds native RHS with diagnostics/output and 3.07 seconds candidate RHS
with diagnostics/output. This is not a resident-GPU benchmark. The cached
launcher, source snapshot, input/config identity, compact results, analysis,
timings and source receipts are retained; large raw arrays and the executable
are omitted. Replay with the frozen ordinary audit driver and recorded
production/Kokkos source to rebuild when the original cached executable is
unavailable. The cached helper is for the recorded workspace; it refuses
mismatched source/artifact identities.

## What is preserved

`manifest.json` records the original checkout-relative path, byte count and
SHA-256 of every packaged file. Frozen source snapshots accompany the stages
that created them. The first pilot did not create a complete source snapshot;
its report preserves implementation hashes, and its arrays preserve the result.
That historical limitation is not hidden by substituting later source files.
The core-zero report also retains its `source_changes_during_run` record and its
initial source snapshot.

The N12 package preserves the actual input `.cfg`, emitted configuration
identity, production dependency hashes, Kokkos library/config hashes, exporter
and bridge provenance, topology, compact metrics, summaries, logs, scripts and
frozen source. The large raw field/RHS `.bin` arrays and compiled N12 executable
are intentionally omitted. They are regenerable with the saved driver and the
recorded production/Kokkos environment. `configuration.txt` is an output
identity; **use `run/input.cfg` as input**. Interface-adjacent RHS comparisons
are rates/differences from physically different Schwarzschild data, not
interpolation errors. This is the complete shared CPU operator, not a resident
GPU/MPI validation.

All unique saved `.npz` states are retained. The earlier checkpoint aliases
remain unchanged. To limit the extended package size, byte-identical newer
`checkpoint.npz` aliases and the exact copied N12 audit input archive are
represented in the manifest's
`omitted_identical_aliases` mapping; their complete data are in the respective
`solution.npz` files with matching hashes. Copying the identified solution to
the alias name restores the original layout. The manifest records the current
package size. It contains completed stages only; future runs or tests are not implied.

## Reproduction and ABI boundaries

Start with `python3 verify_manifest.py`. This checks package integrity without
running a solver. Work from a scratch copy for any replay: the original
diagnostic scripts write to their own stage directories. They retain the
original `build-hyperboloidal` layout and, in some records, original absolute
paths. Point their checkout root, Python import path and native environment to
the corresponding scratch snapshot; do not overwrite the archived evidence.

The early frozen HiSpID Python wrappers use the **old C ABI** and require their
recorded cached library
`build-hyperboloidal/hispid-bridge/libhispid-hyperboloidal-f6ba6b67d270ce78.so`.
The step and weight diagnostics explicitly select that library after matching
its source manifest. Its SHA-256 is
`ea5f68101dd710b392cc0aec314002d17659a69a7c5b07bec00fe6a302e70e87`.
Do not load those wrappers against the later ABI merely by reusing a filename.
The later ABI-2 bridge is also preserved, with source and build receipt. Cached
libraries and the native Krylov library are macOS arm64 artifacts; rebuilding
on another platform requires matching source/API versions.

The rational-family stages use ABI3 and the retained
`libhispid-hyperboloidal-5b12b130db9808b7.so`, SHA-256
`59d8be4b429250bcbb32c455a2a84fc86123bd50d2085793637e73ed63f37a62`.
Do not cross-load that library with the archived ABI1/ABI2 wrappers. For the
selected smooth-export archive, use its own `source_snapshot/python`, whose
sampler implements the configured blend, rather than the earlier parent
elliptic run's sampler. Matching native source and library receipts accompany
the package; the ordinary native bridge can also be rebuilt in a scratch
snapshot. The cached N12 executable is omitted, so use the ordinary frozen
audit driver to rebuild when replaying outside the recorded workspace.

The current provider and grid retain the legacy configuration defaults:
`scalar_seed='attenuated'`, `background_vector='none'`, and `focus_order=None`
when absent from an archive. An explicit core-zero background or focus order
is read from the saved configuration. Thus current archive reconstruction does
not silently opt old states into the new scalar split or focus basis. The
old scalar split suppresses the companion contribution; historical report
shorthand such as “full native Liu phi0” must not be read as the later explicit
`scalar_seed='sum'` option. Preserve the archive configuration for physical
resampling; use frozen sources for exact historical solver replay.
The later optional logarithm settings also preserve the legacy defaults:
`log_window=(.005,.012)` and `log_scale=.005`. The broad trial specifies its
different window explicitly. Changing this analytic split requires shifting
the correction field; it is not permission to reinterpret an old archive.

For an N12 replay, use the frozen
`source_snapshot/validation/hyperboloidal/audit_coupled_initial.py` with the
frozen `source_snapshot/python` on `PYTHONPATH`, the saved core-zero solution,
and `--sampler-factory hyperboloidal_evolution_export:binary_archive_exporter`.
Choose a new `--output` directory and supply `--native-root`, `--kokkos-source`
and `--kokkos-build` for the recorded production environment. The factory uses
`precollapsed-core` lapse and retains exact native outer lapse/shift values.
The saved `launch.py` and `analyze.py` record the actual original invocation
and postprocessing; `analyze.py` requires the omitted raw arrays from a replay.

## Test record

`tests/2026-11-07-stage-04-106-tests.log` is the contemporaneous **106-test
stage** before the analytic-product preconditioner change. It is not a final
suite count for later source. The subsequent 15 targeted tests passed in tool
output, but no contemporaneous log file was saved; none has been invented.
The relevant permanent regression test sources are included separately under
`tests/analytic-product-pc/`.

`tests/2026-11-07-stage-05-112-tests.log` records the subsequent **112 passing
tests in 30.590 s**, after the analytic-product preconditioner, archive transfer
and optional broad-window implementation. Relevant added tests and the split
control driver are preserved under `stage-05-source/`; each run retains its
own source snapshot. This test stage validates the exercised implementation
contracts, not the physical accuracy of the native-converged binary states or
any source changes made after that stage.

`tests/2026-11-07-stage-06-117-tests.log` records **117 passing tests in
31.359 s**, including the optional scalar-window implementation. It precedes
the later puncture-completion theory controls; those control/test sources
are preserved separately without adding them to this historical suite count.

The subsequent constrained-focus grid log records 20 passing tests (14 legacy
and 6 new), and the binary-focus coupling log records 12 passing tests. They
are separate targeted suites, not a combined new full-suite count. Their test
sources and the completed low-mode trial are preserved independently of the
selected original scalar-window state.

`tests/2026-11-07-stage-07-128-tests.log`, stage08's 145-test log and
stage09's 151-test log are retained as distinct dated stages. The final one
records 151 passing tests in 64.232 seconds, not physical binary acceptance.
The exact sources accompanying each numerical stage and the separately
versioned latest drivers identify which implementation was exercised.

The completed [dedicated actual-export comparison](build-hyperboloidal/pu-refinement-export-audit/README.md)
retains full coarse/fine band probes, the negative near-axis result, branch
and analytic/correction decomposition controls, and the final plot/script.
The ordinary band H maximum decreases 6.05609e-4 to 1.23291e-4, while the
narrow momentum layer decreases only 0.02196914 to 0.01445860. Both are
finite sampled observations, not global bounds or a convergence-order claim.
The [all-shell-join audit](build-hyperboloidal/all-shell-joins-audit/fine01/report.json)
uses actual automatic-sampler crossing stencils; finite derivative mismatches
and small-step roundoff floors remain documented. No blanket global C2 claim
is substituted for those measurements.

[SELECTED_CANDIDATE.md](SELECTED_CANDIDATE.md) and
[selected-candidate.json](selected-candidate.json) identify the fine working
archive, its exact hash, reproduction sources, independent checks and failed
full-qualification conditions. This selection is for further investigation.

The [final dedicated export figure](build-hyperboloidal/pu-refinement-export-audit/actual-export-refinement.png)
and [PDF](build-hyperboloidal/pu-refinement-export-audit/actual-export-refinement.pdf)
were visually checked after their final formatting corrections; the exact
plot script and `figure-sha256.json` accompany them. No numerical data changed
in those corrections. Dedicated PU controls use the unchanged parent arrays
with the explicit blend override; the selected archive records that override
in metadata, as explained in the selected-candidate index.
