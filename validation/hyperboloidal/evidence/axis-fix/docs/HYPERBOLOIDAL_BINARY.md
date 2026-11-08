# Curved hyperboloidal binary initial data: implementation and qualification

The curved solver now constructs a binary candidate with independently
checked constraints and an evolution-compatible export. It is not yet a
qualified binary evolution dataset. The independently validated Schwarzschild construction
in `HYPERBOLOIDAL.md` remains unchanged. A small projected nonlinear residual
does not certify the physical constraints between collocation points.

## Requested first configuration

The input seed parameters are total mass M=1/3, equal masses, aligned
dimensionless spins 0.7, and coordinate separation 12M. The physical seed
coordinates are (+/-2,0,0); the compact coordinates are x=kX with
k=0.10116863541976967. Tangential momenta are +/-0.027298887251169655 and
the inward radial momentum magnitude is 0.000154320987654321. The tangential
estimate is the equal-aligned specialization of Eq. A2 through 3.5PN in
[Ramos-Buades, Husa and Pratten](https://arxiv.org/abs/1810.00036); the radial
estimate is only leading quadrupole radiation reaction. Neither the actual
horizon charges nor orbital eccentricity are fixed by those input labels.

The interior uses the native curved Kerr wormhole metric in
[Liu--Etienne--Shapiro coordinates](https://arxiv.org/abs/1001.4077), rather
than a spinning trumpet. The implemented first construction superposes
**unboosted** Kerr metrics and spin curvature, adds a contravariant orbital
Bowen--York tensor, reprojects its trace with the final curved metric, and
solves the full curved vacuum CTT equations. This is a curved CTT binary
family; it is not an exact pair of Lorentz-boosted HiSpID seeds. The native
boosted API is retained separately but its stronger puncture singularities
are not qualified by this binary ansatz. No inner source suppression or
metric flattening is used to claim vacuum constraint satisfaction.

`HYPERBOLOIDAL_CURVED_MATH.md` specifies the equations, puncture logarithm,
outer regularity, conformal transformations, and limitations in detail.

## Current core correction and three-resolution check

The vector-only puncture-basis correction described in
[HYPERBOLOIDAL_AXIS_FIX.md](HYPERBOLOIDAL_AXIS_FIX.md) supersedes the
ordinary-axis diagnosis and proposed polar refinement below. The defect
was primarily radial interpolation pollution from the vector coefficient's
puncture corner. On the original radial/polar midpoint probes, momentum
falls from .0196143 to .000115386, about 170-fold. An all-field basis
change was rejected because it degraded the scalar Hessian; the accepted
implementation retains the original scalar space.

With identical shell N44/ell10 and unchanged layer, free data, maps and
export, core 40x52/m4, 48x62/m5 and 56x72/m6 give largest independently
checked H maxima 5.910e-4, 2.599e-4 and 1.177e-4, and momentum-norm
maxima 5.574e-3, 5.145e-3 and 5.741e-4 across the three saved probe sets.
The shared 41,983-point axis/rod/puncture audit also decreases at every
resolution. These are sampled physical maxima, not global bounds, and
do not establish an asymptotic convergence order. All 163 tests pass.

The new `evidence/axis-fix/` package records the selected fine vector-only
smooth export, exact configurations, frozen sources, negative controls,
independent observers and comparison plots. Use its selected-candidate
index for the current archive. The earlier evidence package and its
historical claims below remain unchanged. Component horizon charges,
eccentricity and binary evolution stability are still unqualified.

## Prior candidate and matched refinement (before the axis correction)

This section records the preceding stage. Its next-test recommendation
and selected archive are superseded by the core correction above.

Use `binary-rational-refinement-01/smooth-export-01/solution.npz` under
the evidence bundle's `build-hyperboloidal/`. This archive records the
explicit C6 overlap export; its coefficient arrays are bit-identical to
the corresponding raw solve. Its SHA-256 is
`b08c8161acbf1d870dc8a91b7d2b590f26f7e53447153e2c4659e965fedf1d11`.
The raw hard-switch archive must not be substituted for it in an evolution.

**The remaining limiting defect is a narrow ordinary-axis layer in the
prolate core.** Targeted overlap probes independently find max norm(M)
0.0219691 on the coarse state and 0.0144586 on the fine state: only a
1.52-fold decrease, with the peak narrowing toward the axis. The broad
fixed and stratified probes below miss this layer. At the fine peak
(r=.43, polar angle .01 about the binary x-axis), the explicit core gives
0.0145596, the explicit shell about 1.97e-6, and the actual smooth export
0.0144586. Thus the large residual is inherited primarily from the core;
it is not removed by smooth export. Four independent FD spacings reproduce
it. This prevents declaring the full binary field resolved or ready for a
production evolution, despite substantial improvement on the broader sets.

At that fine peak, the weighted inherited branch momentum has norm
0.0142060 and the blend-weight derivative contribution has norm 0.000253852
(1.76% of the total norm). Core correction contributions are dominated by
|m|=1, followed by m=0 and |m|=2; all |m|>=3 contributions are below 5e-7.
The peak lies between the first two polar collocation rows, at angles
approximately .00737 and .02215. These checks support an unresolved
meridional collocation layer, rather than primarily an azimuthal truncation
or blend-weight defect. They do not uniquely identify a defective basis or
an endpoint boundary condition.

The smallest next controlled test is a change confined to the core's polar
resolution or ordinary-axis treatment, with all free data, radial geometry,
shells, gauge and export weight held fixed. Its acceptance must include the
existing shrinking-angle probes, new collocation midpoints, complete
operator linearization checks if rows change, and independent ADM observer
refinement. Moving the blend inward would discard some core error but
increase weight derivatives; the present evidence does not justify an
untested replacement interval. No gauge change, extra dissipation or long
binary evolution is justified by this initial-data defect.

The following comparison keeps the physical free data, puncture split,
domain boundaries, and smooth export fixed. Independent Cartesian ADM
constraints use the same 87 off-grid positions and four FD4 spacings.

| Numerical grid | Native projected residual | max abs(H) | max norm(M) |
| --- | ---: | ---: | ---: |
| Core 40x52, m<=4; shell N36, ell<=8 | 2.830e-9 | 3.253e-4 | 3.890e-3 |
| Core 56x72, m<=6; shell N44, ell<=10 | 3.647e-9 | 9.802e-5 | 2.900e-4 |

These are physical inverse-length-squared constraints, not the nonlinear
solver's scaled residual. Multiply by M0^2=1/9 for dimensionless values.
The fixed-probe errors decrease by factors 3.32 and 13.41. A deterministic
1240-position stratified scan, followed by independent checks of its
selected extrema, gives actual smooth-export H/M maxima of
4.583e-4/5.432e-3 (coarse) and 1.108e-4/6.536e-4 (fine).
Dedicated overlap scans find additional extrema; these sparse-set numbers
must not be treated as global bounds; the axis-layer check above supersedes
them as the largest observed momentum defect. Two resolutions do not establish an
asymptotic convergence order. The figure in
`figures/smooth-export-refinement-01/` shows the identical near-puncture probes.

Three diagnosed defects required separate fixes: the local puncture-log
taper produced large momentum errors; the compact companion attenuation
produced large Hamiltonian errors; and a hard core/shell export switch
introduced a field jump. The selected construction uses a global analytic
logarithm inside the core, rational fourth-order companion attenuation,
and a C6 blend of total phi/W over [.41,.49]. Ahat is reconstructed from
the blended W with all weight derivatives included. This changes the
represented export and adds measurable constraint residuals; it is not a
constraint projection. The detailed causal controls below retain the
unsuccessful alternatives.

The hard export's crossing-stencil Hamiltonian error grew from 11.71 to
749.46 as the observer spacing was halved three times. The smooth export
removes that divergence in the checked band, endpoint and join stencils.
C6 blending does not make the constituent spectral shell joins globally
C2: those joins impose values and first derivatives only.

On the fine candidate, the analytic scri Robin defect is 2.44e-13 or less,
and null/shear defects are 2.23e-16 or less. The actual production N12
initial-RHS audit gives clock 8.97e-11, geometric pole 7.08e-10, trace
3.55e-10, null 8.89e-16, shift-normal compatibility 7.04e-16 and
differential-D compatibility zero. It exercises the full CPU volume,
surface, angular, interface and KO=.1 operator, with no time steps.
The native outer lapse and shift are preserved byte-for-byte; D=Lambda
is exact initially. The run took 76 seconds, including setup and export.
The N12 mesh still does not resolve the component horizons, and its large
interior RHS rates prohibit treating this boundary audit as an evolution
stability test.

The fine candidate's nonspherical coordinate-sphere Hawking masses at
r=.94,.97,.99 are .3346839644, .3346918606, .3346928888. The collar limit
is .3346929270 = 1.004079 times the total input seed mass. Angular
quadrature changes are below 1.8e-11; this is not horizon-mass calibration.
The built-in FastFlow searches described below have not passed tolerance,
so component masses/spins and quasi-circular eccentricity remain unmeasured.
No binary evolution has been run. The final runtime regression suite
passes 151 tests in 64.232 seconds (`curved-tests-09.log`).

## Slicing and evolution conversion

The mean curvature is zero in the central region and follows the existing
Schwarzschild reference profile to K=-3 in the exact CMC collar [.97,1].
The conformal metric and seed curvature are localized by C6 functions
between compact radii .45 and .60, before the Omega/K transition. This is
prescribed non-CMC CTT free data; it is not a known binary height function.

The exported evolution fields include det(h) normalization and the nonzero
contracted conformal connection. Initial Theta=0, D=Lambda and B=J=0 match
the current auxiliary conventions. The binary exporter uses a puncture
precollapsed lapse alpha_bar=Omega^2/(k phi^2) in the core and blends to the
unchanged production reference lapse in [.45,.60]. The shift uses the
production reference profile. This places lapse collapse at the two
punctures, rather than incorrectly at the binary midpoint. None of these
choices changes the production evolution equations or establishes that the
initial gauge is stationary.

The actual N12 production mesh does not resolve these component horizons;
the holes are in spherical patches at r~.2023 and their isolated seed
coordinate radius is only .00723. A complete N12 initial RHS audit is an
export/scri-discretization test, not binary evolution qualification.

One complete production audit of the unqualified core-zero pilot used
34 Cartesian leaves, 72 shell blocks, 229392 volume points and 864 scri
points. It evaluated both native and exported data with the current full
CPU RHS, including angular/mixed derivatives, interpolation, KO=.1 and
seven-node inclusive-endpoint reconstruction, in 45.6 seconds. It took no
time steps. The exported null residual was 8.88e-16, normal-shift
compatibility 6.35e-16, differential-D compatibility zero, clock defect
1.45e-8, geometric pole 1.12e-7 and regularity trace 5.62e-8. The reference
Schwarzschild clock/pole were at roundoff, so the binary defects are finite
discretization errors, not roundoff identities. Their resolution dependence
remains to be established.

Shift bytes match the native gauge everywhere; lapse bytes match outside
r=.60, including scri. Initial D-Lambda is exactly zero. Large interior RHS
rates remain on this coarse data and mesh (up to 706 near Cartesian block
boundaries). Differences from a distinct Schwarzschild solution are not
interpolation-error estimates. This audit establishes neither physical
constraint accuracy, evolution stability nor resident-GPU equivalence.

## Coupled discretization and independent checks

The domain is a finite two-focus prolate patch overlapping spherical
Chebyshev shells. All Cartesian vector components, sine/cosine Fourier
modes, and spherical harmonics in the configured truncation remain. Both
patches solve the same curved equations in the overlap. Dirichlet
interpolation couples the outer spheroid to the shells and the inner
sphere back to the core. Shell joins enforce values and radial derivatives.
An exact outer chart phi=1+Omega^3 w retains angular dependence and imposes
w_r+3w=0 at scri.

Validation is deliberately separated into:

- Local geometric identities, independent manufactured curved sources,
  finite-difference Jacobian checks, and cross-patch coupling tests.
- Nonlinear convergence of the projected discrete equations.
- Independent Cartesian ADM constraints from only gamma, K and sampled
  derivatives, with observer-step refinement and oversampled angular probes.
- Agreement of values and derivatives in the overlap, puncture behavior,
  scri Robin/null/shear conditions, and the complete production initial RHS.
- Built-in nonspherical FastFlow horizons and physical mass diagnostics.

The horizon bridge uses the actual production FastFlow implementation. Its
single-Kerr controls recover the input mass and spin, including a rotated
spin and displaced finder center. Spin is measured using the production
coordinate rotational fields, not a separate approximate-Killing-vector
solver. No binary horizon result should be treated as calibrated until
the physical constraint and resolution checks pass.

The scalar-window01 diagnostic reached its 120-second limit for both holes
without returning a horizon. Its original bridge did not preserve partial
iteration diagnostics; that reporting limitation is fixed in the standalone
bridge, with an exact-Kerr interruption regression. The failed receipts remain
unchanged and do not supply masses or spins.

For the later rational4/global-core N40 candidate, both fixed-parameter searches
at lmax=8, ntheta=12 completed 300 iterations within 191 seconds per hole.
Their final RMS outgoing expansions were 1.3994e-5, above the unchanged 1e-8
criterion. In the last 100 native verbose rows, trial area, spin magnitude and
mean radius were constant at printed increments 1e-7, 1e-9 and 1e-10, while the
integrated mean expansion fell by about 4900 times. Those trial integrals are
not accepted horizon charges. The near-zero mean with finite RMS identifies a
strongly nonuniform final residual; the logs do not contain an RMS time series
or angular spectrum that would isolate its cause.

One controlled angular check on hole 0 retained the same geometry, initial
center/radius, flow coefficient .02, 300-iteration cap and convergence
tolerances, increasing to lmax=12, ntheta=16. It ended after 334 seconds with
RMS 3.8524e-6, a 3.63-fold reduction, but still did not meet the criterion.
Angular resolution therefore contributes materially; convergence, individual
horizon masses/spins and quasi-circular calibration remain unestablished.
No tolerance was relaxed and no found surface was exported. These N40 trial
surfaces lie inside global radius .210, so a separate export blend supported
only in [.41,.49] does not modify their local geometry. Full receipts, frozen
source and native iteration histories are retained in the evidence bundle.

## Reproduction

Use a Python environment containing NumPy and SciPy. The free-data bridge
compiles native header-only Kerr geometry with a content-addressed library;
the general Krylov solver is the repository implementation.

```sh
make -f Makefile.hyperboloidal -j64 test PYTHON=/path/to/python
PYTHONPATH=python /path/to/python validation/hyperboloidal/run_binary.py \
  --configuration /path/to/configuration.json \
  --output build-hyperboloidal/new-binary-run \
  --library build-hyperboloidal/libHyperboloidalKrylov.dylib \
  --stopping native --tolerance 1e-7 --walltime 300
PYTHONPATH=python /path/to/python validation/hyperboloidal/validate_binary.py \
  --archive build-hyperboloidal/new-binary-run/solution.npz \
  --output build-hyperboloidal/new-binary-validation
```

For the selected overlapping domain, prepare the declared smooth export
before independent validation or evolution conversion:

```sh
PYTHONPATH=python /path/to/python validation/hyperboloidal/prepare_binary_export.py \
  --archive build-hyperboloidal/new-binary-run/solution.npz \
  --output build-hyperboloidal/new-binary-export --blend-radii .41 .49
PYTHONPATH=python /path/to/python validation/hyperboloidal/validate_binary.py \
  --archive build-hyperboloidal/new-binary-export/solution.npz \
  --output build-hyperboloidal/new-binary-export/independent-validation-01
PYTHONPATH=python /path/to/python validation/hyperboloidal/scan_binary.py \
  --archive build-hyperboloidal/new-binary-export/solution.npz \
  --output build-hyperboloidal/new-binary-export/stratified-scan-01
```

The preparation receipt records unchanged numerical arrays and the changed
sampling configuration; it does not declare physical acceptance.
The exact two saved numerical configurations are provided as
`validation/hyperboloidal/configurations/curved-binary-coarse.json` and
`curved-binary-fine.json`. The recorded fine solve used
`--initial-archive` with the raw coarse solution, native tolerance 1e-8,
and a bounded wall budget. Use raw solve archives for continuation and
the explicit smooth-export archives for physical/evolution sampling.

Linux builds use `.so` for the Krylov library. Output directories must be
new, so failed evidence is never overwritten. The driver saves accepted
checkpoints, nonlinear history, configuration, source hashes and source
snapshots. A `converged` native stop labels only the projected solve;
`physical_qualification` explicitly remains separate. The independent
validator reports measured errors and does not silently promote a dataset
to accepted status. Production RHS and FastFlow checks additionally need a
production AthenaK/Kokkos checkout; their APIs accept explicit source/build
paths and record the actual dependencies.

## Recorded numerical stages

All binary stages below remain **physically unqualified**. The nonlinear
stopping criterion is a projected collocation residual, whereas the table
uses a separate Cartesian ADM observer at the same 87 off-grid probes.
Numbers have physical constraint units; multiply by M^2=1/9 for the
dimensionless norms. These are sampled maxima, not global bounds or L2
norms. The momentum entry uses the physical metric to norm the covector.

| Stage | Core / shell truncation | max abs(H) | max norm(M) |
| --- | --- | ---: | ---: |
| Original pilot | 12x16, m<=3 / N20, ell<=3 | 7.57 | 5.73 |
| Core-zero pilot | same | 7.59 | 5.52 |
| Focus-order-one, corrected preconditioner | 28x36, m<=4 / N30, ell<=4 | 6.479 | 0.607 |
| Native scalar sum | same | 1.114 | 0.616 |
| Matched refinement | 40x52, m<=4 / N36, ell<=8 | 0.5713 | 0.3879 |
| Scalar taper moved to [.60,r0] | same finer grid | 0.2186 | 0.3872 |
| Constrained rational low modes | same finer grid and splits | 0.2172 | 0.4108 |
| Global logarithm in core only | same finer grid; original low modes | 0.2153 | 0.003895 |
| Rational companion attenuation | same finer grid; changed free-data family | 0.0003253 | 0.003890 |
| Matched rational-family refinement | 56x72, m<=6 / N44, ell<=10 | 0.00009802 | 0.0002900 |

The matched refinement and subsequent scalar-split change are different
experiments, not a three-point resolution sequence. A denser deterministic
scan of 1240 distinct locations selects extrema for a separate four-step
ADM finite-difference check. On the scalar-window stage it finds
abs(H)=0.3525 and norm(M)=0.3761; the standard probes independently find
the slightly larger momentum maximum above. The selected scalar extreme
is near a companion attenuation region; the momentum extreme is near the
puncture logarithm window. The last observer-step changes are much smaller
than these defects. No binary horizon or evolution has been certified.

The versioned evidence bundle is
`validation/hyperboloidal/evidence/curved-binary/`. It preserves failed
attempts, the actual coefficient archives, source snapshots, independent
checks, and figure reproduction scripts. Its manifest hashes every
included file. A three-curve figure in
`figures/refinement-and-scalar-window-01/` separates the fixed-free-data
refinement from the scalar-split change.

### Causal controls and retained limitations

The first core12x16, m<=3 / shellN20, ell<=3 pilot attained weighted
projected residual 3.03e-8, while independent sampled |H| reached 7.57 and
physical momentum norm 5.73. Observer-step differences were much smaller,
so these were discretization errors rather than observer noise. The
largest errors were near the companion cutoff and overlap. A second pilot
using the explicit `background_vector='core-zero'` boundary choice reached
4.07e-9 projected residual but still |H|=7.59 and |M|=5.52 independently.
This boundary choice did not cure the dominant error.

A focused 28x36, m<=4 / shellN30, ell<=4 run failed its first line search.
An exactly reproduced Newton step had max |delta W|~1.12e6 and
max |delta Ahat|~2.01e8 near the overlap. Actual-direction finite differences
verified the Jacobian's quadratic regime. Smaller steps than the default
line-search cutoff decrease the projected norm but make negligible progress;
this was not evidence that extending the line search fixes the problem.

The eliminated-boundary scalar flat Laplacian had negative eigenvalues and
no near-zero scalar tau mode. Physical equation weights greatly worsened
conditioning, but one controlled replacement by the natural prolate
geometric weight produced almost the same bad update (direction cosine
0.999999937). The update also generated large discarded m=5,6 momentum
content. These findings rule out a simple scalar boundary instability or
weight-only remedy and motivate checking the puncture basis and angular
resolution before accepting a binary state.

The next-term puncture analysis independently requires an m=2 component of
order rho log rho after leading-log subtraction. The original full q^|m|
factor consequently requires coefficients diverging as log(rho)/rho.
This is a representation/conditioning defect, not proof that the union of
finite polynomial spaces cannot converge in a weaker norm. The optional
focus-order-one basis keeps the ordinary-axis order |m| while allowing
rho log^k rho behavior at each puncture. Its implementation and bounded
validation are tracked separately from the preserved legacy results.

The first focus-order-one solve removed the large Newton excursion but
exposed a separate preconditioner defect: finite differences had been
applied to the known D^(-p) focus factor. Differentiating that factor
analytically, while retaining finite differences only on the unknown
polynomial, reduced one matched linear solve from a failure after 500
iterations to 26 iterations. The actual spectral equations and Jacobian
were unchanged. The complete projected nonlinear solve then converged.

The native scalar sum avoids inserting a companion cutoff into the
singular analytic scalar seed. Moving only its outer taper from [.45,.60]
to [.60,r0] removes a large prescribed variation from the prolate patch;
those new endpoints coincide with spherical-shell boundaries. Both are
analytic split choices, with continuation accounting for the exact change
in the prescribed field. They do not alter the continuum free metric,
mean curvature, orbital tensor, or boundary data.

Two plausible vector corrections failed bounded causal controls and were
not selected as improvements. Broadening the fixed logarithm cutoff from
[.005,.012] to [.04,.12] reduced prescribed derivatives but worsened the
off-grid momentum and overlap errors. Adding the next unknown-dependent
local rho angular completion with the original narrow cutoff also worsened
interpolation and derivative errors. A mathematically correct local
expansion does not by itself establish a useful global discretization.

The original low m=0,1 basis still leaves angular corner singularities
when representing rho times a quadrupole. An explicit experimental
`constrained_low_modes` option replaces their factors by 1/D and q/D,
respectively, and imposes endpoint numerator conditions for finite,
direction-independent limits. It retains full ordinary-axis powers and
all vector components. Its manufactured derivative, coupled-equation,
Jacobian, and transfer controls are separate from the vacuum-binary
qualification. The option is off by default. Raw endpoint value and
direction defects must be checked; a normalized tau residual alone is
insufficient. The full construction and remaining logarithmic regularity
are documented in `HYPERBOLOIDAL_CURVED_MATH.md`.

The actual bounded binary trial converged to projected residual 9.97e-10
in 126.5 seconds, with raw focus value defects below 6e-16 and direction
defects below 4e-12. It did **not** improve the physical momentum error:
the fixed probes give 0.4108 and the denser scan 0.4216, versus 0.3872 and
0.3761 before the change. The manufactured cusp improvement therefore
does not identify the dominant finite-radius binary error. This negative
result is retained separately; the rational low-mode option remains off in
the subsequent selected split. Transition-surface representation requires
further diagnosis before another physical qualification claim.

The next control removed the puncture-centered logarithm cutoff entirely
inside the prolate patch. The raw analytic logarithms are continued to the
scalar outer window [.60,r0]. This is permissible because the prescribed
parametrix only needs its local singular part fixed; away from a puncture
its smooth continuation is an analytic split choice. Using that same split
in the shell degraded angular projection, so the implemented
`core_log_profile='global'` keeps the old shell split. Both interface
conditions include the fixed difference of analytic fields and match the
total phi/W. Their Jacobian offsets vanish. The sampler uses the selected
patch's analytic fields; a manufactured coupled system and full-Jacobian
test check both interface signs and the sampler.

On the same grid, the resulting vacuum solve attained projected residual
1.28e-9 in 159.1 seconds. Fixed-probe momentum decreased from 0.3872 to
0.003895, while the independent dense check gives 0.005472. Hamiltonian
errors remain 0.2153 and 0.3524. This approximately hundredfold fixed-probe
momentum improvement identifies the small local logarithm transition as a
substantial numerical error source. It is not a change to the physical
free data or evidence that the remaining constraints are resolved. Near
rho=.007/.010, over 93%/98% of the remaining momentum Fourier power lies
above the solved m=4; the absolute high-mode power is nearly unchanged.
The Hamiltonian error remains overwhelmingly low-mode and localized near
the companion attenuation region. These support separate angular and
meridional checks instead of additional gauge or dissipation changes.

The subsequent optional `companion_profile='rational4'` uses

\[
 f_A=\frac{\rho_B^4}{\rho_B^4+(L/d)^4\rho_A^4},\qquad
 L=(.015+.04)/2=.0275,
\]

where d is the compact separation. This preserves f_A=1+O(rho_A^4)
at the retained puncture and suppresses the companion as O(rho_B^4).
It is a declared change to the physical h/M free data, not an analytic
split or a modification of the vacuum constraint equations. Native jet,
trace, positivity and puncture-source controls precede its use. ABI3's
default compact branch reproduces all 41 preserved ABI2 fields exactly.
The continuation driver rejects passing a different free metric off as a
split-only continuation; this family was solved from a fresh initial guess.

Its 40x52, m<=4 / N36, ell<=8 solve attained projected residual 2.83e-9
in 127.4 seconds. Independent fixed probes give H=0.0003253 and
norm(M)=0.003890; the dense composite scan finds H=0.0004582 and
norm(M)=0.005432, with separately checked finite-difference extrema.
Unused outer-core points can have larger residuals and are labeled
separately. These historical branchwise diagnostics preceded the matched
refinement and smooth-export validation reported above. The contemporaneous
suite passed 145 tests (`curved-tests-08.log`); the later 151-test record
includes the actual optional blend and automatic-export selector tests.

Outer w alone is not a mass diagnostic: in the stated collar the Hawking
limit is the angular average of 8w+Ahat_nn/2. The two unqualified pilots
give limits 1.35823 and 1.31019; large contributions cancel in this sum.
Direct nonspherical finite-radius integrals and angular quadrature checks
confirm those diagnostic values. They are not calibrated binary masses.

On the matched-refinement state the same nonspherical Hawking calculation
instead gives a scri limit 0.319545422387, or 0.9586363 times the total seed
mass. Its two terms are -0.415768424466 and +0.735313846854. Finite-radius
values at .94, .97, .99 approach this limit and angular orders 12,24,36
agree within 2.1e-12. This is a geometric diagnostic of that unqualified
state, not a horizon-mass calibration or a measured binding energy.
