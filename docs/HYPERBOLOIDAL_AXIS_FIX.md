# Prolate-core momentum correction

This correction changes the low-mode vector representation in the prolate
core. The scalar space, physical curved CTT equations, puncture splits,
domain maps, shell equations, hyperboloidal layer, scri conditions, lapse,
shift and C6 export weight are unchanged. The elliptic solution can respond
globally to the corrected core discretization; unchanged layer means
unchanged equations, free data and numerical treatment, not frozen solution
coefficients. The earlier candidate and failed controls remain available.

## Cause established by controlled comparisons

The previous narrow overlap scan found a momentum error concentrated near
the ordinary axis. The expanded audit distinguishes polar and radial
interpolation error on the same frozen fine solution:

| Sample rows | Maximum physical momentum norm |
| --- | ---: |
| Native radial and polar rows | 5.03e-12 |
| Native radial rows; polar midpoints/axis | 8.10e-7 |
| Radial midpoints; native polar rows | .0149253 |
| Radial and polar midpoints | .0196143 |

The two derivative implementations agree at shared points, independently
differentiated Chebyshev coefficients reproduce the result, and doubling
azimuthal quadrature changes the retained residual by only 4.86e-15.
The largest midpoint error in this control lies at compact radius .3767,
inside the shell's inner radius .4. It cannot originate in export blending.
Refining only the polar grid from 52 to 72 at radial resolution 40 makes
the expanded common-probe momentum maximum worse: .103407 to .122425.

The vector correction contains bounded first-order puncture cusps. For
example, f=(x-b)y/rho_plus=rho_plus*n_x*n_y has a directional corner in
the old m=1 prolate coefficient. Writing that mode with an explicit factor
1/D, where D=xi^2-eta^2, removes the coefficient corner. A global radial
polynomial otherwise spreads its interpolation error far along the axis.
The independent Cartesian manufactured-vector test reproduces this
mechanism using the full operator Delta W+grad(div W)/3. The corrected
40x52 and 56x72 operator errors are 1.03e-7 and 9.21e-12, compared with
.0871 and .0667 in the original representation. These are manufactured
controls, not binary constraint measurements.

Applying the rational low-mode space to the scalar as well was rejected.
It reduced momentum error but increased the coarse Hamiltonian maximum to
.0159822. Frozen scalar/vector substitutions locate that regression in the
scalar m=0 transverse Hessian. The scalar's leading puncture class already
fits the original space; the rational m=0 extension admits an unnecessary
leading angular sector. A coefficient conversion after the solve also
failed. The accepted change is a new coupled solve with the original
scalar space and corrected vector space.

## Implemented change

With q=sqrt(t*(1-eta^2)), xi=(1+t)/(1-t), and
D=xi^2-eta^2, the correction fields use

\[
u=\sum_m\frac{q^{|m|}P_m^u}{D^{\max(|m|-1,0)}}F_m(\varphi),
\qquad
w^i=\sum_m\frac{q^{|m|}P_m^i}{D^{\max(|m|-1,1)}}F_m(\varphi).
\]

At each focus (t=0, eta=sigma), vector-only tau rows impose

\[
P_0^i=0,\qquad -2\sigma\,\partial_tP_0^i-4\partial_\eta P_0^i=0,
\qquad P_{+1}^i=P_{-1}^i=0.
\]

They exclude poles and direction-dependent constant limits without
setting the permitted vector constant to zero. Scalar PDE rows are
retained. The field value, derivative, interface, preconditioner, JVP and
continuation-transfer paths all respect the different component spaces.
Both sine and cosine sectors and all three vector components remain.
No axis filter, excision, floor, source suppression, gauge modification or
dissipation change is involved.

The option is explicit and preserves old archive behavior:

```json
{"core": {"focus_order": 1, "constrained_low_modes": true,
          "low_mode_fields": "vector"}}
```

The derivation and limitations of the puncture expansion are in
[HYPERBOLOIDAL_CURVED_MATH.md](HYPERBOLOIDAL_CURVED_MATH.md).

## Three-resolution results

All three native solves converge, with weighted nonlinear residuals
1.86e-9, 3.85e-9 and 4.34e-9. Independent physical constraints are:

| Core grid | Shared axis/rod/puncture max abs(H) | Shared max norm(M) | Largest H across all checked sets | Largest norm(M) across all checked sets |
| --- | ---: | ---: | ---: | ---: |
| 40x52, m<=4 | 5.910e-4 | 1.646e-3 | 5.910e-4 | 5.574e-3 |
| 48x62, m<=5 | 2.499e-4 | 7.324e-4 | 2.599e-4 | 5.145e-3 |
| 56x72, m<=6 | 1.171e-4 | 4.016e-4 | 1.177e-4 | 5.741e-4 |

Here norm(M)=sqrt(gamma^{ij} M_i M_j). H and norm(M) have physical
inverse-length-squared units; multiply by M0^2=1/9 for dimensionless
values. The last two columns take the maximum of the common 41,983-point
audit, standard fixed probes and dense actual-export probes. Reporting
only the axis-plan maximum would miss the larger near-hole momentum
error at the coarse and middle resolutions. Both constraints decrease in
each of these three separately checked sets, although the dense momentum
improvement from coarse to middle is small.

On the same expanded plan, the old fine solution has H=.001452326 and
norm(M)=.062830663. Thus the corrected fine errors there are smaller by
factors 12.4 and 156.5. The old .01446 overlap estimate used narrower
coverage; expanding the probes found additional defects on the
inter-puncture rod. Re-evaluating the old archive with the updated runtime
reproduces the entire saved selector and independent-observer arrays
bit-for-bit. The baseline field has not changed.

The direct causal repeat uses the original radial/polar midpoint set,
without selecting new favorable positions. Its momentum maximum falls
from .019614337 to .000115386 (170-fold); independent Cartesian FD4
recovers the latter. The error at the old worst point is 5.36e-5, and at
the original r=.43 layer point it is 3.91e-5. The normalized m=1 radial
and polar coefficient tails decrease by factors 4565 and 5229. This
supports removal of the identified coefficient-corner pollution; it does
not establish spectral convergence of all remaining puncture terms.

Improvement is not uniform point by point. Relative to the old fine
solution, the standard fixed-set maxima change from H=9.802e-5 and
norm(M)=2.900e-4 to 1.061e-4 and 4.195e-4. The dense export maxima change
from 1.108e-4 and 6.536e-4 to 1.177e-4 and 5.741e-4. These modest local
tradeoffs are retained alongside the much larger reduction of the old
axis/rod error. The three corrected resolutions are the relevant
same-basis convergence comparison.

The 163-test suite passes, including the independent cusp operator,
coupled curved manufactured equations, second-order JVP difference
convergence, native nonlinear recovery, component-specific scalar weights,
and bidirectional continuation transfer. The original 1,062-file evidence
manifest also verifies unchanged. The final fine analytic scri Robin
defect is 7.01e-13 or less; null-normal and leading shear defects are
2.23e-16 or less.

The complete production N12 initial-RHS regression also passes without
changing the production code or rebuilding its verified cached executable.
It covers 34 Cartesian leaves, 72 shell blocks, 229,392 volume points and
864 scri points, including volume/surface reconstruction, angular and
interface operators, inclusive radial nodes and KO=.1. The complete audit,
including setup and export, takes 74.65 seconds. It makes two RHS calls
(native reference and corrected binary), with zero evolution steps.
The corrected binary gives clock defect 8.96e-11,
geometric-pole defect 7.08e-10, null defect 8.89e-16, shift-normal defect
6.44e-16 and differential-D defect zero. These match the previous boundary
audit's scale. The outer lapse and shift remain byte-identical to the
production reference. This is a boundary compatibility regression, not a
test of resolved horizons or evolution stability.

The selected fine archive is
`build-hyperboloidal/axis-fix/vector-56x72/smooth-export-01/solution.npz`
within the new evidence package, SHA-256
`47a7f99ae8895259042483ba8b353057c844ae5e15c9e18bfc1b429fc96dcf70`.
Its numerical arrays are unchanged from the converged fine solve; its
metadata explicitly selects the established C6 blend. The raw solve's
default hard-switch export is not the selected evolution input.

![Core constraint refinement](../build-hyperboloidal/axis-fix/vector-refinement-figure-01/core-axis-refinement.png)

The dotted reference is the previous fine solution on the expanded shared
scan. Independent FD4 evaluates selected extrema, rather than every scan
position. The gray level is not the legacy result on each of the other
two probe sets.

## Validation design and reproduction

The three resolutions are core 40x52/m4, 48x62/m5 and 56x72/m6, with
25, 29 and 33 azimuthal quadrature points. Every run uses the same shell
N44/ell10, shell boundaries, maps and physical free data. The nonlinear
stopping tolerance is 1e-8. Tests compare the complete actual C6 export,
including all blend derivatives; a forced extension of an unused core
branch is identified separately.

The common 41,983-position plan includes all three grids' radial and polar
midpoints, fixed and shrinking angles, both puncture neighborhoods and
the inter-puncture rod. A separate 87-point fixed observer and 1,240-point
stratified scan cover broader near-hole directions and the shell. Extrema
selected from spectral derivatives are checked with independent Cartesian
ADM constraints at up to 24 distinct selected positions and four FD4
spacings. Observer spacings are scaled to the
distance from a puncture; artificial cancellation from vanishing transverse
offsets is recorded as an unsuccessful observer control.

These are sampled maxima, not volume L2 norms, horizon-exterior norms or
global error bounds. The probes exclude singular puncture points; no
horizon-based excision is used. The closest shared-plan puncture-neighborhood radius is .005;
the separate standard fixed observer includes radius .002.
The radial/polar/Fourier resolutions change together, so a finite sequence
of decreasing errors does not establish an asymptotic convergence order
or exponential convergence.

The exact configurations are
`validation/hyperboloidal/configurations/curved-binary-axis-{coarse,middle,fine}.json`.
The new evidence package at `validation/hyperboloidal/evidence/axis-fix/`
contains frozen source/native-library receipts, all three solutions,
validation plans, reports, plots and negative controls. Its README and
selected-candidate index give the archive paths and hashes. The preceding
sealed `evidence/curved-binary/` package is unchanged.

From the repository root, use a Python environment with the dependencies
of the existing hyperboloidal validation and a built native library:

```sh
make -f Makefile.hyperboloidal -j64 test PYTHON=/path/to/venv/bin/python
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=python:validation/hyperboloidal
/path/to/venv/bin/python validation/hyperboloidal/run_binary.py \
  --configuration validation/hyperboloidal/configurations/curved-binary-axis-fine.json \
  --library build-hyperboloidal/libHyperboloidalKrylov.dylib \
  --initial-archive /path/to/saved/continuation/solution.npz \
  --stopping native --tolerance 1e-8 --walltime 900 \
  --output /path/to/new/fine-run
```

The original launches use saved all-field solutions as continuation
guesses; their exact paths and hashes are retained, including the failed
scalar accuracy checks. A guess is not the final vector-only solution.
For observation without another solve, run `audit_core_axis.py run` with
the saved `--archive`, common `--plan`, frozen `--runtime-root`, and a new
`--output`; `compare_core_axis.py` checks shared plans and physical/shell/map
invariants before comparison. `prepare_binary_export.py` records the
existing C6 blend in a separate export archive without changing numerical
coefficients. `plot_core_axis.py` regenerates the saved convergence plot.
