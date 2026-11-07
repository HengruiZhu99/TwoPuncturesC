# Hyperboloidal puncture initial data

This backend starts from `codex/hispid-trumpet` at
`408467297e4ecebdc65fbca9dc515f4bbe97d9a4`, on the isolated branch
`codex/hyperboloidal-initial-data`. It uses a regular wormhole puncture, not the
optional trumpet geometry. The inherited asymptotically flat solvers and the
evolution repository are unchanged.

## Scope and equations

The implemented initial backend has a flat conformal metric, a finite compact
domain including the puncture limit and scri, and four coupled unknowns: a
regular scalar and three Cartesian vector components. It retains every real
spherical-harmonic mode through the chosen angular degree. It is not a radial
solver disguised as a 3D implementation. Curved Kerr conformal metrics are not implemented. Omega and K are radial
free functions in this backend; the four unknown fields retain their angular
dependence. Off-center punctures and binary data are not yet qualified.

Use gamma_ij=Psi^4 delta_ij, Psi=phi/sqrt(Omega), and
Ahat_ij=M_ij+(L W)_ij. The physical extrinsic curvature is
K_ij=Psi^-2 Ahat_ij+gamma_ij K/3. Away from the punctures the equations are

```
Hreg = Omega^2 Delta(phi) - Omega grad(Omega).grad(phi)
     + [3|grad(Omega)|^2/4 - Omega Delta(Omega)/2] phi
     - K^2 phi^5/12 + Omega^6 Ahat^2/(8 phi^7) = 0
Mhat = Delta(W) + grad(div(W))/3 + div(M)
     - (2/3) phi^6 Omega^-3 grad(K) = 0.
```

The prescribed K is independent of the nonlinear iterate. The current
Schwarzschild benchmark uses the actual production profile
K=-3 S-r S'/a, including its overshoot, rather than replacing it by -3 S.
Only Omega, its derivatives, K, its derivative, and the puncture coefficient
enter the solve. Exact phi and curvature are comparison data only. The seed
tensor is zero in the Schwarzschild solve: the longitudinal curvature is
solved, not copied from the reference.

In the inner domains phi=sum_a c_a/|x-x_a|+u. The singular factors have analytic
gradients and zero Laplacian away from the punctures. For the present centered
wormhole, c=M sqrt(k Omega_0)/2, with M=1/3, Omega_0=.42, and
k=.10116863541976967. The first domain includes r=0; it is not truncated at an
artificial inner Dirichlet surface. Regular harmonic endpoint rows impose
zero radial derivative for ell=0 and zero value for ell>0.

In the last domain, where Omega=(1-r^2)/2 and K=-3 exactly, the optional outer
chart uses phi=1+Omega^3 w. Its stable scalar equation is

```
Hreg/Omega^4 = Omega Delta(w) + 5 grad(Omega).grad(w) - 15 w
    - 7.5 Omega^2 w^2 - 7.5 Omega^5 w^3
    - 3.75 Omega^8 w^4 - .75 Omega^11 w^5
    + Omega^2 Ahat^2/(8 phi^7) = 0.
```

The endpoint equation is w_r+3w=0. This replaces the scalar outer row; it does
not add boundary conditions to the original problem. Physical phi and its
first radial derivative match across the chart interface. All angular modes
of w at scri remain available. The scalar indicial roots are 3 and -1. For
this exact flat/CMC collar and smooth Ahat, there is no resonant order-three
forcing requiring an Omega^3 log(Omega) term. That statement does not cover
arbitrary curved or non-CMC outer collars.

Factoring the falloff avoids reconstructing phi'' at scri by subtracting large
nearly equal polynomial derivatives. The tests explicitly perturb the Robin
condition: automatically vanishing phi'/phi'' is not counted as proof that the
boundary equation was solved.

## Discretization and nonlinear solve

Radial Chebyshev--Lobatto domains meet with value and first-derivative
continuity. Gauss--Legendre/Fourier quadrature represents full real spherical
harmonics. Cartesian gradients and Hessians retain the required extra angular
degree in intermediate derivatives. Constant subtraction in radial
differentiation and angular projection changes rounding, not the represented
polynomial or equations.

Newton uses an analytic coupled Jacobian-vector product, positivity checks,
and a residual-L2 line search. The native equation-independent LGMRES engine
is the existing `PunctureKrylov.c`. A mode-separated radial approximate inverse
is used only for preconditioning; the residual retains all angular and vector
couplings. Fixed positive row weights improve conditioning and are included
in the Jacobian and inverse consistently. The raw native equations remain
available for diagnostics. In the outer chart the raw scalar equation means
Hreg/Omega^4, not Hreg.

Native weighted stopping trials reached float64 derivative cancellation floors;
those failed states are retained. The final vacuum stopping policy requires
actual discrete physical Hamiltonian and covariant momentum residuals, and
unscaled boundary/interface residuals, each below 1e-8. This checks the physical
equations directly: Hphys=-8 phi^-5 Hreg and M_i=Omega^3 phi^-6 Mhat_i. It does
not change Newton's fixed-weight equations or Jacobian. The native residual is
still recorded and is not falsely reported as meeting its old stopping gate.
Manufactured-source tests retain their native stopping policy. Independent
off-grid physical and scri criteria are additional acceptance gates.

## Reproduction

The Python backend requires NumPy and SciPy. Build the small native Krylov
library and run the tests without rebuilding the inherited HiSpID solver:

```sh
make -f Makefile.hyperboloidal -j64
make -f Makefile.hyperboloidal test PYTHON=/path/to/python
make -f Makefile.hyperboloidal schwarzschild PYTHON=/path/to/python
make -f Makefile.hyperboloidal verify-schwarzschild PYTHON=/path/to/python
```

`validation/hyperboloidal/run_schwarzschild.py` starts all three radial resolutions
from a simple scalar guess and small nonspherical vector perturbations. It
does not read exact solution fields to make the initial guess. The domain
breaks are 0, r0, rOmega, .83, .9, .94, .97, 1. Counts 20, 30 and 36 refer to nodes per
radial domain, not AthenaK block resolution; ell_max=2 retains all nine modes
for each field. The split at .83 resolves the sharp prescribed-K transition;
the .94 split resolves its outer tail. The finest accepted recovery also
passes the independently imposed small-curvature tail-error check.

The independent reference is built using SciPy DOP853, beta functions and a
root solve, and checked against the production `NativeWormhole` C++ header.
Production source hashes are recorded. The external AthenaK location defaults
to the current local worktree and can be supplied to the native comparison
and evolution-kernel audit with `--native-root`. Set `HYPERBOLOIDAL_NATIVE_ROOT`
for the native parity unit test. A matching AthenaK checkout is required for
provenance in the Schwarzschild study; the generic CTT equation class does not
depend on AthenaK. The native parity test explicitly skips if that checkout
is unavailable; the recorded qualification had no skips.

`hyperboloidal_verify.py` interpolates solved coefficients independently and
computes physical ADM constraints using fourth-order Cartesian finite
differences. It does not call the elliptic residual or the grid's derivative
matrices. Halving the observer step distinguishes interpolation/solve error
from the observer's own truncation error. The sampler exports regular
conformal fields through scri and physical ADM tensors only inside scri.

## Validation status

The final 39-test suite passes with no skipped tests. The nonlinear
Schwarzschild study starts from a simple guess, with no exact solution fields
in its residual or initial guess. An independent Cartesian observer samples
45 off-grid points in three directions, spanning the puncture neighborhood,
horizon, joins, transition and near-scri region:

| Nodes per radial domain | max physical H | max physical momentum component |
| --- | ---: | ---: |
| 20 | 2.45e-3 | 1.28e-3 |
| 30 | 7.41e-6 | 1.01e-6 |
| 36 | 4.40e-7 | 2.85e-8 |

These are sampled maxima, not volume norms. At the finest level, the
Hamiltonian observer's last step-halving change is 2.57e-7, so the result is a
sampled maximum near the observer floor, not a rigorous global bound. Relative phi error is about 5.3e-10; the
normalized off-grid radial-curvature error is 2.84e-6, passing the unchanged
1e-5 gate. The numerical outer Robin residual is 1.85e-13. The Schwarzschild
mass inferred from 8w at scri differs by at most 1.51e-6 from M=1/3.

The finest discrete physical H, covariant momentum and boundary residuals
are 2.93e-9, 5.01e-9 and 7.53e-10. Its native weighted residual is 4.66e-8:
it does not pass the historical native stopping thresholds. The current
physical criterion and independent observer, rather than relabeling that
native residual, establish acceptance.

A separate complete current N12 CPU operator comparison uses 34 Cartesian
leaves, 72 shell blocks, 229392 volume points and 864 surface points. It
evaluates the native and solved initial states once each, retaining the native
gauge and exercising the actual seven-node endpoint reconstruction, adjacent
rows, angular/mixed derivatives, interface interpolation, shift-normal closure
and KO=.1. The final clock defect is 3.63e-11; pole and regularity defects are
2.85e-10 and 1.42e-10; null/shift-normal residuals are below 9e-16; differential
D defect is zero. Relative to the native initial state, maximum RHS
differences are 7.21e-7 in the volume, 3.05e-7 in adjacent rows, and 7.76e-8 on
the surface. No RK step is taken. This is shared-CPU-operator qualification,
not a new resident-GPU or MPI parity result.

The saved evidence records the full four-field recovery, independent physical
constraints, angular content, scri tensor and Robin conditions, source hashes,
and failed diagnostic attempts. Manufactured-source tests are labeled as such;
they test nonspherical operators and coupling, not vacuum binary physics.

Current production-kernel probes call the actual conformal, tensor-scri and
gauge equations. A radial continuum compatibility check is distinct from a
complete Cartesian-core/shell boundary discretization check. Neither is a
time-evolution or binary stability demonstration. No binary is attempted
before the Schwarzschild constraint and compatibility gates are satisfied.

## Reproducing the complete boundary comparison

The CPU boundary audit needs the matching AthenaK source, Kokkos source, and
an existing serial Kokkos build (including AthenaK's generated config.hpp).
It compiles a small adapter against the production headers. Supply paths
explicitly when the recorded local defaults do not exist:

```sh
PYTHONPATH=python /path/to/python validation/hyperboloidal/audit_coupled_initial.py \
  --solution validation/hyperboloidal/evidence/accepted/n36-l2.npz \
  --configuration validation/hyperboloidal/evidence/coupled-n12/input.cfg \
  --native-root /path/to/athenak \
  --kokkos-source /path/to/kokkos \
  --kokkos-build /path/to/athenak-serial-build \
  --output build-hyperboloidal/coupled-n12
```

Use a new output directory for each audit; previous evidence is never
overwritten. `input.cfg` is the parsed input. `configuration.txt` is an
identity string emitted by the adapter and is not an input file. Full raw
arrays are regenerated in the output directory; compact configuration,
metrics and SHA256 receipts are versioned. The accepted independent
constraint checks, historical failures and source identities are indexed in
`validation/hyperboloidal/evidence/README.md`.
