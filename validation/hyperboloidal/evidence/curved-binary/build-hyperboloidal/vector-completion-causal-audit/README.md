# Negative fixed-state vector-completion control

No nonlinear solve, grid change, or modification of physical free data was
performed. The archived `binary-scalar-window-01` state is reconstructed with
frozen Python sources and an exactly source-matched native bridge library.

For each puncture, the regular vector's focus value c is extrapolated from
the m=0 Chebyshev coefficients. We form the mathematically required leading
bounded completion

`T(c) = -(a/2)*rho*[c+n*(n.c)]*eta(rho)`,

using the original C6 cutoff eta=1 below .005 and eta=0 above .012. Analytic
Cartesian jets use the independently reviewed `radial_vector_jets` helper,
snapshotted with the report. The fixed-state control replaces the old
polynomial vector by `W_old-I[T(c)]+T(c)`. It therefore changes off-grid
fields by the interpolation error of the known function; this is not an
accepted solution or an exact continuum relabeling.

## Results

- Original fixed-point momentum norm maximum: **.387182**. After the
  relabeling: **4.991435**. Dense selector maximum: **.376051 -> 8.772618**.
- Wy last-four radial tail norm increases by 1.975; its last-four polar
  tail increases by 3.956. Even the m=0 Wy tails worsen: radial
  `.00947 -> .15216`, polar `.01284 -> .28803`.
- Analytic T has only |m|<=2. Its fitted |m|>2 coefficients are roundoff
  (<4e-9 in norm), while the original higher-m coefficients are unchanged.
- The focus extrapolation changes cy by only .017577 compared with
  |cy|=86.33. The six-dimensional feedback matrix `I+E*I*T` has condition
  number 1.00260. Solving that small algebraic system to impose
  self-consistent focus amplitudes reproduces the negative outcome
  (fixed-point maximum 4.992378). Thus focus shift is not its cause.
- The defect leaks beyond the correction's support: for rho>.04 the dense
  momentum maximum changes .05111 -> .91651 even though exact T=0 there.
  Pre-cutoff points also worsen. The narrow radial taper creates a large
  meridional interpolation burden across the global core.

These momentum values use the represented fields and the existing curved
CTT operator. They are diagnostic selectors, not independent physical ADM
validation of a new state. The original selector exactly reproduces the
dense saved data and differs from the saved finest-step independent fixed
point momentum norm by only 3.29e-8.

## Interpretation

The asymptotic completion remains mathematically justified as rho->0.
This negative test rejects the claim that adding its original narrow
cutoff representation is already a demonstrated numerical improvement.
A rank-six implementation with unknown-dependent amplitudes and JVP should
not be promoted on this evidence alone. A smoother continuation or a local
puncture domain would require its own bounded representation control before
another binary solve. No cutoff sweep was run.

Reproduce with `audit.py --repository-root REPO --archive ARCHIVE --output
OUT`; retain the frozen helper snapshot and native bridge receipts. Reports
include component/mode tails, per-radius momentum bins, fixed points, and
finite-radius focus-limit probes.
