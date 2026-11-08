# Same-grid compact/global-core logarithm comparison

The two completed nonlinear solves have identical physical free data and
identical core 40x52, |m|<=4, nphi25, shell N36/ell8 grids. Only the analytic
vector split in the core changes. This is **not resolution convergence**.
The optional constrained low-mode basis is disabled in both states.

## Physical constraints

The table and all JSON maxima/source terms use **unscaled physical code
units**. Only the constraint figure multiplies them by M0^2.

| Independent maximum over the same 87 probes | Compact local log | Global core log |
|---|---:|---:|
| Hamiltonian | .218645 | .215314 |
| Momentum norm | .387182 | .003895 |

The dense selector momentum maximum falls .376051 -> .005472; dense
Hamiltonian remains .35242. Exact values and probe locations are recorded
in report.json. Dense selectors use represented-field jets; independent ADM
checks are those already saved by the validation observer.

`same-grid-physical-constraints.png` (also PDF) separates Hamiltonian and
momentum. It displays M0^2|H| and M0^2 sqrt(gamma^ij M_i M_j), with input
total mass M0=1/3. Horizontal distance is the nearest puncture's original
Cartesian coordinate distance rho/(k M0), k=.10116863541976967; it is not
proper or areal radius. Faint dots are individual fixed probes; lines are
maxima over those probes at a given radius, not spherical averages.

## Remaining error ranking

1. **Near-hole momentum: azimuthal truncation now dominates the measured
   rings.** At rho=.007 and .010, respectively 93.43% and 98.43% of the
   independent Cartesian momentum-covector Fourier power lies above m4,
   mainly at m5/m6. The absolute high-m power scarcely changed; removing the
   compact log split eliminated the previously overwhelming low-mode error.
   A bounded m6 control is now justified after fixing the chosen free-data
   family. These fractions refer to Cartesian covector components, not the
   Fourier spectrum of the invariant momentum norm.
2. **Hamiltonian: compact companion transition and meridional resolution.**
   Above-m4 fractions remain <=1.63e-6. The strongest defect is at rho=.040,
   the companion attenuation's outer endpoint. Curvature accounting finds
   cutoff-derivative contributions to physical H as large as .28268 and
   scalar-connection contributions .07367 inside rho=.015–.035. Native R
   matches an independent metric-jet reconstruction to 3.5e-10. At the actual
   H maximum, the attenuation derivatives have already vanished: this is
   consistent with a global representation tail driven by the transition,
   not evidence of an incorrect local curvature computation.
3. **Residual low-mode meridional effects remain farther out.** At rho=.025
   and .035 the momentum fraction above m4 is 15.2% and 1.94%. Meridional
   vector tails fall modestly: Wy/Wz last-four polar norms decrease about
   32%, radial norms about 10%; Wx is nearly unchanged. Cusp regularity and
   companion transition structure are still candidates there.

`remaining-momentum-angular-power.png`/PDF shows the first point using the
existing independent 41-point rings. Tail coefficients are split-dependent
representation diagnostics, not physical norms.

## Limits and reproduction

The source accounting holds metric values and attenuation values fixed,
then omits attenuation derivatives from the companion's metric jets. That
calculation isolates their contributions; the resulting frozen jets are
**not alternative physical free data or a solution**. No PDE was solved by
this script, and no runtime source was edited.

A rational companion profile changes the chosen physical free-data family.
It requires its own matched resolution test before any convergence claim.
The comparison here cannot establish that such a profile is better.

Run `compare.py --repository-root REPO --output OUT`. The script reads
saved NPZ/JSON data and pins the source scan to the core-global archive's
frozen Python and exact ABI2 bridge receipt. It never builds the active
provider. Add `--plots-only` to redraw figures without native sampling.
