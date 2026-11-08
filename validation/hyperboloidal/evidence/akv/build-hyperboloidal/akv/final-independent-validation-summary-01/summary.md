# AKV-calibrated initial-data validation

All physical quantities below use the fixed M0=1/3 reporting unit. Raw internal values and all four FD spacings remain in the JSON receipt.

| Core resolution | Sampled M0² H maximum | Sampled M0² momentum-norm maximum | Bondi E/M0 | Jz/M0² |
|---|---:|---:|---:|---:|
| 48×62 | 3.00109484e-05 | 0.000687487387 | 0.994022740633 | 1.45580898016 |
| 56×72 | 1.37629196e-05 | 7.1860047e-05 | 0.993996404926 | 1.45580540358 |

Reported component masses: [0.5000001935720416, 0.5000001935719752]; signed dimensionless AKV spins: [0.6999997126393296, 0.6999997126395145].
Measured normalized mass sum: 1.00000038714402; it is not reset to one.

Fine-minus-middle: E/M0=-2.6335707e-05; Jz/M0²=-3.5765817e-06.

Fine direct scri defects:
- outer_robin_linf: 3.84276e-13
- phi_minus_one_linf: 0
- phi_gradient_linf: 0
- phi_hessian_linf: 0
- null_normal_linf: 2.22045e-16
- leading_umbilic_shear_linf: 2.22045e-16
- Ahat_trace_linf: 2.27374e-13

Limitations:

- The same final calibrated free data, momenta, coordinates, slicing, shell and C6 export are used; only core resolution changes.
- The fresh seed-bound plan has exactly the same 32,353 Cartesian positions and labels as the coordinate-spin baseline plan.
- Elliptic selectors locate extrema. Independent Cartesian ADM FD4 checks use four spacings at selected extrema and the fixed probes.
- Actual-export maxima exclude intentionally forced separate-patch controls; every distinct dense location still has an auto-route selector.
- Finite sampled maxima are not global bounds, volume L2 norms, or horizon-exterior norms. The smallest FD spacing is not presumed exact.
- Two calibrated resolutions give sensitivity, not an asymptotic convergence order or rigorous error bound.
- Direct scri checks do not prove full no-log regularity, continuum existence, or future evolution stability.
- Bondi E/P/J are conditional fixed-cut/frame monitors. Quadrature sensitivity is distinct from elliptic accuracy; no CoM/rest-frame transformation is claimed.
- Native MOTS and AKV angular/grid qualification is separately recorded by the horizon task; this receipt does not replace it.
- No evolution, initial RHS, eccentricity measurement, or post-relaxation target claim is made.
