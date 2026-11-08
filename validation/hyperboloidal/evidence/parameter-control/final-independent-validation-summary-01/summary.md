# Calibrated initial-data validation

Two accepted controller steps reached the declared fixed-resolution horizon targets; all diagnostics below use the selected archive and matching calibrated middle-resolution data.

Selected archive SHA256: `5b96bb9c030673b9438c2c75aefd3fd80006c0f8034b59481f666d5613efa27b`.

| Core resolution | Sampled physical H maximum | Sampled physical momentum norm maximum | Bondi energy | Jz |
|---|---:|---:|---:|---:|
| 48×62, mmax=5 | 0.000269284115 | 0.00618821695 | 0.331340703707 | 0.161758126011 |
| 56×72, mmax=6 | 0.000123955147 | 0.00064678886 | 0.33133192505 | 0.161757728609 |

Fine-minus-middle charge changes: E=-8.77866e-06, Jz=-3.97402e-07. These resolution sensitivities dominate angular quadrature noise.

Final component masses: [0.16666608672005923, 0.16666608672007824]. Aligned dimensionless spins: [0.70000206373511, 0.70000206373496].

Both calibrated fine L32 surfaces pass independent N40/N48/N64 angular observation, and L36 surfaces and middle L32 surfaces pass independent native-grid checks.

Direct fine scri defects:
- outer_robin_linf: 1.04117e-12
- phi_minus_one_linf: 0
- phi_gradient_linf: 0
- phi_hessian_linf: 0
- null_normal_linf: 2.22045e-16
- leading_umbilic_shear_linf: 2.22045e-16
- Ahat_trace_linf: 2.84217e-13

The input receipts and their SHA256 hashes are in `report.json`. No evolution or RHS calls were made.

Limitations:
- The same calibrated free data, coordinates, layer, shell and C6 export are used at both core resolutions.
- Selectors locate extrema; only saved FD4 extrema and the fixed points have independent Cartesian ADM checks.
- Reported maxima are finite sampled raw physical H and sqrt(gamma^ij M_i M_j), not global bounds, L2 norms or horizon-exterior norms.
- Four FD spacings and their differences remain in the source reports; the smallest spacing is not assumed exact.
- Two calibrated resolutions measure sensitivity; they do not establish an asymptotic convergence order.
- Bondi charges use the stated fixed initial cut/frame; angular quadrature precision is not elliptic accuracy.
- Horizon spins use coordinate rotations about fixed centers, not AKVs. Tangent-projected values are convention diagnostics only.
- No evolution, initial RHS evaluation, eccentricity measurement, or post-junk target claim was performed.
