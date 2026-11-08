# Audit of the actual composite export

This is a frozen-state audit of `binary-rational-companion-01/solution.npz` (SHA256 `325493c91214886107c35fb9f8770fbac7592bf4c3dc900ff575b086f5894155`). It does not change free data, elliptic coefficients, or the solve. Frozen Python sources are paired with their matching ABI3 native bridge by exact source receipt. All reported H and momentum norms are **unscaled physical code units**, without an M0² multiplier.

## Hard switch is not a qualified export

The old automatic sampler selects core below r=.46 and shell above. On 2628 directions at that radius, its finite jumps are:

| Quantity | Maximum component jump |
|---|---:|
| phi | 3.7576e−6 |
| W | 2.1360e−4 |
| radial derivative phi | 2.0590e−4 |
| radial derivative W | 9.4728e−3 |
| physical gamma | 8.1527e−4 |
| physical Kcov | 2.4788e−3 |

Independent Cartesian ADM stencils crossing the switch give H maxima 11.71,46.85,187.37,749.46 as h halves 2e−4→2.5e−5. Momentum metric norms grow .00767,.01536,.03076,.06154. Explicit-patch evaluations stay bounded, so the earlier branchwise residual checks did not qualify the actual hard-switch export. The figure `export-switch-observer.png/.pdf` shows this directly; it is an observer-spacing test, not solution-resolution convergence.

## One fixed C6 partition of unity

Use w=I_z(7,7), z=(r−.41)/.08, clipped by exact endpoint branches. This is the existing degree 13 C6 smoothstep. Blend **total phi and total contravariant W**, include all Cartesian first/second product-rule terms, and reconstruct Ahat=M+L_h(W). Shared h, K, Omega remain unchanged. Blending Ahat or K independently would produce inconsistent data and is not done.

The blend defines a different represented field. The independent constraint checks, rather than interpolation matching alone, justify considering this export. At the old switch, four ADM steps are stable at H≈2.98e−4, |M|≈1.18e−4.

| Probe set | Independent H maximum | Independent metric norm of M |
|---|---:|---:|
| All 87 fixed probes, finest step | 3.2529e−4 | 3.8903e−3 |
| All 1240 distinct stratified positions, finest step | 4.5830e−4 | 5.4319e−3 |
| Combined dense overlap scans, selected extrema | about 6.06e−4 | about 1.86145e−3 |

The first two maxima are unchanged from the original branchwise observations. The overlap H maximum is modestly larger than the sparse global probe maximum, but bounded and independently reproduced. The overlap M maximum remains below the near-hole maximum. There is no evidence requiring a narrower blend interval, and none was tried.

Coverage and evidence:

- `wide01`: original 2628-angle switch trace, explicit core/shell/hard/blended crossing stencils, selected overlap interior stencils.
- `full-wide01`: all 87 fixed probes, all 1240 distinct stratified positions, 41 radii × 406 directions, independent four-step checks of all 812 endpoint positions and selected interior extrema.
- `nearaxis01`:108322 band positions (41 radii × 2642 directions), including exact axes and earlier high-jump directions. Independent four-step checks of 44 endpoint/extremal positions. This catches the near-axis momentum maximum missed by the coarser angular rule. The angular rules are not nested; their union supplies the quoted sampled maxima.
- `shell-join01`:406 directions at r=.45, with independent stencils crossing the internal shell radial join and one-sided field limits.

At the POU endpoints and selected band extrema, the independent observer is stable to roundoff at its finest spacings: H-versus-exact-jet differences below 5.2e−7 and momentum-component differences below 7.1e−10. Across the complete stratified set, an unrelated point near r=.94 has H observer roundoff up to1.93e−5 when the shell-margin rule shrinks h to1.36e−6. Its residual selector is about2.6e−11; coarser observers are smaller. This finite-difference floor is retained, not interpreted as blend error or erased.

## Regularity limit

C6 blending removes the hard core/shell switch and preserves each patch's existing smoothness. It does not automatically prove globally C2 fields across every shell radial join. At the examined r=.45 join, drift-subtracted limits are phi ≈ 2e−15, gradphi ≈ 2e−14, W ≈ 6e−13, grad W ≈ 4.4e−11; the remaining Hessian W difference is≈8.1e−9. Independent crossing stencils stay at H≈3.57e−4, |M|≈6.38e−5. These are measured current-state limits, not exact regularity guarantees for arbitrary states.

Finite direction scans are not global bounds, and this fixed-state control is not a resolution-convergence study. The matched N56 refinement and its separate export validation belong to the parent task.

## Optional implementation

`python/hyperboloidal_binary_sampler.py` now accepts `blend_radii=(.41,.49)`. The default remains None, preserving the legacy hard switch. Archive configuration `sampling.blend_radii` is read unless explicitly overridden; explicit None disables it. `patch='core'` and `patch='shell'` always bypass blending and expose overlap disagreement.

Raw scalar/u/vector-correction diagnostics subtract the same blended analytic baseline from total fields. Their gradients use product rules, so the raw diagnostics match their corresponding explicit patch at each endpoint even when analytic W0 differs by patch. Physical gamma/K retain their existing API. Thirteen targeted tests passed; `sampler-tests.log` records Cartesian derivative checks at endpoints/axes, Ahat reconstruction from total W, config overrides, explicit bypass, and evolution/gauge invariants.

## Reproduction

Run each script with `--repository-root REPO --archive REPO/build-hyperboloidal/binary-rational-companion-01 --output NEW_DIRECTORY` using the NumPy/SciPy environment and single-thread BLAS. Scripts are `audit.py`, `full_wide_audit.py`, `nearaxis_audit.py`, and `shell_join_audit.py`; each completed directory contains its script snapshot. Run `plot_audit.py --evidence THIS_DIRECTORY` to regenerate the figure from saved JSON, without loading a solution.
