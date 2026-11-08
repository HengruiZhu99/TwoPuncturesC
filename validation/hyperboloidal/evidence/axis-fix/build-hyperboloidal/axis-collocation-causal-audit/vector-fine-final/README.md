# Final vector-only fine-state causal check

The original near-axis radial interpolation defect is strongly reduced on the **same** fine grid and the **same original physical probe points**. The scalar retains its legacy basis; only vector low modes use the constrained numerator basis. Physical free data, hyperboloidal layer, angular/radial coordinates and outer scheme are unchanged.

This diagnostic reconstructs the frozen `axis-fix/vector-56x72` archive with its own source snapshot and matching native ABI receipt. It calls the component-wise `sample` and `field_jets` APIs; no all-component basis-factor assumption, field projection, filtering, or nonlinear solve is used.

| Core probe category | Original momentum norm | Vector-only corrected momentum norm |
|---|---:|---:|
| Radial row / polar row | 5.03e−12 | 4.61e−12 |
| Radial row / polar midpoint | 8.10e−7 | 4.50e−6 |
| Radial row / exact axis | 7.80e−7 | 4.64e−6 |
| Radial midpoint / polar row | .0149253 | 5.32971e−5 |
| Radial midpoint / polar midpoint | .0196143 | **1.1538568e−4** |
| Radial midpoint / exact axis | .00126613 | 1.87593e−5 |

The largest midpoint error falls by **169.989×**. Some already-small polar-between-row errors increase, so the result is not a claim that every probe improves. The corrected maximum is independently reproduced by four Cartesian ADM spacings: .000115385295, .000115385656, .000115385679, .000115385679.

At the original worst point (-.37665795,.00594057,0), the corrected norm is 5.35808e−5. At the previously identified r=.43 layer point, it is 3.91090e−5. The complete explicit-core Hamiltonian maximum over the original probe set is .000156343, compared with .000160442 originally. This retains scalar accuracy without the Hamiltonian regression seen when rationalizing every component.

The normalized m=1 vector coefficient norms in the final four radial and polar orders fall by factors **4565** and **5229**, respectively. Coefficient norms depend on the representation; the physical momentum observer supplies the independent accuracy evidence. The scalar uses the same basis in both states; its radial/polar tail norms also decrease.

Native collocation jets and cached arbitrary-point sampling agree in physical momentum to 7.3e−15. Vector-only raw focus conditions have shape (8,3), maximum 1.97e−11, and scaled maximum 6.36e−16. The scalar is excluded from these focus constraints.

All H and momentum values are unscaled physical code units. These are explicit-core probes, including core points beyond the automatic export handoff; they must not be mislabeled as actual automatic-export maxima. This controlled two-state comparison diagnoses the repair. Broader convergence must be assessed from the parent's separate fixed-physics three-resolution study; finite scans remain finite evidence, not global bounds.

Files:

- `report.json`: source/archive hashes, all categories, scalar/vector tails and independent FD sequences.
- `profiles.npz`: original and corrected fields on the unchanged original point set.
- `audit_script.py`: exact completed observer script; top-level counterpart is `audit_vector_final.py`.
- `causal-comparison.png/.pdf`: saved-data visualization of the radial-row/midpoint error and vector coefficient spectrum.

Reproduce with the top-level audit script, `--repository-root REPO --archive REPO/build-hyperboloidal/axis-fix/vector-56x72 --output NEW_DIRECTORY`. It reads the preserved original `fine01` diagnostic point set. The top-level `plot_vector_final.py` regenerates the figure from saved profiles only.
