# Saved-surface independent observer

`audit.py` reconstructs the final, **unaccepted** L20/Ntheta24 trial from
`../fine-angular-l20-n24-01/hole-0.last_trial.json`. SciPy harmonics, analytic
Cartesian surface jets, and a separate Cartesian expansion contraction give
RMS 2.12798564287e-7, versus native 2.12798564504e-7. The maximum pointwise
difference is 5.78e-14. Fourth-order centered differences of the physical
metric, using steps 8e-7, 4e-7 and 2e-7, change the expansion by at most 5.55e-10.
The high-order residual is represented field structure rather than a native
harmonic derivative or supplied metric-jet inconsistency.

`profiles.npz` and `report.json` contain the corrected observer. The explicitly
named `initial-observer-bug.json` is **invalid diagnostic development evidence**:
a loop variable overwrote the azimuthal mode array in the independent observer,
giving an incorrect phi-phi shape derivative. This was fixed before any result
was used. It is unrelated to the finder or initial-data implementation.

Geometry is loaded from the immutable fine source snapshot and matching native
seed ABI recorded in the parent finder context. The old finder CLI's cached
reference-module provenance is qualified by exact byte parity in
`../reference-import-parity.json`. No flow, initial-data solve, field repair, or
change of horizon acceptance criteria occurs in this audit.
