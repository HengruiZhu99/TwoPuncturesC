# Calibrated-data validation preparation

These files add no changes to the runtime hashed by `calibration-01`.
`../final-validation-runtime-01` contains a source-matched frozen observer
runtime and the existing seed library; all 20 Python module hashes match the
active controller's recorded hashes. No rebuild or new evolution is required.

The commands below are to be executed only after the controller selects its
final archive and the same free data have been solved at the middle resolution.
`FINAL_RUN` is the selected evaluation directory containing `solve/` and
`horizons/`. `MIDDLE_RUN` is its matched-resolution control. Both must retain
the same calibrated seed masses/spins, physical momenta, centers, C6 export,
shell grid, Omega, K, and reference scale.

Use the existing interpreter:

```sh
PYTHON=/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python
```

Charges and fixed-surface angular measurements (each output must be new):

```sh
"$PYTHON" build-hyperboloidal/parameter-control/final-validation-preparation/frozen_bondi.py --context "$FINAL_RUN/horizons/context.json" --output build-hyperboloidal/parameter-control/final-bondi-fine-01 --orders 12 24 36 --radii .97 .98 .99 .995
"$PYTHON" build-hyperboloidal/parameter-control/final-validation-preparation/weighted_horizons.py --run "$FINAL_RUN/horizons" --output build-hyperboloidal/parameter-control/final-weighted-horizons-fine-01 --orders 48 64
```

Repeat the Bondi diagnostic on the matched middle archive after its horizon
context exists. Run the weighted observer on the final L36 comparison too if
its native charges/RMS change materially; the same source may accept multiple
`--run` arguments provided all runs refer to the identical physical archive.
These are angular/representation checks, not continuum charge error bounds.

Minimal complete constraint comparison:

```sh
"$PYTHON" validation/hyperboloidal/audit_core_axis.py prepare --configurations "$MIDDLE_RUN/configuration.json" "$FINAL_RUN/configuration.json" --output build-hyperboloidal/parameter-control/final-shared-plan-01
"$PYTHON" validation/hyperboloidal/check_core_axis_plan.py --plan build-hyperboloidal/parameter-control/final-shared-plan-01 --runtime-root build-hyperboloidal/parameter-control/final-validation-runtime-01 --output build-hyperboloidal/parameter-control/final-shared-plan-01/geometric-check.json
"$PYTHON" validation/hyperboloidal/audit_core_axis.py run --archive "$MIDDLE_RUN/solve/solution.npz" --plan build-hyperboloidal/parameter-control/final-shared-plan-01 --runtime-root build-hyperboloidal/parameter-control/final-validation-runtime-01 --output build-hyperboloidal/parameter-control/final-constraints-middle-01 --seconds 360
"$PYTHON" validation/hyperboloidal/audit_core_axis.py run --archive "$FINAL_RUN/solve/solution.npz" --plan build-hyperboloidal/parameter-control/final-shared-plan-01 --runtime-root build-hyperboloidal/parameter-control/final-validation-runtime-01 --output build-hyperboloidal/parameter-control/final-constraints-fine-01 --seconds 360
"$PYTHON" validation/hyperboloidal/compare_core_axis.py --input middle=build-hyperboloidal/parameter-control/final-constraints-middle-01 fine=build-hyperboloidal/parameter-control/final-constraints-fine-01 --output build-hyperboloidal/parameter-control/final-constraint-comparison-01.json
```

The two full audits include the fixed independent Cartesian ADM observer,
stratified volume selector and independent extrema, shared near-axis and
radial-midpoint plan, overlap comparisons, puncture asymptotics, and direct scri
algebraic/Robin/shear diagnostics. Do not repeat separate broad scans. Coordinate
their CPU timing with final FastFlow runs; the existing launcher explicitly
uses one thread to preserve reproducible wall budgets.

The old uncalibrated point-plan invariant must not be bypassed: it properly
rejects the new physical seed parameters. Generating a fresh common fine/middle
plan preserves coverage while enforcing identical physical free data.

At the conformally flat K=-3 collar, phi=1+Omega^3 w retains phi=1 and its first
two Cartesian derivative jets at scri; finite Ahat gives stored Abar=O(Omega^2).
The fixed gauge and layer retain the same null/leading shear compatibility.
The direct observer must still report the solved Robin relation, trace, and
normal/shear defects. These are regularity checks, not a new evolution or an
initial RHS test and not a proof of future gauge stability.
