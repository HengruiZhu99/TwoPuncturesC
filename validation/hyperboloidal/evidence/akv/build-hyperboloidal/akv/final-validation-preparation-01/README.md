# Final AKV-calibrated data: bounded validation plan

All original coordinate-spin calibration evidence stays immutable. No runtime
source is edited by this preparation. Run `prepare.py` after the AKV controller
selects its archive and the matching middle solve finishes:

```sh
/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python build-hyperboloidal/akv/final-validation-preparation-01/prepare.py --controller build-hyperboloidal/akv/calibration-01/report.json --middle-archive MATCHED_MIDDLE/solution.npz --output build-hyperboloidal/akv/final-validation-01
```

This freezes archive-matched geometry and the existing native library, creates
a fresh physical-data-bound plan, and requires exact equality of its 32,353
positions and family labels to the baseline plan. The preparation receipt gives
the two exact bundled audit commands. Execute them once, after the finders are
idle; independent fine/middle jobs may run concurrently. Each has a 360-second
limit and retains four independent Cartesian ADM FD spacings. The bundled
checks include fixed probes, stratified selection and FD extrema, near-axis
radial-midpoint selection, direct scri, overlap, and puncture diagnostics.

To start the fine audit while the matching solve is still running, replace
`--middle-archive ...` with `--planned-middle-core 48 62`. The preparation then
records a planned configuration, not a fictitious solved middle archive. Before
running the middle audit, bind its actual configuration and source snapshot:

```sh
/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python build-hyperboloidal/akv/final-validation-preparation-01/verify_middle.py --archive MATCHED_MIDDLE/solution.npz --validation build-hyperboloidal/akv/final-validation-01
```

After both bundled audits and both charge diagnostics complete, `collect.py`
reads their existing receipts without evaluating any field. It writes a detailed
new summary directory and `final-validation-01/report.json`, with source/input
hashes, separate forced-patch controls, and fixed-unit conversions:

```sh
/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python build-hyperboloidal/akv/final-validation-preparation-01/collect.py --output build-hyperboloidal/akv/final-independent-validation-summary-01
```

Only actual C6-export routes enter the reported exported-field maxima. Forced
core/shell observations remain separately identified controls. The selector
point set is fixed, but extrema selected for independent FD may move with the
new physical parameters. Finite sampled maxima are neither volume L2 norms nor
global bounds; two resolutions establish sensitivity, not an asymptotic order.

Run the existing frozen-context Bondi wrapper once for each new native horizon
context, with new output directories under `build-hyperboloidal/akv`:

```sh
/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python build-hyperboloidal/parameter-control/final-validation-preparation/frozen_bondi.py --context NEW_NATIVE_HORIZONS/context.json --output NEW_BONDI_OUTPUT --orders 12 24 36 --radii .97 .98 .99 .995
```

The wrapper retains exact geometry and native-library identities. Report all
charge differences between elliptic resolutions separately from angular
quadrature differences and the finite-radius Hawking checks. These are fixed
cut/frame monitors, not new controller targets. The independent AKV and native
surface angular comparisons are owned by the horizon-validation task and are
linked into the final receipt after completion.

Physical H and momentum-norm results remain stored in internal units, with
reported dimensionless values obtained by multiplying by the fixed M0²=1/9.
Report Bondi E/P divided by M0=1/3 and J divided by M0². Preserve the raw values
and unit metadata. No per-trial mass-sum normalization, evolution, or initial
RHS evaluation is part of this plan.
