# Fine automatic-export shell-join audit

From the repository root, with the project Python environment:

```sh
python build-hyperboloidal/all-shell-joins-audit/audit.py \
  --archive build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/solution.npz \
  --output build-hyperboloidal/all-shell-joins-audit/fine02
```

`fine01/report.json` is the completed receipt: archive and export-receipt
hashes, runtime source hashes, unchanged-source verification, directions,
all eight interior joins, four crossing Cartesian ADM spacings, and
three one-sided offsets. `profiles.npz` retains the numerical arrays and
`source_snapshot/` the exact runtime source. No elliptic solve or evolution
was run. Existing output directories are refused.

The actual automatic C6 export is used everywhere; neither an explicit
patch selection nor join-avoidance step clipping hides a crossing. The
physical observer samples only gamma and K. One-sided elliptic selectors
are separately labeled and serve only to characterize finite represented
limits. All constraint numbers are unscaled physical values.

At r=.45, observed H is about 1.058e-4 and physical momentum norm about
6.04452e-4 across the four spacings. Sampled outer-join momentum norms are
below 9.924e-8. Outer Hamiltonian observations eventually reach cancellation
and finite-jet floors; the finest step is not uniformly best. Finite
Hessian jumps remain, so this does not claim generic C2 continuity.

This bounded twelve-direction join diagnostic does not cover all angular
extrema. In particular the separate matched near-axis audit finds a much
larger fine momentum defect, about .01446, inside the PU band at r=.43.
These datasets remain physically unqualified.
