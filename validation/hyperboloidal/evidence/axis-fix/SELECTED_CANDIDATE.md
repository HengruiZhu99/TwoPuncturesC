# Selected corrected fine C6 archive

[solution.npz](build-hyperboloidal/axis-fix/vector-56x72/smooth-export-01/solution.npz)

SHA-256: `47a7f99ae8895259042483ba8b353057c844ae5e15c9e18bfc1b429fc96dcf70`.

This is the completed core 56x72/m6, shell N44/ell10 vector-only correction,
with explicit C6 blend [.41,.49]. Its numerical arrays are identical to the
converged fine solve; only export metadata is added. The parent raw archive's
default hard switch is not the selected export. The exact linkage to the
validated configuration/source is in
[final-export-observation-link.json](build-hyperboloidal/axis-fix/final-export-observation-link.json).

The finite sampled evidence supports correction of the identified axis/rod
error and decreasing errors across three core resolutions. It does not
establish global binary accuracy or evolution readiness. No new finder,
horizon charge, mass calibration, eccentricity or evolution test is included.

- [Three-level comparison](build-hyperboloidal/axis-fix/comparison-vector-three-level-01.json)
- [Legacy-fine comparison](build-hyperboloidal/axis-fix/comparison-vector-legacy-fine-01.json)
- [Fine axis/rod/puncture report](build-hyperboloidal/axis-fix/vector-validation-56x72-01/axis-report.json)
- [Fine standard fixed observer](build-hyperboloidal/axis-fix/vector-validation-56x72-01/standard-fixed/report.json)
- [Fine dense actual-export observer](build-hyperboloidal/axis-fix/vector-validation-56x72-01/standard-dense/report.json)
- [Same-point causal repeat](build-hyperboloidal/axis-collocation-causal-audit/vector-fine-final/report.json)
- [Production coupled initial-RHS report](build-hyperboloidal/axis-fix/vector-fine-coupled-n12-01/diagnostic-summary.json)
- [Figure PNG](build-hyperboloidal/axis-fix/vector-refinement-figure-01/core-axis-refinement.png) and [PDF](build-hyperboloidal/axis-fix/vector-refinement-figure-01/core-axis-refinement.pdf)
- [Implementation, negative controls and limits](docs/HYPERBOLOIDAL_AXIS_FIX.md)

The fine shared-plan independent maxima are H 1.17056e-4 and physical
momentum norm 4.01573e-4; dense actual-export extrema are 1.17688e-4 and
5.74077e-4. These are not L2 or horizon-exterior norms. Four FD4 spacings
and the selector/observer discrepancies remain visible in the reports.
