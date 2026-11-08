# Selected working candidate — not physically accepted

[Fine smooth-export coefficient archive](build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/solution.npz)

`SHA-256: b08c8161acbf1d870dc8a91b7d2b590f26f7e53447153e2c4659e965fedf1d11`

This index selects the current candidate for further diagnosis. It does not establish accepted binary accuracy or evolution readiness. The original elliptic coefficient arrays are unchanged; the archive selects the C6 total-field blend in [.41,.49].

**Unresolved axis layer:** the independent physical momentum peak is 0.0144586 near r=.43, angle .01. The matched coarse value is 0.0219691, only a 1.52-fold decrease. Four Cartesian FD steps reproduce the fine peak; the generic scan missed it. Branchwise checks show the peak is already present in the core field.

Fixed probes, generic scans and ordinary blend-band directions show smaller errors, but they do not replace the dedicated near-axis check. Constraint values below retain physical units; no horizon-exterior or volume-L2 qualification is inferred.

| Evidence | Record |
| --- | --- |
| Projected nonlinear solve | [Report](build-hyperboloidal/binary-rational-refinement-01/report.json) |
| Export definition and identical-array provenance | [Report](build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/export-receipt.json) |
| Independent fixed physical probes | [Report](build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/independent-validation-01/report.json) |
| Generic stratified physical probes | [Report](build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/stratified-scan-01/report.json) |
| Dedicated blend band and crossing stencils | [Report](build-hyperboloidal/pu-refinement-export-audit/fine01/report.json) |
| Unresolved fine near-axis peak | [Report](build-hyperboloidal/pu-refinement-export-audit/fine-axis01/report.json) |
| Matched coarse near-axis peak | [Report](build-hyperboloidal/pu-refinement-export-audit/coarse-axis01/report.json) |
| Separate core/shell/PU branch control | [Report](build-hyperboloidal/pu-refinement-export-audit/fine-axis-branches01/report.json) |
| Analytic/correction decomposition control | [Report](build-hyperboloidal/pu-refinement-export-audit/fine-decomposition01/report.json) |
| Matched actual-export comparison | [Report](build-hyperboloidal/pu-refinement-export-audit/comparison.json) |
| All internal shell joins | [Report](build-hyperboloidal/all-shell-joins-audit/fine01/report.json) |
| Two complete N12 initial RHS calls; zero timesteps | [Report](build-hyperboloidal/binary-rational-fine-smooth-coupled-n12-01/diagnostic-summary.json) |
| Direct setup/export/RHS timings | [Report](build-hyperboloidal/binary-rational-fine-smooth-coupled-n12-01/timing.json) |
| Outer Hawking mass; not horizon mass | [Report](build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/hawking-mass-01/report.json) |
| Failed coarse lmax8 searches | [Report](build-hyperboloidal/binary-rational-companion-01/fastflow-diagnostic-01/history-analysis.json) |
| Failed controlled lmax12 angular check | [Report](build-hyperboloidal/binary-rational-companion-01/fastflow-angular12-hole0-01/comparison.json) |
| Matched selected-probe figure provenance | [Report](figures/smooth-export-refinement-01/figure-provenance.json) |

The N12 scri clock/pole results are small and finite; they do not qualify the interior axis layer or demonstrate evolution stability. The all-shell-join study reports finite sampling and derivative limits, not a blanket global C2 guarantee.

The saved N40 FastFlow trials did not meet the unchanged 1e-8 RMS expansion tolerance. No found horizon surface or accepted horizon charges are available. The fine working candidate has no new horizon search or binary evolution.

Use [selected-candidate.json](selected-candidate.json) for machine-readable paths, hashes and limitations.

For reconstruction, use the selected smooth-export archive's own
[source sampler](build-hyperboloidal/binary-rational-refinement-01/smooth-export-01/source_snapshot/python/hyperboloidal_binary_sampler.py).
The parent elliptic run's earlier sampler predates the configured blend.
Versioned [coarse](validation/hyperboloidal/configurations/curved-binary-coarse.json)
and [fine](validation/hyperboloidal/configurations/curved-binary-fine.json)
solve configurations are copied exactly from the completed reports.

The dedicated PU band/axis controls load the parent coefficient archive with
an explicit [.41,.49] blend override. The selected archive stores that same
option in its configuration; the export receipt verifies identical numerical
arrays. Their differing archive-container hashes do not denote different
sampled fields in these checks.
