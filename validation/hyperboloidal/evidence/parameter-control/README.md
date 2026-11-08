# Preserved coordinate-spin calibration evidence

This is the completed, pre-AKV initial-data calibration. The targets were
component masses 1/6 in the existing code units and aligned dimensionless
coordinate-rotation spins .7. No evolution was performed. The native
Christodoulou masses use that same coordinate-spin definition, not AKVs.

`calibration-01/report.json` selects accepted evaluation 02. Its fine
`solve/solution.npz`, the accepted evaluation-01 solution, and the matched
`final-middle-48x62-01/solution.npz` are included with configurations and
frozen source. `final-independent-validation-summary-01/` and
`final-horizon-evidence-index.json` bind the bounded validation results.

Run `python3 verify_manifest.py` from this directory to verify stored bytes.
The previous uncalibrated geometry and axis-fix evidence are in the sibling
`curved-binary/` and `axis-fix/` packages. The manuscript's exact native
FastFlow dependency/configuration snapshot and build instructions are at
https://github.com/HengruiZhu99/hyperboloidal/tree/4c3b810eeb5d413d1998978df95cbd48490cd820/initial-data/reproduction
External configured Kokkos remains required for that optional measurement.

Historical absolute source paths are preserved. A relocated replay must
supply the corresponding archived geometry, ABI receipt and source paths;
copying an NPZ alone is insufficient. Record any relocation in a separate
writable copy rather than rewriting these sealed reports.

`collection-plan.json` lists all inclusions and omissions. Multi-gigabyte
harmonic-history text, unused iteration JSONL, and byte-identical checkpoints
remain in local scratch storage; final surface coefficients, verbose scalar
histories, charge reports, and the four JSONL figure inputs are retained.
The saved states and receipts preserve the coordinate-spin baseline for
subsequent AKV comparisons; this package does not contain AKV results.
