# Bounded hyperboloidal performance profile

One fine-grid parameter-correction solve, both built-in FastFlow horizon searches,
and AKV measurement; no evolution or optimization. See REPORT.md for interpretation.

`analysis.json` contains measured functions/callers and exact baseline comparisons.
Raw pstats and native stack samples are retained. Inclusive times overlap.
ctypes self time includes native execution. Timings include profiler overhead.

`*-profile/launch.json` records exact commands/environment. Existing output paths
must be replaced with fresh directories before replay. Source receipts in the
numerical reports bind to preserved baseline snapshots and native libraries;
this is a compact profiling record, not a standalone solver distribution.

Large solution archives, full frozen-source copies, logs and per-iteration finder
output remain under build-hyperboloidal/performance-profile-01. Original baseline
sources and records remain unchanged. MANIFEST.json hashes the files in this bundle.
