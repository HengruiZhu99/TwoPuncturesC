# Prepared cached N12 initial-RHS audit

Prepared only: no candidate audit or timestep has been launched by this helper.
The upcoming rational4/core-global candidate archive must be supplied explicitly.
The original pilot, source checkout and all previous failure evidence are untouched.

`reuse-check.json` records 39 passing eligibility checks: all30 dependency hashes,
current probe/driver/builder bytes, exact saved executable, actual input.cfg,
production HEAD and Kokkos library/config. The old compiler command and flags
match; the historical receipt did not save compiler executable hashes/version,
so byte-for-byte historical compiler identity is unproven. Current wrapper and
backend hashes/version are recorded. The exact hash-verified binary is reused;
no probe compilation occurs.

After the candidate has finished, run once into a new directory:

```
python launch_cached.py --run \
  --solution /absolute/path/to/candidate/solution.npz \
  --output /absolute/path/to/new-coupled-audit
```

`--check-only` repeats source/artifact checks without loading a candidate or
running a RHS. `--run` freezes current sampler/exporter source, copies its
matching already-built HiSpID bridge and the archive, invokes the unchanged
current `audit_coupled_initial.py` using a guarded cached-build hook, and writes
the compact analysis. The original compiler receipt remains explicitly
historical; new reuse and current exporter identities are recorded separately.
An external600-second process-group bound includes setup/export/two RHS calls.
The adapter also retains its original480-second internal deadline.

The actual topology has34 Cartesian leaf blocks,72 shell blocks,
229392 volume and864 scri points, seven surface radial reconstruction nodes,
inclusive scri and KO=.1. The complete shared CPU operator exercises surface,
adjacent rows, angular/mixed derivatives and interfaces. No timestep, spherical
projection, resident-GPU/MPI performance/stability or binary physical acceptance
is implied. Gauge factory uses precollapsed-core lapse and native outer gauge.

Field export is batched (4096 points), unlike the FastFlow point callback.
The old46-second pilot is estimated from file mtimes as3.5seconds compile,
21.2seconds sampler/mesh setup,14.5seconds export,6.2seconds two RHS plus boundary
diagnostics/output, and0.3seconds summary. These are retrospective estimates,
not a benchmark of the finer upcoming candidate. The new `timing.json` records
sampler setup, mesh setup, volume/surface export and each RHS interval directly.
