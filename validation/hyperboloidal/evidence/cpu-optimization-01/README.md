# C++/OpenMP optimization evidence

See REPORT.md for scoped measurements and qualifications. verification.json
records acceptance checks and before/after times. Large solution archives,
per-iteration finder output and full profile JSON remain in
build-hyperboloidal/cpu-optimization-01. The original baseline is preserved.

Each profile launch.json retains the actual command and environment. CPU/native
library hashes and build commands are in solve/report.json and the build-cache
receipts. source_snapshot holds source bytes for this record; it is not a
standalone distribution. Use the repository builder and validation entry points.

The oracle remains selectable with HYPERBOLOIDAL_BACKEND=numpy. Tests also cover
a serial C++ build. Measurements are initial data only, with no evolution.
