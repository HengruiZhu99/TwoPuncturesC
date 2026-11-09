# Hyperboloidal initial-data profiling

For the subsequent implementation and measured speedups, see
`HYPERBOLOIDAL_CPU_OPTIMIZATION.md`. This document preserves the original
profiling findings.

This record profiles the existing curved binary initial-data solver and its
built-in FastFlow/AKV measurements. It is separate from the asymptotically flat
HiSpID performance work in `HISPID_PERFORMANCE.md`. No evolution, optimization,
parameter adjustment, precision change, or change to the hyperboloidal layer
was made for this measurement.

## Workload and controls

The run is a replay of the fine-grid AKV calibration correction at commit
`5089188f8c7198bba7b818dd50bb5ece1ae77023`. The core has 56 × 72 meridional
nodes, 13 real Fourier modes and 33 azimuthal collocation points. The shell has
396 radial nodes and 121 spherical-harmonic coefficients per field. There are
401,328 unknowns and 272,052 collocation points. The physical binary and mass
reporting convention are unchanged.

The initial guess is the preceding coordinate-spin calibration archive, not
the final solution being tested. Newton stopping remains the native weighted
residual at `1e-8`, with a 900-second solve budget. Both full nonsymmetric
FastFlow searches start from the same spherical guesses as the original run,
with lmax=32, ntheta=40, 240 iterations maximum, 180 seconds per hole,
900,000 samples maximum, flow alpha=.02, expansion tolerance `1e-8`, and mass
tolerance `1e-10`. Diagnostic output remains enabled.

Machine: Apple M5 Pro, 18 logical CPUs, 48 GiB RAM, macOS 26.7.1 ARM64;
Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1. `OPENBLAS_NUM_THREADS=1` is set.
NumPy uses Accelerate and SciPy also loads OpenBLAS; this environment variable
does not restrict every possible native thread pool. This is a local host
profile, not an Aurora/GPU benchmark. Native libraries were already built.

Each CLI ran sequentially in a fresh process under `cProfile`, using
`validation/hyperboloidal/profile_entry.py`. Five-second macOS native stack
samples supplement the solve and finder profiles. Sample counts describe only
those short windows, not whole-run percentages. Timings include profiling
overhead; the historical unprofiled run is context, not a controlled overhead
measurement or a scaling study.

Full raw profiles, commands, logs, output archives, source receipts and native
stack samples are in `build-hyperboloidal/performance-profile-01/`. Each
`*-profile/launch.json` records the exact target command, working directory,
Python executable and relevant environment. `profile.pstats`, `functions.json`,
`tottime.txt`, `cumtime.txt`, and `summary.json` retain the measurements.
Inclusive call times overlap: never sum a parent with its children. ctypes
native execution is attributed to the enclosing Python frame; a large Python
frame's self time does not imply interpreter overhead.

## Solve results

The complete profiled solve CLI took **290.949 s** (289.661 CPU seconds), with
3.956 GB peak RSS. The historical solve subprocess took 285.302 s. The replay
used two Newton updates, 80 Krylov iterations, and 86 total Jacobian actions
including explicit checks. Its final native residual is
`3.479630057777583e-9`.

All stored numeric arrays, the full Newton/Krylov history, native residual,
and implementation/native-library hashes match the original exactly. No
numerical source changed during the run. See `solve-verification.json`.

| Operation | Inclusive seconds | Share of complete CLI |
|---|---:|---:|
| Core Cartesian derivative reconstruction | 142.353 | 48.9% |
| Curved longitudinal tensor and divergence | 82.049 | 28.2% |
| Metric contraction of two rank-two tensors | 24.601 | 8.5% |

These three operations do not call one another and together consume 85.6%.
Additional useful measurements, which should not be added indiscriminately
to that table, are:

- Complete Jacobian actions: 242.246 s across 86 calls (2.817 s/call).
- Problem construction: 21.491 s, including 12.837 s in native seed geometry.
- Preconditioner application: 4.331 s across 80 calls; sparse core solves
  themselves cost 1.999 s. Preconditioner construction takes 5.023 s and
  includes residual evaluation.
- Shell Cartesian derivative reconstruction: 5.490 s.
- Native Krylov driver's self time: 1.609 s; this excludes its callbacks.
- Compressed archive writing's zlib compression: 0.912 s.

`ProlatePunctureGrid._assemble` accounts for 138.472 s of the core derivative
time. It performs a mode loop over large broadcasted arrays, forming many
gradient/Hessian temporaries. `field_jets` also repeats each meridional
coefficient derivative across azimuthal points. The short native sample is
dominated by array transfer/copy, buffered iteration, and arithmetic symbols,
consistent with this allocation/data-movement pattern. It is not a measured
hardware memory-bandwidth or cache-miss study.

The curved tensor routines spend most of their time in NumPy's compiled
`c_einsum`, not Python's dispatch for `einsum`. Across the whole solve,
`c_einsum` consumes 107.889 s. Rewriting only Python call dispatch would leave
that arithmetic and data movement in place.

### Avoidable repeated shell work

`BinaryHyperboloidalCTT.jvp` calls `sop.jvp`, which already computes the shell
longitudinal perturbation `dA` and the contraction `A:dA`. It then computes
`longitudinal` again to supply the compactified outer scalar equation; that
equation also repeats `tensor_product` over the full shell before selecting
the outer collar. Caller-attributed costs are:

- Repeated shell longitudinal evaluation: **26.068 s / 86 calls**.
- Repeated shell contraction: **7.842 s / 86 calls**.

Returning/reusing these intermediates could remove work associated with about
33.910 s, or 11.7% of this solve. This is an opportunity estimate, not a measured
speedup: an implementation must account for ownership and retained storage.
It changes no equation, discretization, gauge, or stopping criterion.

## Optimization order

1. Reuse the shell Jacobian intermediates above. This is the smallest clearly
   justified change and needs no C++ rewrite.
2. Implement a fused compiled core derivative assembly with the same scalar
   and vector bases, focus rows and constant-annihilating derivative forms.
   Parallelize independent points; accumulate the mode sum without allocating
   full-size temporaries for every arithmetic operation. Keep Python as the
   driver/reference. This targets the largest measured block.
3. Fuse the curved longitudinal/divergence and metric contractions, or first
   benchmark equivalent staged contractions. These already execute in native
   NumPy code, so gains must come from a better contraction order, reuse,
   layout, parallelism or fewer temporary arrays—not the language label.
4. Parallelize and specialize horizon geometry sampling as described below.
   The native seed point loop is currently serial and already C++.
5. Reuse a frozen sampling context across FastFlow and AKV, or provide a
   lightweight sampler builder. Each diagnostic currently constructs the full
   elliptic problem, even though it only needs off-grid evaluation. Together,
   the two diagnostic startup calls cost about 42 s. Preserve source/ABI
   identity checks if combining processes. A context must be rebuilt or
   correctly invalidated when seed parameters change.

Avoid porting small orchestration or preconditioner routines first merely
because they are written in Python.

The first validation after an optimization should be bounded: fixed-state
residual/JVP and derivative comparisons (including near-axis and interface
points), followed by one replay of this correction solve and the same horizon
measurement. Preserve the present archive and reference backend. Require the
same residual target and compare coefficients, constraints, horizon surfaces,
AKV masses/spins, iteration counts, time and peak memory. Floating-point
reassociation may prevent bitwise identity; accuracy tolerances must be set
from existing diagnostics before accepting the change.

## Horizon and AKV results

Both searches together take **217.545 s** including startup, versus the
historical 214.684 s. Peak RSS is 2.806 GB. Each horizon takes 191 iterations
and 611,200 sampled points, with one batch callback per iteration; both finish
below the unchanged limits. Accepted surface JSON files match the original
byte for byte, and all scientific report fields match exactly. Native-library
hashes agree and numerical sources did not change.

The finder phase itself takes 196.203 s. The following rows separate its
work rather than adding overlapping inclusive functions:

| Finder-phase work | Seconds | Share of finder phase |
|---|---:|---:|
| Fixed free-data sampling within geometry callbacks | 85.301 | 43.5% |
| Solved-field interpolation and Cartesian jets | 58.862 | 30.0% |
| Native FastFlow and output, excluding callbacks | 49.524 | 25.2% |
| Other callback/wrapper work | about 2.5 | 1.3% |

All geometry callbacks together cost 146.669 s. Python callback dispatch and
packing are small: `batch_callback` has just .052 s self time. The bridge
already batches the 3,200 points in each surface callback; there is no
per-point Python callback bottleneck to eliminate.

Across the complete CLI, the existing C++ seed bridge consumes 94.155 s,
including startup. The native stack sample identifies HiSpID automatic-
differentiation jet arithmetic and seed geometry within that bridge, plus
FastFlow surface integrals/harmonic radii. Its host point loop is serial.
OpenMP over independent sample points is a targeted candidate, subject to a
thread-safety audit and validation of identical geometry/error handling. A
device implementation would need the seed/jet code to be device-compatible;
changing precision is not part of this proposal.

The interpolation cost includes 23.884 s in interpolation of the six cached
meridional partial arrays, about 20.8 s constructing sampling plans, and
13.993 s in derivative assembly. These are nested within the 58.862 s row.
Scalar/vector basis factors differ, but coordinate and interpolation rows can
potentially be shared. Moving surfaces prevent simply reusing all spatial
plans from the preceding iteration without checking the point coordinates.

There is also unnecessary derivative work in the **FastFlow-only** API:
`physical` returns gamma, K and first derivatives of gamma, but invokes the
general conformal sampler, which constructs second derivatives of phi and W.
A first-derivative path can retain every required physical field while avoiding
that work. The native free-data API similarly returns much more than this
observer consumes. This must be implemented as a separate, validated path;
AKV curvature diagnostics still need second derivatives. No speedup from such
a specialization has been measured here.

FastFlow retains approximately 1.3 GiB of raw diagnostic output in this replay.
The 49.524-second native figure includes that I/O; the present profile does
not independently measure its share. A later bounded compute-vs-output test
can isolate it while retaining the accepted surfaces and convergence history.

The AKV CLI takes **27.961 s** with 3.320 GB peak RSS. Of this, 20.873 s is
sampler construction; the two AKV calls take 6.703 s, or 6.738 s including
their surrounding measurement bookkeeping. The reported masses, signed spins,
qualification details and mode diagnostics match the baseline exactly. This
small eigensystem is not the first porting target. For the fixed reporting
unit, each mass remains about .500000194 and each dimensionless spin about
.699999713.

The complete measured solve + two horizon searches + AKV pipeline is
536.455 s, about 8.94 minutes. It excludes Bondi diagnostics, parameter-control
finite differences, initial cold solves, compilation, and evolution.

## Device-port boundary

The measured core assembly and local tensor algebra are plausible Kokkos
kernel candidates. A useful solve port should keep coefficient arrays, fixed
geometry, field jets, residuals and Krylov vectors on device across repeated
actions. The present C Krylov/Python callback interface and SciPy LU/SuperLU
preconditioners use host arrays; replacing one inner loop with a GPU kernel
would retain these host boundaries and require transfer measurements.

Start with one fused kernel and a host-vs-device benchmark, including transfer
cost. A complete device solve would also need compatible spectral transforms,
reductions and preconditioning. Those are portability/integration requirements,
not the current runtime bottlenecks. This profile supports a targeted compiled
backend; it does not establish a GPU speedup, node scaling, or a need to
rewrite the entire solver.

## Reproduction and retained evidence

The compact record is in
`validation/hyperboloidal/evidence/performance-profile-01/`; large archives and
per-iteration finder output stay in the build directory. The baseline input
archive hashes are:

- Warm start: `5b96bb9c030673b9438c2c75aefd3fd80006c0f8034b59481f666d5613efa27b`.
- Fixed geometry for the horizon/AKV measurements:
  `5f12381a4a06d5712f42ed58737dd8020a5a263c85de8a350e9b8bbc7c720f3b`.

To replay, use the Python executable and environment in each phase's
`launch.json`, invoke `profile_entry.py --output NEW_PROFILE_DIR --`, and append
the recorded command. Replace each numerical `--output` with a fresh directory;
these CLIs reject existing output directories. Run phases sequentially. The
AKV phase requires the native horizon report and accepted trial files. Frozen
geometry snapshots and exact native libraries are required by those CLIs.

To regenerate the compact analysis of an existing campaign from the repository
root (using the recorded Python environment):

```sh
python validation/hyperboloidal/analyze_performance_profile.py \
  --profiles build-hyperboloidal/performance-profile-01 \
  --baseline build-hyperboloidal/akv/calibration-01/evaluation-01
```

This writes `analysis.json` containing selected functions with caller timings
and the baseline comparisons. The profiler wrapper and analysis helper are
the only new executable code; all solver, geometry, FastFlow and AKV numerical
sources are unchanged.
