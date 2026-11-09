# C++/OpenMP optimization of the hyperboloidal initial-data solver

Implemented the measured priorities from `HYPERBOLOIDAL_PERFORMANCE.md`.
Subsequent FastFlow weighting and concurrency improvements are documented in
`HYPERBOLOIDAL_FASTFLOW_TUNING.md`; timings below preserve the earlier experiment.
The new default uses C++17/OpenMP for core Cartesian derivative assembly,
curved longitudinal/divergence evaluation, and metric tensor contractions.
The native seed evaluator also parallelizes its independent point loop.
There are no changes to the elliptic equations, scalar/vector bases, focus
conditions, interfaces, hyperboloidal layer, physical parameters, stopping
tolerance, FastFlow equations, or AKV definition. No evolution was performed.

## Measured result

Same local Apple M5 Pro, fine grid (401,328 unknowns), warm-start correction,
FastFlow settings, and AKV settings as the preserved profile. New runs use
`OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=1`. Native libraries were already
built. All stages run sequentially under the same cProfile wrapper.

| Complete stage | Preserved baseline | Optimized | Speedup |
|---|---:|---:|---:|
| Correction solve | 290.949 s | 66.438 s | 4.38× |
| Two FastFlow horizons, including setup | 217.545 s | 108.281 s | 2.01× |
| AKV, including setup | 27.961 s | 8.965 s | 3.12× |
| Total | 536.455 s | 183.684 s | 2.92× |

Peak process RSS falls from 3.956 to 3.758 GB for the solve, 2.806 to 1.121 GB
for FastFlow, and 3.320 to 1.647 GB for AKV. Do not add these process peaks.
These are individual bounded replays, not statistical speedup guarantees,
thread-scaling curves, cold-start timings or Aurora measurements.

Three-call fixed-state microbenchmarks separate kernel throughput from Newton
iteration counts. The NumPy Jacobian action, *after* removing duplicate shell
work, takes 2.350 s. C++ takes .292 s with one thread and .206 s with four.
Thus most of the improvement comes from fused loops/data reuse; OpenMP gives
another 1.42× on this action. The representative seed sample falls from .0694 s
with the preserved native library to .0393 s with serial optimized C++ and
.0113 s with four threads. Do not attribute its entire 6.2× gain to threading:
the new build also uses `-O3`, retaining `-ffp-contract=off` and no fast-math.

## Changes and boundaries

1. The shell Jacobian now returns the already-computed `A:dA` contraction to
   the outer scalar equation. It no longer recomputes the shell longitudinal
   perturbation/divergence and contraction.
2. Core derivative assembly loops over independent points in C++, accumulating
   modes with small local arrays. Collocation kernels index the meridional
   partial arrays directly instead of repeating them over azimuth. Scalar and
   constrained vector bases remain distinct.
3. Curved longitudinal tensors/divergences and the metric contraction use
   fused point-local kernels. The tensor product uses staged lowering of one
   tensor; rounding order differs from the four-operand NumPy einsum.
4. The HiSpID native point loop uses static OpenMP scheduling. All point
   temporaries are local and output/status entries are disjoint. Kernel and
   jet sources were inspected for shared mutable state; the new 1025-point
   seed outputs match the old library exactly in the retained fixture.
5. Componentwise sampling shares coordinate/interpolation rows and interpolates
   all four components together. FastFlow's all-core path requests only solved
   values and first derivatives. General shell/blend sampling and AKV retain
   the full second-derivative path; no symmetry assumption is introduced.
6. Diagnostic archive loading now constructs a `BinaryCTTRepresentation`
   without collocation free-data tensors, elliptic operators or inverses.
   Full solves still construct all operators. A common reference object is
   shared between the two analytic splits. AKV sampler setup drops from
   20.873 to 2.531 s without mixing frozen-source processes.
7. Native libraries are keyed by source hashes, compiler/version and flags.
   Solve/export receipts record CPU kernel identity, source files and library
   hashes. Frozen FastFlow/AKV/comparison processes bind the exact saved CPU
   library; seed lookup checks library bytes as well as source hashes.

The native seed still constructs the full free-data jet. Replacing its
automatic-differentiation implementation or specializing its derivative order
is deferred: threading already removed most of that cost, and a separate seed
ABI would need additional validation. FastFlow itself is unchanged.

## Accuracy and conditioning qualification

- All 197 discovered hyperboloidal tests ran with no failures (195 passed,
  two optional tests skipped). The skipped native Krylov ABI test was then
  explicitly enabled and passed. The remaining skip requires a separately
  supplied saved full Schwarzschild solve; no new one was launched.
- The three new parity tests also pass in a separately compiled **serial C++**
  build. They cover arbitrary nonsymmetric tensors, tensor broadcasting,
  both focus bases, ordinary/near axes and near-puncture points, lightweight
  sampling, first derivatives, and overlap/shell fallback.
- On the fixed fine-grid saved state, residual disagreement is at most
  `7.642e-16`; Jacobian disagreement for the retained nonspherical direction
  is at most `2.776e-17`. Componentwise errors are retained. Relative residual
  errors can be misleading when the residual is almost zero.
- The correction solve reaches the **unchanged `1e-8` weighted tolerance**
  with final norm `8.819e-9`. It takes three Newton updates and 141 Krylov
  iterations, versus two and 80 originally. Rounding changes the Krylov path;
  neither iterations nor coefficients are claimed to match bitwise.
- The largest raw coefficient change is 59.507 (0.763% of the largest baseline
  coefficient), at radial/polar index (55,0), sine m=6, W^y (state index 2).
  Near-axis basis factors are very small, so raw coefficient magnitude is a
  poor physical error measure. Across all core collocation points, represented
  scalar correction changes by at most `5.30e-12` and vector correction by
  `4.07e-9`. Gradient and Hessian changes are also recorded, not hidden:
  scalar Hessian maximum difference is .154 versus baseline maximum 44250;
  vector Hessian maximum difference is 21.4 versus baseline maximum 4.01e9.
- Collocation physical H maximum is `4.52838e-5`, versus `4.52878e-5`;
  momentum-covector maximum is `.02288076284`, versus `.02288078091`.
- At 111 independent off-grid locations, including 24 ordinary/near-axis
  points and the horizon/interface/layer/collar regions, physical metric and
  extrinsic-curvature relative L-infinity differences are `6.33e-13` and
  `1.49e-12`. This is a bounded comparison, not a bound everywhere.
- The independent Cartesian ADM observer uses two FD4 spacings. H differences
  are at most `1.79e-7`, compared with `1.69e-4` observer-halving change;
  momentum-covector differences are `3.12e-7`, compared with `9.78e-4`.
  Near-axis H differences are `1.13e-8`, and momentum differences `1.87e-11`.
- At three nonspherical scri points, phi and its first/second derivatives and
  W values agree exactly. `grad_W` and `Ahat` differ by at most `2.19e-10`
  and `3.06e-10` absolute. Boundary rows, layers and slicing are unchanged.
- Both FastFlow surfaces still converge in 191 iterations. AKV masses differ
  by at most `7.80e-15` in internal units; dimensionless spins by `6.69e-14`.
  Both retain the full AKV qualification. Numerical source receipts show no
  changes during the runs.

This validates an optimization of the existing data construction. It does not
repair or requalify the underlying basis conditioning, establish new resolution
convergence, prove quasi-circularity, or certify binary evolution readiness.
The baseline and NumPy oracle remain available. Do not demand identical raw
coefficients from floating-point rearrangements of this ill-conditioned solve.

## Use and reproduction

The optimized backend is the default. `OMP_NUM_THREADS` controls its thread
count; without it, point kernels use at most four threads. Small batches avoid
starting parallel regions. For reproducible timings use:

```sh
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=python:validation/hyperboloidal
```

`HYPERBOLOIDAL_BACKEND=numpy` selects the array-kernel reference (the native
seed library still exists). `HYPERBOLOIDAL_OPENMP=0` builds serial C++ kernels
and seed bridge in a fresh process. There is no silent fallback after a build
failure. On Linux use a C++17 compiler with OpenMP; on macOS the tested setup is
Apple clang plus Homebrew libomp. `CXX` selects a compiler executable, and
`HYPERBOLOIDAL_LIBOMP` can override `/opt/homebrew/opt/libomp`.

Compiled artifacts live in `build-hyperboloidal/cpu-kernels` and
`build-hyperboloidal/hispid-bridge`. Keep recorded library bytes when retaining
a frozen archive. Bindings validate tensor shapes and library hashes before
native access. No GPU/Kokkos dependency was added.

The exact commands and environment are in each profile's `launch.json` under
`build-hyperboloidal/cpu-optimization-01`. Commands use the same original
warm-start/configuration paths as the baseline. Output directories must be
fresh. The compact record is
`validation/hyperboloidal/evidence/cpu-optimization-01/`; large NPZ states,
frozen snapshots, full pstats and per-iteration FastFlow output remain in the
build directory. Reproduction helpers are:

- `benchmark_cpu.py`: three-call fixed-state operator and seed comparisons;
  run once with one thread and once with four.
- `verify_cpu_optimization.py`: baseline/candidate physical-field and ADM
  constraint comparisons at two observer spacings.
- `profile_entry.py`: unchanged CLI profiling with command/environment capture.

The remaining measured costs are native FastFlow/output (57.4 s), horizon
sampling-plan/basis construction (18.2 s), shell derivatives, preconditioning,
and native Krylov work. Those are later profiling targets; this change does
not alter solver tolerances or horizon output frequency to improve timing.
