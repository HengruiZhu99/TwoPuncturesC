# FastFlow convergence and concurrent binary searches

Measured 2026-11-09 on the frozen `cpu-optimization-01/solve/solution.npz` binary.
N flow (`--flow shear --flow-alpha 1`) is now the Python/CLI default.
Both horizons converge in 35 iterations instead of 191. With two independent
processes, the warm paired measurement takes 14.19 s instead of 49.81 s when
both runs omit the native harmonic debug table. This is a bounded diagnostic
comparison, not a new initial-data solve, resolution study, or evolution test.

## Literature and implementation mapping

[Gundlach, Phys. Rev. D 57, 863 (1998)](https://arxiv.org/html/gr-qc/9707050)
describes a preconditioned spectral update

\[
\delta a_{\ell m}=-\frac{A}{1+B\ell(\ell+1)}(\rho\Theta)_{\ell m},
\qquad A=\frac{\alpha}{L(L+1)}+\beta,\quad B=\beta/\alpha.
\]

The paper recommends N weighting with \(\alpha=1,\beta=1/2\).
For \(F=r-h\), \(u=|\nabla F|_\gamma\), and physical unit normal \(s^i\),
this weight is

\[
\rho=u\sigma,\qquad
\sigma=\frac{2r^2}{(\gamma^{ij}-s^is^j)(\delta_{ij}-\partial_i r\partial_j r)}.
\]

In our native finder, `expansion`, `standard`, and `shear` select H, C, and N
weighting respectively. `shear` is the native option's name, not an additional
physical shear equation. The wrapper previously hardcoded C weighting,
\(\rho=u\). It now exposes the existing native options without changing
`fastflow.cpp` or the physical geometry callback. N weighting normalizes the
dominant angular part of the equation by the local geometry; its multiplier
cannot be directly transferred to C weighting.

The native implementation ties `beta = 0.5*alpha`: `flow_alpha` scales the whole
update while keeping B=0.5. This experiment does not independently optimize
alpha and beta. The old alpha=.02 with C weighting is not Gundlach's recommended
N-flow configuration. ABI3 adds the choice of weighting; ABI1 and ABI2 remain
available and retain C weighting. Python/CLI defaults are N/1, with two
independent workers in the frozen-archive measurement driver. Reproduce the old
flow explicitly with `--flow standard --flow-alpha .02`; historical qualified
controller settings without a `flow` key are explicitly dispatched as C flow.
Sealed benchmark snapshots retain the defaults used when recorded. Settings are explicit in
`validation/hyperboloidal/fastflow-nflow-settings.json`.

The final default-only CLI check is retained in
`validation/hyperboloidal/evidence/fastflow-default-01`: both independent workers
overlap in time, take 35 iterations, and return trial files byte-identical to
the explicit N/1 run. Sixteen relevant native, wrapper, controller and CPU
kernel tests pass after changing the defaults.

## Controlled measurements

All runs use the same saved numerical data, L=32, ntheta=40, 3200 quadrature
points, expansion RMS tolerance 1e-8 and mass-change tolerance 1e-10. Searches
remain fully nonspherical and independent for the two holes. Caps are 240
iterations, 180 s per finder, and 900000 geometry samples per hole.

| Native weighting | alpha | Iterations A/B | Final expansion RMS, hole A |
|---|---:|---:|---:|
| standard (C), baseline | .02 | 191 / 191 | 9.78e-9 |
| standard (C) | .04 | 92 / 92 | 9.59e-9 |
| shear (N), recommended | 1 | 35 / 35 | 8.27e-9 |
| shear (N) | 1.5 | 34 / 34 | 8.82e-9 |
| shear (N), 10% larger seed | 1 | 38 / 38 | below 1e-8 |

The original seed is already the isolated Liu-coordinate Kerr horizon,
`k*hole.liu_coefficient`, with coefficient r+/4; see
[Liu, Etienne and Shapiro](https://arxiv.org/html/1001.4077v1).
The binary solution's mean radius is about 2.6% smaller. A conformal metric
alone does not define a marginally trapped surface: the solved physical metric
and extrinsic curvature enter the finder. We did not replace the search by a
seed surface or assume that the two solutions are related by symmetry.

N/1 reduces iterations by 5.46x. N/1.5 saves only one more iteration and is not
preferred without broader robustness evidence. The recommended surface differs
from the baseline by less than 9.62e-10 of its mean coordinate radius on the
finder quadrature. Coordinate-spin masses differ relatively by less than
1.80e-13. Recomputing the same Cook--Whiting AKV diagnostic on the new surfaces
changes masses/spins by less than 1e-12. Normalized masses remain approximately
0.500000194 each, and dimensionless spins approximately 0.699999713. This
preserves the convention that the reference sum of horizon masses is one;
the archive's internal units remain unchanged.

Seven native bridge tests pass, including N/1 on rotated Kerr with a displaced
finder center and a 10% enlarged seed. Six concurrency/controller tests pass.
The C/.02 final trial files are byte-identical before and after ABI3/debug-output
changes. Fresh sequential and concurrent C/.02 searches are also byte-identical.

## Execution and timing

The bridge serializes calls through a process-wide mutex and owns Kokkos/MPI
state. Therefore the two searches run in fresh subprocesses, not concurrent
native calls in one process. `--workers 2` is the measurement CLI default;
`--workers 1` retains sequential execution. The OpenMP budget of four is split
into two threads per worker. Each child retains its own provenance, log,
iteration history and accepted surface. Failure of either child invalidates
the pair; the other child's successful result is retained. No hole is inferred
from the other. Cached build receipts are written atomically.

Before disabling basis dumps, fresh sequential time was 99.67 s versus 59.09 s
concurrent. With dumps disabled in both cases, the final controlled comparison
is concurrent C/.02 = 49.81 s versus concurrent N/1 = 14.19 s, a 3.51x wall-time
speedup. The iteration reduction is larger because setup costs remain.

Native `output_ylm` wrote about 0.69 GB per hole, independent of the final
surface. Disk pressure interrupted the first N/1 attempt during initialization
and a first N/1.5 launch before measurements. These are infrastructure failures,
not nonconvergence. The successful first N/1 run included a cold rebuild and
disk pressure; its 76.98 s total is not a warm performance result. The C/.04
timing was also affected by disk pressure. Only regenerable basis tables were
removed, with sizes/hashes recorded; residual histories, accepted surfaces and
numerical archives remain. ABI3 now disables this debug dump. A rerun verifies
identical C-flow numerical results without it.

## Reproduction and limits

Raw runs and `comparison.json` are in `build-hyperboloidal/fastflow-tuning-01`.
Compact retained evidence is in `validation/hyperboloidal/evidence/fastflow-tuning-01`.
The source archive and exact geometry libraries are identified by their hashes
and the existing CPU-optimization evidence. No old evidence bundle was changed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONPATH=python:validation/hyperboloidal
python validation/hyperboloidal/measure_binary_horizons.py \
  --solution build-hyperboloidal/cpu-optimization-01/solve/solution.npz \
  --output build-hyperboloidal/my-new-nflow-measurement \
  --lmax 32 --ntheta 40 --iterations 240 --seconds 180 \
  --maximum-samples 900000 --expansion-tolerance 1e-8 \
  --mass-tolerance 1e-10 --radius-factor 1 --flow shear --flow-alpha 1
python validation/hyperboloidal/analyze_fastflow_tuning.py \
  --root build-hyperboloidal/fastflow-tuning-01
```

The analysis verifies accepted surfaces, charge agreement and unchanged C-flow
trials, and creates `convergence.png` and `convergence.pdf`. Commands and source
snapshots are retained in worker receipts. AKV uses the unchanged
`performance-profile-01/akv-settings.json` with fixed mass unit 1/3.

This validates faster termination on one saved binary and a rotated analytic
Kerr fixture. It does not establish robustness for common horizons, extreme
spins, distorted merger data, new initial-data resolutions, or evolution
interpolation. The nominal seed and a larger seed agree closely, but these
tests do not prove global outermost-MOTS uniqueness. Future parameter control
must obtain a fresh measurement qualification: the weighting is now bound in
qualification/controller checks, so C-flow receipts cannot silently qualify
N-flow control. No recalibration was performed here.
