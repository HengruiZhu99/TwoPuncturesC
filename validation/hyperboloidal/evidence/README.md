# Schwarzschild qualification evidence

This is initial-data qualification on the `codex/hyperboloidal-initial-data`
branch. It does not establish binary or evolution stability.

- `accepted/`: the complete four-field solutions at 20, 30 and 36 radial
  nodes per domain, nonlinear histories, independent Cartesian physical
  constraint checks, and raw sampled profiles. These node counts are not
  AthenaK mesh-block resolutions. All azimuthal modes through ell=2 remain.
- `coupled-n12/`: two complete current CPU production RHS evaluations, one
  native and one with the solved geometry. `input.cfg` is the actual parsed
  input; `configuration.txt` is only the resulting configuration identity.
  Source/build/input hashes and compact results are retained. The raw
  volume arrays can be regenerated with the documented audit command.
- `unit-tests.json` and `unit-tests.log`: original 39-test, zero-skip suite
  with source hashes. `unit-tests-worktree.log` records the relocated suite.
- `rejected/`: unsuccessful raw-residual stopping attempts, off-grid
  recovery failures, and packaging failures. None is counted as a pass.

The final declared Newton criterion requires discrete physical H,
covariant momentum, and unscaled boundary/interface residuals separately
below 1e-8. Its native weighted residual is 4.66e-8 and does not meet the
historical native gates. Independent off-grid acceptance criteria are
unchanged. The finest Cartesian Hamiltonian observer is near its roundoff
floor; the reported 4.40e-7 is a sampled bound, not a volume norm.

`accepted/run_schwarzschild_executed.py` is the byte-identical driver matching
the accepted report's SHA256. It was invoked with `--levels 20,30,36`. The
current driver changes that default and adds an external-source path option;
the equation and solver source hashes are unchanged.

Reproduce the independent observer with `make -f Makefile.hyperboloidal
verify-schwarzschild PYTHON=/path/to/python`; it reads saved solutions, runs
four Cartesian finite-difference steps, checks the dense curvature tail,
and writes new evidence in the ignored build directory. See
[the full instructions](../../../docs/HYPERBOLOIDAL.md) for native build and
complete boundary reproduction.
