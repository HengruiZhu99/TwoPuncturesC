# Frozen-state global Wlog control

No nonlinear solve or physical free-data modification was performed. Each
control reconstructs `binary-scalar-window-01` with its frozen Python tree
and an exactly source-matched native bridge library.

The raw logarithmic/angular puncture parametrix, with identical log scale,
is extended through the core. Its sum is tapered only by the already
existing scalar spherical window [.60,r0=.6402906611935943]. The exact
change of fixed field is transferred with `delta=oldWlog-newWlog`. Total W
is unchanged before finite interpolation/projection. All resulting changes
are representation errors, not a newly solved state.

## Completed controls

| Control | Independent H max | Independent momentum norm max | Overlap W | Overlap normal dW |
|---|---:|---:|---:|---:|
| Original saved state | .218645 | .387182 | .000527 | .017549 |
| Global split in both patches | .220497 | .140787 | .023204 | .360912 |
| Global split in core only | .220497 | .140787 | .000428 | .019773 |

The core-only overlap Ahat mismatch decreases .026329 -> .016393.
The 1368-record dense operator selector changes momentum maximum
.376051 -> .123069; the independent ADM evidence is limited to the original
87 physical probes, using all four original locally scaled FD spacings.
The final independent momentum component differs from the exact-jet selector
by 2.41e-7, with approximately fourth-order convergence across the steps.

The compact puncture-centered Wlog taper is therefore a substantial source
of finite-radius momentum error. The Hamiltonian error remains essentially
unchanged, and the innermost rho<.001 momentum selector slightly worsens.
The correction does not explain every error or qualify the data.

Core nodal W is preserved to 1.24e-14. Projecting the known global logarithm
into the existing shell ell8 basis instead changes shell nodal W by .05464.
The isolated shell-only transfer reproduces the large overlap degradation;
the core-only transfer avoids it. This supports patch-specific analytic
splits with explicit fixed offsets in both physical interface conditions.
The offset signs for Delta=f_core-f_shell are core `c-s+Delta` and shell
`s-project(c)-project(Delta)`; the homogeneous JVP contains no fixed offset.

High polar tails fall modestly (Wy last4 17%, last20% 26%); radial tails
improve only about 10% and some components slightly worsen. This is a
targeted diagnostic, not an argument for spectral convergence or acceptance.

## Files and reproduction

- `scalar-taper01/` contains the completed common-split control and all four
  independent ADM observations.
- `overlap-isolation/` contains core-only and shell-only overlap comparisons,
  plus the shell projection change versus radius. Its residuals are
  operator-based selectors only.
- `core-only01/` contains the completed core-only independent ADM control.
- `scalar-window01/` is a superseded first control using the metric taper
  [.45,.60], completed before the instruction changed. It has its own exact
  script snapshot; its independent momentum maximum is .141051 and its
  overlap derivative mismatch is .891484. It is retained as provenance.

Use `audit.py --repository-root REPO --archive ARCHIVE --output OUT` and add
`--core-only` for the preferred diagnostic. `--selectors-only` omits repeated
ADM observations. Every completed directory retains the executed script.
No solver or provider source is edited by this diagnostic.
