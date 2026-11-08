# TwoPunctures

Create initial data for two puncture black holes using a single domain
spectral method following

```
Marcus Ansorg, Bernd Brügmann, Wolfgang Tichy,
"A single-domain spectral method for black hole puncture data",
PRD 70, 064011 (2004), arXiv:gr-qc/0404056.
```

This is a stand-alone version of `Cactus`/`EinsteinToolkit` C code:

```
https://bitbucket.org/einsteintoolkit/einsteininitialdata/src/master/TwoPunctures/
```

Main modifs from `Cactus`/`EinsteinToolkit`

 * Switched off code for matter terms (`sources` array is always to 0)
 * Simplified some prototypes in `TP_Newton.c` 
 * Changed filenames and reduced to one header file
 * Parameters managed in a minimal/dummy way, see `TP_Utilities.c`
 * Commented out the line calling `Set_Initial_Guess_for_u()`

Please cite the [original paper](https://arxiv.org/abs/gr-qc/0404056) and [this paper](https://arxiv.org/abs/2101.08289) if you use this code. 

## HowTo

 * Compile (using `gcc`) with:
   ```make clean && make```
   
 * Compile (using `icc`) with:
   ```make clean && make CC=icc```
 
 * Additional flags may be similarily passed (see `Makefile`).

Shared library will automatically be generated.

This fork also provides [physical ADM sampling and measured solve diagnostics](PHYSICAL_API.md).
Run `make test` for exact rest-puncture, boost/spin, and sequential-solve controls.

An experimental curved four-field HiSpID backend is built separately with
`make -j1 hispid`. See [the formulation and interface](docs/HISPID.md),
[validation evidence](docs/VALIDATION.md), and [milestone status](docs/HISPID_STATUS.md)
before using it. Its quantitative validation limits differ from the
Bowen–York backend; published high-boost reproduction and high-parameter
binary horizon-enclosure qualification remain incomplete. The current
moderate binary passes its preliminary enclosure checks.
 
Both equation systems support selectable GMRES and BiCGStab through a shared
linear engine. See [interfaces, preservation controls and measured limits](docs/KRYLOV_BACKENDS.md).

An optional [direct spherical single-hole path](PHYSICAL_API.md#direct-single-hole-grids)
solves axisymmetric Bowen–York data and represents analytic coaxial Kerr seeds
without an inactive second focus. Its Liu-coordinate control converges at
spin 0.9999. This CPU path requires `python/requirements-single-hole.txt`;
it is separate from the native binary solver and is not an evolution code.

## Interface with GR-Athena++

An independent [hyperboloidal puncture backend](docs/HYPERBOLOIDAL.md) solves
the coupled vacuum constraints on a compact domain reaching null infinity.
Its first qualification reproduces the current Schwarzschild wormhole slice;
the [curved binary extension](docs/HYPERBOLOIDAL_BINARY.md) adds native Kerr
puncture geometry, a prolate core, spherical shells, and a fixed hyperboloidal
layer. The [axis correction](docs/HYPERBOLOIDAL_AXIS_FIX.md) has independent
constraint-refinement checks. [Horizon parameter control and Bondi
diagnostics](docs/HYPERBOLOIDAL_PARAMETER_CONTROL.md) calibrate the selected
equal-mass, aligned-spin initial data without changing the bulk CTT equations.
The [Cook–Whiting AKV diagnostic](docs/HYPERBOLOIDAL_AKV.md) supplies a
normalized, divergence-free horizon spin and its consistent Christodoulou mass
for the current controller. The coordinate-rotation calibration remains a
separate preserved baseline. Reporting uses a fixed reference mass so the
target component masses are one half; this changes units, not the physical
binary or the hyperboloidal layer.
These bounded tests do not establish production binary evolution or orbital
eccentricity. AKVs are measured on saved built-in FastFlow surfaces without
assuming axisymmetry; degenerate or unqualified modes are not admitted to control.

Build this backend separately with `make -f Makefile.hyperboloidal`. The
linked documents describe tests, saved coefficient archives, and external
AthenaK/Kokkos prerequisites for the optional built-in horizon measurements.

Use the `Makefile` here- as is.
Linking without omp suppression in the header and compile Athena++.

See [this issue](https://bitbucket.org/bernuzzi/twopuncturesc/issues/3/athena-interface-and-omp)
 
## History

 * SB git issues activated from [v1.0.0](https://bitbucket.org/bernuzzi/twopuncturesc/commits/tag/v1.0.0)
 * FZ 09/2020 checked mem leaks (`fb7d1c0`)
 * SB 12/2019 changed the way `derivs` data are allocated, deallocate, and passed around. Extended parameter functionality, added output routines for derivs and bam's puncture_ps.
 * BD 09/2019 created lib
 * SB 01/2019 started
