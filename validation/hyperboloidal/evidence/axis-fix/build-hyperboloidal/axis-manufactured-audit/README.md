# Independent ordinary-axis and puncture-corner controls

These scripts do not solve or alter the binary equations, free data,
hyperboloidal layer, gauge, sampler, or runtime grid.

`audit.py` interpolates analytic Cartesian polynomials of amplitude 100,
including coupled Cartesian-vector fields, on the actual mapped grid.
Exact Cartesian derivatives independently determine the flat vector
operator. The legacy 56x72 representation's maximum vector-operator error
on the declared axis/shrinking-angle set is 8.88e-9, and the factor-free
residual Fourier round trip is accurate to 2.22e-15. No ordinary-axis
parity, map-chain-rule, or projection-normalization defect is reproduced.
The rational low-mode fields in this preliminary smooth control are raw
interpolants without focus-constraint lifting: their tau defects and
resulting errors are reported, not presented as admissible solved data.

`cusp.py` tests the specific first-order focus cusp

```
f=(x-b)y/r_plus, W=(f,0,0)
P_old=sqrt(2)b(xi*eta-1)/[(1-t)(xi-eta)]
P_new=D*P_old=sqrt(2)b(xi*eta-1)(xi+eta)/(1-t)
```

The new representation uses q*P_new/D. Its two m1 focus numerator
conditions are imposed by an independent low-degree polynomial lift.
Exact physical product/quotient derivatives supply the reference Hessian
and complete flat vector operator, including grad(div W)/3.

The maximum vector-operator error at the common fixed-radius layer probes
is:

| Grid | Old | New constrained numerator |
| --- | ---: | ---: |
|40x52|.08706|1.03e-7|
|40x72|.10747|1.03e-7|
|56x72|.06672|9.21e-12|

Radial+polar midpoint probes show the same effect: .19786 to 2.58e-7 at
40x52, .23431 to 1.87e-7 at 40x72, and .14531 to 1.15e-11 at 56x72.
Polar refinement alone does not resolve the directional corner. The
old coefficient's corner can contaminate radial interpolation far along
the ordinary axis, despite correct axis parity and exact field values at
the collocation rows. Near-focus derivative errors are separately retained;
the control does not claim uniform smoothness at the singular puncture.

`control01/` and `cusp01/` contain the reports, numerical arrays and source
hashes. Reproduction, from the repository root with the project Python:

```sh
python build-hyperboloidal/axis-manufactured-audit/audit.py
python build-hyperboloidal/axis-manufactured-audit/cusp.py
```

The scripts refuse existing output directories. Reproduce in a copied
checkout or rename the output directories deliberately; do not erase the
saved evidence. These manufactured controls motivate a new nonlinear
solve with the existing representation option; they do not qualify that
solve or the blended physical export.
