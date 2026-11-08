# Parameter control on the fixed hyperboloidal slice

This note concerns repeated **initial-data solves only**. The curved CTT
equations, physical puncture locations and momenta, prescribed K and Omega,
compactification scale k, outer boundary data, and evolution equations stay
fixed during the first calibration. The selected targets are individual
horizon masses MA=MB=1/6 and aligned dimensionless spins chi_Az=chi_Bz=.7.
Bondi charges are monitors, not additional targets in that four-parameter
control problem.

## What transfers from the parameter-control paper

Mendes et al., [arXiv:2509.07291](https://arxiv.org/abs/2509.07291),
Sections II C--D, place a nonlinear controller around the elliptic solve and
measure its output before changing free parameters. They update a coupled
Jacobian with Broyden's method. Their XCTS excision rotations, outer shift
parameters, and ADM charge formulas do not directly apply to this CTT
puncture construction. Their separation between quantities measurable on
the initial slice and eccentricity, which needs evolution, does apply.

The adaptation below follows from our own field definitions and parameter
count. It does not claim that the present data inherit that paper's
quasiequilibrium boundary conditions or tested parameter range.

## Definitions and normalization

Use physical spatial metric gamma and extrinsic curvature K_ij, with
K_ij=-Lie_n gamma_ij/2. The CTT variables are

\[
\gamma_{ij}=\psi^4h_{ij}=\Omega^{-2}\phi^4h_{ij},\qquad
\psi=\phi/\sqrt\Omega,\qquad
K_{ij}=\psi^{-2}\widehat A_{ij}+\tfrac13K\gamma_{ij},
\]
\[
\widehat A^{ij}=M^{ij}+(L_hW)^{ij},\qquad
(L_hW)^{ij}=D^iW^j+D^jW^i-\tfrac23h^{ij}D_kW^k.
\]

Indices on Ahat are moved with h. The sampler exposes Ahat with both
indices raised. In the outer collar h=delta, so this distinction disappears.
The coordinates x=kX are already accounted for by psi_native/sqrt(k) and
Ahat_native/k^3. Charges computed from the physical tensors in x coordinates
are in the same physical mass-length units as the input seed masses: **do
not multiply these surface integrals by an extra power of k**.

The exact collar, including the last scalar chart, has

\[
r_{\mathscr I}=1,\quad h_{ij}=\delta_{ij},\quad K=-3,\quad
\Omega=(1-r^2)/2,\quad\phi=1+\Omega^3w,\quad
\partial_rw+3w=0\quad(r=1).
\]

The curved, non-CMC interior affects the solved collar coefficients but
does not alter formulas derived from its local asymptotic geometry.

## Derivation of the collar mass aspect

The regular defining function for which the spatial conformal metric is
exactly Euclidean is vartheta=psi^-2=Omega/phi^2. It is **not** the prescribed
Omega when phi is nontrivial. Set z=1-r, w0=w(1,n). The Robin row gives
w(r,n)=w0+3zw0+O(z^2). Direct expansion yields

\[
\vartheta=z-\tfrac12z^2-2w_0z^4-2w_0z^5+O(z^6).
\]

Our extrinsic-curvature sign is opposite to Bardeen--Buchman: their positive
expanding K is 3, and their conformal tracefree tensor is -Ahat. Their
coefficient c3 is therefore -2w0, and their rescaled radial curvature
coefficient d1 is -Ahat_nn. Substituting gives

\[
\boxed{m_B(n)=8w_0(n)+\tfrac12\widehat A_{ij}(n)n^in^j},\qquad
E_B={1\over4\pi}\int m_B\,d\omega,\qquad
P_B^i={1\over4\pi}\int m_B n^i\,d\omega,
\]
\[
M_B=\sqrt{E_B^2-|\boldsymbol P_B|^2}.
\]

These normalizations agree with Bardeen and Buchman,
[arXiv:1111.2596](https://arxiv.org/abs/1111.2596),
Eqs. (44)--(48), after the sign/conformal-factor conversion just stated.
Their Eq. (49) supplies the fixed-frame rotation charge used below. Their
conformally flat CMC specialization is local to scri; a curved interior is
not being substituted into a globally conformally flat formula.

The energy is the monopole; the mass-aspect dipole is **linear momentum**,
not a center-of-mass position. The rest mass equals energy only in a rest
frame. A small measured P for symmetric input is a useful residual symmetry
check, not an independently tuned condition.

An independent sign check uses spherical CMC data Ahat_nn=2C/r^3. Their
physical radial tracefree curvature is 2C/R^3, with areal radius
R=r phi^2/Omega. The exact Schwarzschild Hawking mass gives

\[
M=8w_0+C.
\]

The scalar coefficient alone would give the wrong answer whenever C is
nonzero. For angular data the implemented physical Hawking integral uses
actual gamma, K_ij, normals and surface area, without a symmetry assumption;
its limit on these asymptotically round spheres is E_B.

## Rotation charge and frame restrictions

Let Y_i=e_i cross x denote the three Cartesian rotations about the declared
origin. On r=constant these are tangent to the coordinate sphere. In the
flat collar, psi factors cancel exactly in the physical surface integral:

\[
J_i(r)={1\over8\pi}\int_{S_r}
(K_{ab}-K\gamma_{ab})Y_i^a s^b\,dA
={r^3\over8\pi}\int
\big[n\mathbin\times(\widehat A n)\big]_i\,d\omega.
\]

Taking r=1 gives the rotation Bondi charge in the fixed shear-free collar
frame. The sign is tested by a centered analytic Bowen--York spin tensor,
which gives J=S, and a displaced tensor, which gives J=S+D cross P_seed.
For the solved curved binary that last seed-sum identity is **not** assumed:
the integral includes the complete solved Ahat, including L_hW.

The round unit sphere, Cartesian angular coordinates, chosen origin and
initial cut fix the frame used by these diagnostics. A boost changes E and
P; translating the origin changes orbital angular momentum; changing the
cut by a supertranslation requires the corresponding Bondi transformation.
No intrinsic, supertranslation-independent spin of the whole binary is
claimed. The flat regular CMC collar is in the zero-leading-radiative-data
class on this initial cut; it does not assert that the entire spacetime has
no gravitational radiation. Changing to a radiative or non-flat collar
would require the additional shear terms and a renewed charge derivation.

Center of mass is measurable in principle from initial data after choosing
the Lorentz/boost generators and a cut/origin convention. For example,
Chrusciel, Jezierski and Leski,
[gr-qc/0307109](https://arxiv.org/abs/gr-qc/0307109),
Section 6, formulate all Poincare charges on approximate Bondi spheres;
their boost expression uses angular-momentum-aspect data and a specified
time cut. This is not the spatial-infinity dipole formula of the control
paper. We have not implemented or independently normalized that boost
charge here. Neither a horizon-coordinate centroid nor the dipole of w is
reported as Bondi center of mass.

## Regularity and logarithms

In this collar the regular scalar constraint can be written

\[
\Omega^2\Delta\phi-\Omega\nabla\Omega\cdot\nabla\phi
+\tfrac34(\phi-\phi^5)
+{\Omega^6\widehat A^2\over8\phi^7}=0.
\]

Linearization at phi=1 has indicial polynomial (p-3)(p+1).
The stored chart selects the regular p=3 branch; it does not set its angular
coefficient w0 to a constant. The Ahat source first enters at Omega^6.
With a smooth finite Ahat and the exactly flat, constant-K collar there is
no forced leading Omega^3 log(Omega) resonance. After factoring Omega^3,
the endpoint equation is precisely the Robin row above. This is a local
formal expansion, not a proof of global existence, uniqueness, or full
smoothness for arbitrary binary free data. A finite polynomial w cannot
itself diagnose a logarithmic branch excluded by its function space.

The charge evaluator checks h and its first two jets, K and its gradient,
the prescribed Omega jets and the phi chart on sampled collar spheres. It
reports the unaltered Robin and Ahat trace defects. These checks are not a
replacement for the independent physical constraints, resolution study,
or production scri tensor-pole/clock checks.

## Four horizon targets and four independent seed controls

For the currently requested aligned family use

\[
u=(\log m_A^{\rm seed},\log m_B^{\rm seed},
\operatorname{atanh}\chi_{Az}^{\rm seed},
\operatorname{atanh}\chi_{Bz}^{\rm seed}),
\]
\[
F(u)=\left({M_A-M_A^*\over M_A^*},
           {M_B-M_B^*\over M_B^*},
           \chi_{Az}-.7,\chi_{Bz}-.7\right),\qquad
M_A^*=M_B^*=1/6.
\]

The logarithmic/atanh parameterization is an optional safeguard; equivalent
explicit bounds on raw masses/spins are acceptable. It prevents a trial
from leaving the positive-mass/subextremal native Kerr seed family. Changing
the seed mass must not silently change physical separation, orbital momenta,
reference k, Omega/K, cutoffs or the outer vector boundary condition. In
particular, holding `separation_over_mass` fixed while changing the mass
would move the holes and would be a different control experiment.

For each independently found horizon compute

\[
M_{\rm irr}=\sqrt{A/(16\pi)},\quad
M_H=\sqrt{M_{\rm irr}^2+{|\boldsymbol S|^2\over4M_{\rm irr}^2}},
\quad\chi_i=S_i/M_H^2.
\]

The native FastFlow adapter uses coordinate-rotation surface integrals
for S, not intrinsic approximate Killing vectors. Thus chi is qualified by
that spin convention on a distorted horizon. The omitted trace term in
the native integral is harmless for these holes because K=0 throughout
their neighborhood. Monitor all three spin components, both masses,
surface expansion, complete sampling, angular/shape convergence and finder
centers; do not average the two horizons to conceal an asymmetric defect.

The implemented controller uses dimensionless raw parameters
(m_A_seed/M_target,m_B_seed/M_target,chi_Az_seed,chi_Bz_seed), with explicit
positive-mass/subextremal bounds rather than the optional logarithmic
parameterization above. Its initial Jacobian is a **heuristic**, not a
finite-difference measurement: the two diagonal mass gains are the measured
horizon-to-seed mass ratios, and the two spin gains are one. All initial
cross-terms are zero. This is an admissible Broyden initialization, not
evidence that the real response is diagonal or that all columns have been
resolved. For accepted steps s=u_{k+1}-u_k and y=F_{k+1}-F_k, the generally
valid rank-one update is

\[
J_{k+1}=J_k+{(y-J_ks)s^T\over s^Ts}.
\]

The shortened update using only the new residual relies on an undamped
exact Newton step. It must not be copied unchanged after line search,
clipping, trust-region damping or an inexact solve. Inspect singular values
of the scaled Jacobian approximation, while recognizing that its initial
rank is assumed. If the heuristic stalls, independently measured response
columns can diagnose whether a physical control direction is resolved.
Such finite differences must exceed solver/finder noise and should be
checked at one smaller perturbation. A small singular value of a resolved
response matrix means that the requested outputs cannot be controlled
reliably at that diagnostic accuracy. The mass-spin coupling is retained
when learned by the full secant update.

Before dispatching a control solve, the driver requires an external
measurement-qualification receipt bound to the initial coefficient archive,
horizon report and finder settings. Recorded angular and grid sensitivities
set an operational residual-tolerance floor at ten times their maximum
(and no less than 1e-8). These differences are not rigorous error bounds,
particularly when refinement is nonmonotone. Mass sensitivities must use
the same target-mass normalization as F. Qualification of the initial
state does not automatically qualify every later geometry: repeat the
angular/grid charge check on the selected calibrated state before claiming
physical target accuracy. A converged fixed-resolution control residual
alone is a narrower result.

Do not append E_B, P_B, or J_B targets to these same four residuals without
additional independent free parameters. Bondi energy differs from the sum
of horizon masses through binding, orbital and exterior-field energy.
For a different future request specifying Bondi energy and mass ratio, those
could replace the two horizon-mass targets; they are not extra constraints.
Near circular data energy is poorly conditioned as a control for radial
momentum because its leading dependence is quadratic near P_r=0.

The equal aligned input has inversion and plane symmetries, so some charge
components vanish in the continuum. Such symmetry-forced rows do not
supply independent control rank. The implementation still measures them
without symmetry projection. A reduced two-parameter common-mass/common-
spin controller is possible only if one deliberately restricts the solve
to that symmetric subfamily; the current plan retains four independent
parameters and per-hole outputs.

## What is validated and what remains outside this task

`python/hyperboloidal_bondi.py` reads solved w and Ahat directly at scri;
it does not finite-difference phi three times or subtract nearly equal
physical asymptotic metrics. Its focused tests cover monopole/dipole
normalization, all spin directions, a nonzero CMC radial constant,
displaced orbital rotation, rejected collar changes, and an independent
physical Schwarzschild Hawking check. Analytic nonspherical charge tests
test the functional; they are not presented as solved vacuum binaries.

`validation/hyperboloidal/diagnose_bondi.py` records angular refinement,
finite-radius Hawking integrals, archive/source hashes, raw collar defects
and the distinction between quadrature sensitivity and elliptic error.
Quadrature roundoff is not a physical error bar: the same charge must be
compared across independently solved resolutions before assigning a total
accuracy. A small net momentum in this symmetric case does not validate
the response to a deliberately boosted nonsymmetric binary.

No t=0 measurement certifies eccentricity, a quasi-circular orbit after
initial relaxation, or final waveform quality. PN orbital momenta remain
an initial estimate. Those questions need later evolution, which is not
part of this parameter-control task.

## Recorded charge diagnostics before horizon calibration

The following are measurements of the existing three vector-only states,
not outputs of a new calibration. All use the same physical free data and
outer shell/layer. Coarse and middle archives use their original sampler
configuration, while the selected fine archive uses its recorded C6 export;
the latter change is supported only in the core/shell overlap and therefore
does not change any sampled collar field or charge here.

| Core radial x polar | E_B | J_Bz | norm(P_B) |
|---|---:|---:|---:|
| 40 x 52 | 0.3346812308041965 | 0.1606884339876337 | 7.0851e-9 |
| 48 x 62 | 0.3347015428847111 | 0.1606882563430684 | 5.8849e-9 |
| 56 x 72 | 0.3346931025720904 | 0.1606878811723625 | 3.6662e-9 |

Receipts are `build-hyperboloidal/parameter-control/bondi-coarse-01/`,
`bondi-mid-01/`, and `bondi-selected-fine-01/`, each with `report.json`
and angular `profiles.npz`. The selected fine archive is
`build-hyperboloidal/axis-fix/vector-56x72/smooth-export-01/solution.npz`
(SHA256 prefix `47a7f99a`). All three evaluations report no source changes
during execution. The six focused tests are recorded in
`build-hyperboloidal/parameter-control/bondi-tests-01.log`.

Energy is nonmonotone with resolution: its sampled range is 2.0312e-5
and the middle-to-fine change is -8.4403e-6. The two Jz changes are
-1.7764e-7 and -3.7517e-7. Thus these measurements do **not** establish
an asymptotic order or a converged charge error bar. They show finite
resolution sensitivity much larger than quadrature sensitivity. Small P
is primarily a symmetry check; no physical kick is inferred.

For the fine state, the scalar and curvature energy terms are
0.4144901245972002 and -0.0797970220251098. Angular orders 24 and 36
differ in E and Jz by about 2e-15. The sampled Robin defect is 7.39e-13,
the Ahat trace defect is 2.84e-13, and the collar/chart checks are at
roundoff. The independently reconstructed physical Hawking masses differ
from the scri E_B by -1.0665e-6, -3.1084e-7, -3.8239e-8, and -5.9515e-9
at r=.97,.98,.99,.995, respectively. This supports the energy formula and
the radial limiting procedure; it does not replace elliptic convergence.

A reproduction command from the repository root is:

```sh
PYTHONPATH=python python validation/hyperboloidal/diagnose_bondi.py \
  --archive build-hyperboloidal/axis-fix/vector-56x72/smooth-export-01/solution.npz \
  --output build-hyperboloidal/parameter-control/bondi-selected-fine-reproduction
```

The output directory must be new, so earlier evidence cannot be overwritten.
