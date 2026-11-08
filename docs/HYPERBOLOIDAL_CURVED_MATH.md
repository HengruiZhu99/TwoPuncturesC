# Curved puncture hyperboloidal CTT construction

This note distinguishes the mathematical construction from demonstrated
numerical acceptance. It does not certify a converged binary, quasi-circular
evolution, or global existence theorem. The accepted Schwarzschild evidence
and its operators are unchanged.

## Free data and physical equations

Use Cartesian compact coordinates x=kX, a positive conformal metric h, and
the conventions

\[
\gamma_{ij}=\Psi^4h_{ij},\qquad
K_{ij}=\Psi^{-2}\widehat A_{ij}+\tfrac13\gamma_{ij}K,\qquad
\widehat A^{ij}=M^{ij}+(\mathbb L_hW)^{ij},\qquad
\Psi=\phi/\sqrt\Omega.
\]

Here W is contravariant, M is tracefree with respect to the **final** h, and
\((\mathbb L_hW)^{ij}=D^iW^j+D^jW^i-\tfrac23h^{ij}D_kW^k\).
All Python tensor jets use derivative indices last. The vacuum equations are

\[
\Delta_h\Psi-\tfrac18R[h]\Psi
+\tfrac18\widehat A_{ij}\widehat A^{ij}\Psi^{-7}
-\tfrac1{12}K^2\Psi^5=0,
\qquad D_j\widehat A^{ij}-\tfrac23\Psi^6D^iK=0.
\]

The finite compact scalar equation actually discretized is

\[
\Omega^2\Delta_h\phi-\Omega D\Omega\cdot D\phi
+\left(\tfrac34|D\Omega|_h^2-\tfrac12\Omega\Delta_h\Omega
-\tfrac18\Omega^2R[h]\right)\phi
+\tfrac18\Omega^6\widehat A^2\phi^{-7}
-\tfrac1{12}K^2\phi^5=0.
\]

Prescribing K=0 in the core and K=-3 in the outer collar defines a CTT
mean-curvature choice. It is not a coordinate height transformation of an
already known binary spacetime. The lapse/shift and evolution auxiliary
variables need a separate compatibility check after the constraint solve.

The bridge absorbs the coordinate scale into the scalar and seed:
h(x)=h_native(x/k), Psi(x)=Psi_native(x/k)/sqrt(k), and
M_cov(x)=M_native_cov(x/k)/k^3. The corresponding compact BY momentum
parameter is P_c=P/k.

## Exact native inner geometry and its limited smoothness

[Liu, Etienne and Shapiro](https://arxiv.org/html/1001.4077) use
R=r(1+r_+/(4r))^2, with r_+=m+sqrt(m^2-a^2). The slice is a wormhole with
two asymptotically flat ends; its horizon radius r_+/4 stays finite as the
spin approaches extremality. Their numerical demonstrations concern single
holes. Their suggested superposition does not supply a hyperboloidal binary
existence or convergence result.

The native conformal_choice=0 uses the QI scalar split of this Liu-coordinate
metric. With c=r_+/4, r_-=m-sqrt(m^2-a^2), and compact distance rho to a hole,
direct expansion of the native formula gives

\[
h_{ij}=\delta_{ij}+a_L\rho n_in_j+O(\rho^2),\qquad
a_L=\frac{r_-}{c^2k},\qquad
R[h]=\frac{4a_L}{\rho}+O(1).
\]

The tensor rho*n_i*n_j is Lipschitz but not differentiable at the puncture.
Changing to the determinant-one split does not remove that defect. A global
smooth spherical expansion centered between off-center punctures cannot
therefore be assumed to converge exponentially. The exact native scalar
baseline, including its bounded terms and derivatives, must be retained;
substituting only c/r loses cancellations with this curvature.

For a bounded monopole correction u=phi-phi0 in an isolated native K=0 ball,
the leading correction equation is Delta u-R[h]u/8=0. It requires

\[
u=u_0+\frac{a_Lu_0}{4}\rho+\cdots.
\]

Thus a strong zero radial derivative at a focus is generally incorrect.
More generally the homogeneous l-mode has
u_l=rho^l[A_l+a_L(2l+1)A_l*rho/4+...]. These are leading local conditions,
not a claim that all higher terms are analytic; the orbital vector terms can
generate further logarithms. Open-focus prolate coordinates admit bounded
cusps without imposing the flat-interior tau constraints. A converged
resolution study must still establish the bounded branch and its rate.

## Scalar baseline cutoff and its representation

The scalar split need not use the metric's outer cutoff. Write

\[
\phi=\phi_0+u,\qquad
\phi_0=1+F_s(\sqrt\Omega\,\psi_{\rm seed}-1).
\]

Changing only F_s leaves the physical free data h, M, K and Omega unchanged.
The exact relabeling u_new=u_old+phi0_old-phi0_new, including its first and
second derivatives, preserves the total phi, the coupled CTT equations and
the evolution export. This equivalence does not assert that a finite
spectral representation resolves both correction fields equally well.

The optional `scalar_outer_window=(.60, r0)` keeps the complete native scalar
baseline throughout the current prolate core, whose major radius is about
.539, and puts the C6 scalar transition entirely in a spherical radial
block. The metric and seed-curvature window remains (.45,.60). Both scalar
endpoints lie in the Omega=.42 plateau. The constructor also requires
F_s=1 throughout every native inner neighbourhood, preserving the prescribed
puncture singular coefficient and bounded correction class. The default
`None` resolves to the metric window and reuses its existing values and
derivatives byte for byte.

The native bridge skips isolated scalar evaluations where the metric cutoff
vanishes. For newly active scalar points in that region, the Python provider
calls the existing isolated-seed interface and reconstructs
psi_seed=sum(psi_a)-(N_holes-1)/sqrt(k), with its exact native Cartesian jets.
For the legacy compact companion profile all companion weights are already
one there; the selected native scalar sum is independent of those weights.
These previously unused auxiliary psi arrays are extended; h/M/K/Omega/W
are unchanged bitwise, and this scalar extension does not change the native
ABI. `scalar_weight`, `dscalar_weight` and
`ddscalar_weight` expose the separate scalar cutoff.

The saved diagnostic
`build-hyperboloidal/scalar-window-causal-audit/refinement01/report.json`
supports testing this representation change before changing the domain.
On the N40 core, delta=(F-1)(sqrt(Omega)*psi_seed-1) anticorrelates with the
last four radial coefficients of u at -0.8759. Relabeling reduces that tail
norm by 51%, and the last 20% by 41%, while the polar tail is unchanged.
Interpolating delta alone produces a maximum overlap normal-derivative
error .2435, compared with the represented core/shell mismatch .3608; their
correlation is -0.9469. These are a diagnosis of interpolation burden, not
independent physical-constraint validation. The finite relabeling changes
the represented off-grid total field by the interpolation error of delta;
an exact analytic relabeling would not change that field at all. A fresh
solve and independent ADM checks are still required.

`tests/test_hyperboloidal_scalar_window.py` verifies native scalar extension,
Cartesian fourth-order differences of the prescribed jets, exact
correction-shift invariance of constraints and exported fields, unchanged
free geometry, legacy array identity, single-point sampling, and endpoint
and puncture-class restrictions. No binary accuracy improvement is inferred
from these algebraic and provider tests alone.

## Orbital seed and required logarithmic vector split

The selected smaller CTT construction uses unboosted native Liu h and spin
curvature, K=0 near each puncture, plus an orbital BY tensor. This is a
valid choice of constraint free data, not an exactly Lorentz-boosted Kerr
seed. The flat BY tensor is specified with **upper** indices:

\[
B^{ij}=\frac{3}{2\rho^2}
[P_c^in^j+P_c^jn^i-(\delta^{ij}-n^in^j)(P_c\cdot n)],
\quad
M_{\rm BY}^{ij}=B^{ij}-\tfrac13h^{ij}h_{kl}B^{kl}.
\]

This convention matters. Lower-index-first trace projection yields a
different leading source. For the stated upper-index convention,

\[
D_jM_{\rm BY}^{ij}
=\frac{a_L}{4\rho^2}[-P_c^i+5n^i(P_c\cdot n)]+O(\rho^{-1}).
\]

Consequently a bounded polynomial W alone is insufficient. The explicit
local particular solution is

\[
W_0^i=\frac{3a_L}{16}
\left[n^i(P_c\cdot n)-P_c^i\log(\rho/\ell)\right].
\]

Indeed, in the flat leading operator Delta_L=Delta+(1/3)grad div,
Delta_L(P log rho)=[4P/3-2n(P.n)/3]/rho^2 and
Delta_L[n(P.n)]=[8P/3-22n(P.n)/3]/rho^2. Their stated combination cancels
the curved BY source, including its sign. The metric corrections leave
sources of order rho^-1 log rho; bounded corrections with rho log rho
behavior are allowed, so exponential convergence is not promised.

`python/hyperboloidal_puncture_log.py` supplies this field and exact first
and second Cartesian derivatives. Its legacy compact profile multiplies
W0 by a C6 radial cutoff
equal to one through .005 and zero at .012, strictly inside the .015
isolated-native ball. The default log scale is .005. Changing that scale
changes only the bounded part absorbed by the solve. No radius floor,
puncture excision, metric flattening, or analytic-reference forcing is used.

The provider exposes optional `log_window` and `log_scale` parameters, with
legacy defaults (.005,.012) and .005. The parametrix only needs its correct
near-puncture singularity; its cutoff need not be confined to the isolated
native ball. Holding the log scale fixed, a different compact cutoff is a
pure change of representation when the unknown correction and its jets
shift by Wlog_old-Wlog_new. It does not change h, M, K, the scalar seed, the
background vector, the complete physical W, or the outer boundary. The
support is required to end strictly before scri. Discrete interpolation of
that correction shift can introduce transfer error and must be monitored.

The single motivated alternative (.04,.12), with log_scale=.005, has
disjoint supports for the default binary and ends at global radius .32234.
The standalone control in
`build-hyperboloidal/vector-cutoff-split-control-01/report.json` verifies
identical inner jets, zero scri jets, and complete physical H/M invariance
to roundoff under the exact correction shift. On the sampled transitions,
cutoff-only Hessian terms fall from 6.71e5 to 2.19e4, and cutoff-only curved
vector-operator product terms from 8.31e5 to 3.50e4. This supports a bounded
representation trial, not a claim that a wider window has produced
converged data. No parameter sweep or new binary solve enters that control.

The subsequent single binary trial **did not improve physical accuracy**.
`binary-focus-cap-one-broad-01` reached a native weighted nonlinear residual
of 4.4071e-9, comparable to 4.2985e-9 for the preceding narrow-window,
`scalar_seed='sum'` run `binary-focus-cap-one-sum-01`. Their independent
validation reports remain physically unqualified. On the same 87 off-grid
points, the comparison is:

| Diagnostic | Narrow (.005,.012) | Broad (.04,.12) |
| --- | ---: | ---: |
| max absolute H | 1.11351 | 1.12500 |
| max physical momentum norm | 0.615816 | 0.686432 |
| max momentum covector component | 22.0549 | 12.0967 |
| overlap max absolute W difference | 0.004371 | 0.017720 |
| overlap normal W derivative difference | 0.127331 | 1.265098 |
| overlap max absolute Ahat difference | 0.146860 | 1.249248 |

The componentwise momentum maximum decreased, but the physical momentum
norm and vector overlap errors worsened. The broad-window validation also
added 30 probes within its active transition; over all 117 points its
maximum absolute H was 1.29188. That enlarged-set maximum must not be
compared directly with the narrow run's 87-point maximum. The scalar overlap
remained essentially unchanged (phi difference .03087 and normal derivative
difference .9176).

Thus the approximately 31-fold reduction in prescribed cutoff Hessian terms
was **not** a reduction in the error of the complete numerical field.
Continuum split equivalence does not ensure equally accurate finite-grid
representations of the correction. A larger subtraction farther from the
focus may increase the cancellation or approximation burden; this is a
possible explanation, not an isolated causal finding. The broader split is
retained as an unsuccessful, reproducible trial and is rejected as the next
fix. At that stage the next resolution study retained the previous narrow
window and the native scalar sum. This experiment did not justify further
local cutoff tuning. The subsequent patch-dependent split below removes
the local taper from the prolate core instead.

Evidence: the two runs' `independent-validation-01/report.json` and
`profiles.npz` under `build-hyperboloidal/`. The broad report explicitly
identifies its shared legacy and additional active-window point sets.

The native chi=.7 check at rho=(2e-5,1e-5,5e-6,2e-6) gives relative errors
in rho^2 div(M_BY) of (4.19e-2,2.09e-2,1.04e-2,4.18e-3). The independently
evaluated rho^2[div(M_BY)+div(L_h W0)] has relative norms
(4.89e-2,2.48e-2,1.26e-2,5.13e-3). These shrinking remainders verify the
leading cancellation; they are not a binary constraint result.

Exact boosted native graph slices require a separate singular analysis.
Their K~rho^3 and DK~rho^2 make a bounded scalar correction generate a
rho^-3 momentum source through (Psi^6-Psi_seed^6)DK. A bounded W ansatz
then fails even after the BY logarithm above. The binary driver must reject
that unqualified combination rather than silently replace the boost.

## Patch-dependent logarithmic splits and total-field interfaces

The logarithmic particular field has to reproduce the puncture singularity;
it need not have a separate compact support around each hole. Denote the
raw particular field for hole a by

\[
Z_a^i=\frac{3a_{L,a}}{16}
\left[n_a^i(P_{c,a}\cdot n_a)-P_{c,a}^i\log(\rho_a/\ell)\right].
\]

The optional `log_profile='global'` uses a single spherical taper
G(r)=1-I_z(7,7), with z clipped to [0,1] across the resolved
`scalar_outer_window`. Here I is the regularized incomplete beta function;
this polynomial transition joins the constant plateaus with six continuous
derivatives. The selected window is (.60,r0), r0=0.6402906611935943. It is
outside every puncture neighbourhood and ends before the Omega/K transition.
The compact default and the global option have the respective fixed fields

\[
W_{0,s}=W_{\rm bg}+\sum_a\eta_a(\rho_a)Z_a,
\qquad
W_{0,c}=W_{\rm bg}+G(r)\sum_a Z_a,
\]

where each eta is the original (.005,.012) local window and ell=.005.
Both include the same core-zero background defined below. The actual
prolate core ends at major radius about .539, so G=1 everywhere in that
patch. Conversely, every local eta has vanished before the spherical
shell starts at r=.4. Thus the core contains the raw analytic logarithms
without a local taper, while the shell does not have to represent their
large cancellation against a numerical correction. The other hole's raw
Z is analytic near a given puncture; it changes the bounded remainder,
not the local singular class. Both log profiles vanish identically well
before scri.

This is implemented with `core_log_profile='global'` and the shell provider
`free_data.log_profile='compact'`. It is a change of analytic representation,
not of h, M, K, Omega or the vacuum equations. On patch p write

\[
Q=(\phi,W)=B_p+q_p,\qquad
B_p=(\phi_{0,p},W_{0,p}),\qquad q_p=(u_p,w_p),
\qquad \Delta B=B_c-B_s.
\]

The two overlap boundaries must match Q, rather than the correction q.
On the outer prolate surface and inner spherical surface the implemented
residuals are, respectively,

\[
q_c-\mathcal I_{s\to c}q_s+\Delta B=0,
\qquad
q_s-\Pi_L\mathcal I_{c\to s}q_c-\Pi_L\Delta B=0.
\]

Here the first interpolation evaluates shell harmonics at core points;
the second evaluates core fields and projects them onto the shell's
retained spherical harmonics. Delta B is evaluated analytically at each
target surface before the indicated projection. These are Dirichlet
conditions on two different surfaces of an overlapping domain decomposition.
There is no separate core/shell normal-derivative matching row. Both patches
solve the same equations in the overlap, and differences of total fields
and total normal derivatives are measured independently off grid.

The offsets are fixed data, so their Jacobian-vector products are zero:

\[
\delta q_c-\mathcal I_{s\to c}\delta q_s=0,
\qquad
\delta q_s-\Pi_L\mathcal I_{c\to s}\delta q_c=0.
\]

The nonlinear operator includes the full value, gradient and Hessian of
each patch's B; its homogeneous JVP omits these fixed additions and the
affine interface offsets. The constructor checks bitwise agreement of the
two providers' physical free data at both interfaces. Samplers and exports
must use the same patch-specific B and preserve `core_log_profile` in saved
configuration. An exact split transfer uses
w_new=w_old+W0_old-W0_new, including derivatives; finite interpolation of
this shift is not automatically an accurate transferred physical solution.

The saved control and nonlinear solve are collected in
`build-hyperboloidal/core-global-log-evidence/report.json`. On the same
fixed off-grid probes, the independently differentiated physical momentum
norm fell from .387182 to .00389457, while |H| changed only from .218645
to .215314. The denser study's selector maxima were .00547213 for momentum
and .352421 for |H|; independent Cartesian ADM differentiation at those
selected locations gave .00547212 and .352421 at the finest observer step.
These are unscaled physical constraints; the plotted curves additionally
multiply by M0^2, with input total mass M0=1/3. The dense points were selected
with the elliptic operator, whose values alone are not independent
acceptance evidence. This supports removing
the core's local log taper as a causal momentum improvement. It does not
qualify the binary as a vacuum solution: the Hamiltonian defect remains
substantial near the companion transition, and a matched resolution study,
overlap checks and scri checks are still required.

## Normalized rational companion attenuation

The optional `companion_profile='rational4'` changes the constraint free
data, unlike a scalar or vector split. For distinct centers A and B let
rho_A, rho_B be their compact Cartesian distances and d their separation.
With L=(.015+.04)/2=.0275 fixed from the previous transition window, use

\[
f_A=\frac{\rho_B^4}{\rho_B^4+\lambda\rho_A^4},
\qquad \lambda=(L/d)^4,
\]

and exchange A and B for f_B. The denominator is strictly positive at
every point because the centers are distinct. Quartics are formed by
squaring squared Cartesian distances, so the weight itself has no
square-root differentiability defect at either center. The single-hole
case has f=1. Exact-center sampling of the singular native seed remains
excluded; no radius floor or finite puncture excision is introduced.

The bridge inserts f in the same locations as the compact companion
profile: the conformal-metric perturbations, raw spin curvature, orbital
BY seeds and native K. Trace removal and index conversion still use the
final h, with all differentiated weights included. The chosen unboosted
inner K remains exactly zero. The native scalar sum and fixed vector
parametrices are unchanged. The existing outer metric window (.45,.60)
still gives an exactly flat collar. No elliptic equation or source is
attenuated, and the native Liu metric is not replaced by a flat interior.
A different f therefore requires a fresh constraint solve and explicit
free-data metadata; it is not an exact correction-field transfer.

At puncture A the normalized formula gives

\[
f_A=1-\frac{L^4}{d^8}\rho_A^4+O(\rho_A^5),
\qquad f_B=\frac{\rho_A^4}{L^4}+O(\rho_A^5).
\]

Thus the retained weight's value and its first three Cartesian derivatives
at A agree exactly with the isolated value one; the suppressed weight and
its first three derivatives vanish. This preserves the prescribed leading
Liu asymptotic coefficients exactly, not merely up to an exponentially
small deficit. It does **not** make the native Lipschitz h differentiable
at the puncture, nor reproduce the isolated metric on a finite ball.
Relative to the compact isolated ball, the companion changes satisfy

\[
\delta h=O(\rho^4),\quad
\partial\delta h=O(\rho^3),\quad
\partial^2\delta h=O(\rho^2),\qquad
\delta M_{\rm spin}=O(\rho),\quad
\partial\delta M_{\rm spin}=O(1).
\]

The retained metric's own change is O(rho^5), whereas the suppressed
companion supplies the displayed O(rho^4) term. Weighting the native
spin seed O(rho^-3) gives the O(rho) change, and the weighted BY change
is O(rho^2). Differentiated trace projection and index conversion obey
the same power bounds. Consequently the additional momentum source is
O(1). Acting on Psi~1/rho, the change of the scalar conformal Laplacian
is O(rho); the seed-curvature-square term changes only at O(rho^5).
The change of Delta_L,h Wlog is O(rho^2 log rho). In particular the
previous rho^-2 BY/log cancellation and continuous bounded correction
class are preserved.

These new bounded sources allow local particular corrections beginning
at orders rho^3 in the scalar and rho^2 in the vector, with possible
resonance logarithms. This is a source-power statement: the global solve
may also change the homogeneous focus constants u0 and c0. For the
current spin seed, a weight differing at order rho^p gives a potential
extra vector source of order rho^(p-4); p=4 is the smallest even power
that makes this added source bounded without changing the current
continuous remainder class. This analysis is restricted to the unboosted
K=0 inner construction, not the unqualified boosted case above.

Near the retained focus the implementation evaluates the small complement
directly. With D= rho_B^4+lambda*rho_A^4, it uses
1-lambda*rho_A^4/D when rho_A^2<=rho_B^2 and rho_B^4/D otherwise.
These are algebraically the same rational function, including at the
branch midpoint. The complement form avoids cancellation of order-one
derivative contributions when the true derivatives scale as rho^3 and
rho^2. The floating-point value can round to one while its analytically
propagated derivatives remain nonzero. This is an evaluation choice,
not a floor or a change of free data.

The original HiSpID prescription instead uses the one-center profile
1-exp[-(rho_other/omega)^p], normally p=4; it is not exactly one at the
retained center. It weights h and K but leaves the raw conformal-curvature
sum and scalar sum unweighted. Its separate inner source-attenuation
prescription is also not used here. These differences matter when comparing
puncture regularity assumptions; the normalized rational construction is
not a claim to reproduce that entire scheme. See
[Ruchlin et al., Sec. II.3, Eqs. (22)–(26)](https://arxiv.org/html/1410.8607v3)
and the native `src/HiSpID_geometry_kernels.hpp` background assembly.

Independent controls are saved in
`build-hyperboloidal/companion-rational-control-01/`. The scratch native
bridge, frozen compact bridge, source hashes and numerical arrays are
retained. On the declared probes, h stayed positive with minimum sampled
eigenvalue 1; the normalized trace error was 1.49e-16, and a separately
assembled seed/projection agreed within 5.80e-15. The maximum change of h
was .00251135; the scalar sum, W0 and exact flat collar were unchanged.
Four-step Cartesian differences showed the expected fourth-order decrease
of the normalized divM discrepancy, .006378 to 1.55e-6. At the finest
step the first-metric-derivative error was 9.22e-10 and the Hessian checked
by differentiating dh was 4.86e-8. Direct second differences of h reached
8.03e-7 before worsening from cancellation; their finest-step error is
not evidence of continued fourth-order convergence. Shrinking-radius
probes independently support the stated delta h/derivative/source powers
and unchanged leading puncture momentum cancellation.

The production ABI3 adds an explicit profile flag while retaining the
349-value output layout. The default compact path reproduces all 41
checked ABI2 provider arrays byte for byte. The stable rational evaluation
agrees with the independent direct-rational scratch implementation within
7.24e-13 in the declared normalized maximum across fields; midpoint and
single-hole controls also pass. These are provider and differentiation
checks, not a solved-binary validation. The rational family still needs
matched-resolution independent physical constraints, overlap convergence,
and the unchanged scri/auxiliary compatibility audit before acceptance.

## The next puncture logarithm and the focus factor

The leading vector split does not leave a smoothly Cartesian remainder.
This follows already from the local diagnostic metric
h=delta+a*rho*n*n+O(rho^2), independently of a binary solve. For a constant
Cartesian vector P, the leading lower longitudinal tensor is

\[
(\mathbb L_h P)_{ij}
=a[P_i n_j+P_j n_i-n_i n_j(P\cdot n)-\delta_{ij}(P\cdot n)/3]+O(\rho),
\]
\[
\Delta_{L,h}P=\frac{8a}{3\rho}[P-n(P\cdot n)]+O(1).
\]

Consequently the fixed -(3a/16)P log(rho/ell) term in W_log generates the
additional source

\[
-\frac{a^2}{2\rho}\log(\rho/\ell)[P-n(P\cdot n)]
\]

after the leading rho^-2 source is cancelled. The algebraic native metric
and BY seed contain no logarithm that cancels this coefficient. An unknown
constant vector correction can change the nonlogarithmic rho^-1 source,
but cannot cancel the displayed logarithm.

For the flat leading operator, the family
V=rho^s[A P+B n(P.n)] has coefficient matrix

\[
\Delta_{L,\delta}V=\frac{\rho^{s-2}}3
\left\{[(3s^2+4s)A+(s+8)B]P
 +[s(s-2)A+(4s^2+3s-22)B]n(P\cdot n)\right\}.
\]

Inverting this matrix at s=1 gives the required next particular term

\[
W_1=\frac{3a^2}{32}\rho\log(\rho/\ell)[P+n(P\cdot n)],
\]
\[
\Delta_{L,\delta}W_1
=\frac{a^2}{2\rho}\log(\rho/\ell)[P-n(P\cdot n)]
+\frac{11a^2}{32\rho}[P+n(P\cdot n)].
\]

Additional rho terms cancel the remaining nonlogarithmic source. In
particular, the bounded physical remainder contains a Cartesian m=2 part
of order rho log rho. **W1 is diagnostic only and is not added to the free
data provider**: introducing it would also require a new cutoff and the
rest of its compatible local expansion.

The current full solid-axis factor behaves as q^|m|~rho^|m| sin^|m|(theta)
at either focus. Representing the m=2 term above therefore requires its
meridional coefficient to behave as log(rho)/rho. This is a coefficient
regularity and conditioning problem; it is **not** a proof that the union
of smooth finite-dimensional spaces cannot converge in a weaker weighted
or H1 norm. Each finite truncation imposes excess focus vanishing, and
large coefficients may be needed to approximate the true bounded field.

A proposed minimal representation change is to retain the ordinary-axis
order while reducing only the focus power:

\[
B_m=\frac{q^{|m|}}{(D/D_0)^{\max(|m|-1,0)}},\qquad
D=\rho_+\rho_-=b^2(\xi^2-\eta^2).
\]

Away from the foci D is smooth and positive, so ordinary-axis regularity
remains order |m|. At either focus D~rho, hence B_m~rho sin^|m|(theta) for
|m|>=1. Focus cap **one** permits the required rho log rho field with only
logarithmic meridional coefficients; cap two still leaves an inverse-radius
coefficient in m=2. At exponent s=0 the flat leading operator has only the
constant Cartesian-vector homogeneous branch in this sector. The
direction-dependent order-zero part has already been fixed by the leading
rho^-2 source and extracted in W_log. No additional arbitrary order-zero
m>=1 remainder is justified by this analysis.

The same cap-one basis can represent the previously allowed smooth scalar
fields by multiplying their meridional coefficients by
(D/D0)^(|m|-1). It enlarges the bounded scalar trial space; the scalar PDE
must enforce any additional focus zeros required by its local expansion.
This proposal changes neither the continuum equations nor the free data.
It still needs manufactured rho log rho convergence tests, ordinary-axis
controls, and bounded inverse/Jacobian tests before a binary rerun can be
interpreted. It is not established as the sole cause or cure of the failed
Newton direction.

`tests/test_hyperboloidal_puncture_remainder.py` independently checks the
logarithmic coefficient using exact metric jets of delta+a*x_i*x_j/rho and
two log scales, checks the sign and coefficient of Delta_L,delta W1 by
Cartesian differentiation, and verifies the full/cap-one coefficient
scalings. The three checks run without native data, a grid, or a binary
solve. No operator, provider or main-grid change enters this test.

## Unknown-dependent first puncture completion and the remaining source

Let c0 be the unknown Cartesian constant limit of the bounded vector
correction at one focus. The s=1 flat indicial matrix in the P,n(P.n)
sector is [[7/3,3],[-1/3,-5]]. Therefore the homogeneous local expansion is

\[
W_{\rm hom}=c_0-\frac{a_L}{2}\rho[c_0+n(n\cdot c_0)]+\cdots.
\]

The second term cancels the entire inverse-radius source generated by the
first. An analytic leading-metric control gives
max|rho Delta_L,h W_hom|=(5.28e-3,5.29e-4,5.29e-5) at
rho=(1e-3,1e-4,1e-5), with a_L=2.3 and c0=(.2,-.3,.1); the unscaled
remainder stays bounded. A valid solver enrichment would depend on the
unknown focus limits (six real amplitudes for two punctures), including
their derivatives in the Jacobian. Freezing c0 from an earlier solution
would only define a diagnostic relabeling, not this homogeneous completion.

This explains a remaining prolate corner issue that focus cap one does
not remove. Although rho is a smooth prolate coordinate combination,
rho*n_x^2=(x-x_focus)^2/rho has the local form (t-s)^2/(t+s). Its m=0
coefficient is not smooth at the focus corner. The transverse components
also contain m=1 directional coefficients. Cap one improves the m=2
vanishing power without regularizing all of these meridional corner
coefficients. This establishes an algebraic-regularity obstruction to an
assumption of exponential convergence, not a proof that the current
sequence cannot converge.

The homogeneous term and W1 are not the complete first-order expansion.
Expanding the actual unboosted Liu/QI metric gives

\[
h=\delta+a_L\rho\,nn+\rho^2[b\,nn+d(s\mathbin\times n)(s\mathbin\times n)]
+O(\rho^3),\quad
b=-\frac{r_-(2c-r_-)}{c^4k^2},\quad
d=\frac{a_{\rm Kerr}^2}{c^4k^2},\quad c=r_+/4,
\]

where s is the unit spin axis. The second-order metric terms themselves
are Cartesian quadratics. Their coupling to the singular upper-first BY
seed contributes S2(n)/rho. With mu=s.n, p=P.n and p_s=P.s,

\[
S_2=\frac b2(P+5np)+d\left[5(1-\mu^2)P+np+
\frac{\mu p}{2}s+\frac{3\mu p_s}{2}n-3p_s s\right].
\]

After Wlog and the displayed W1, the leading radial metric also leaves
a_L^2(-3P+21np)/(32 rho). These are nonlogarithmic fixed sources with
Cartesian component ell=0,2; they require additional O(rho) particular
terms. They are not removed by changing c0. The pure leading-metric piece
alone is cancelled by (9a_L^2/64)rho[-P+n(P.n)]. The remaining spin-axis
source requires the corresponding even-angular flat vector inversion;
no claim of a complete regularized remainder is made here.

For the present native parameters, b=-17029.85 and d=51104.45. The maximum
norm of rho times the residual after Wlog+W1 tends to about 7.02e4,
whereas retaining only the leading radial metric gives about 1.28e3.
The explicit combined coefficient agrees with the four-radius native
extrapolation to 4.8e-5 relative. Including the quadratic metric reduces
the native-minus-model scaled residual by approximately two on each
radius halving. Thus omitting h2/BY terms is material. The control is saved
in `build-hyperboloidal/puncture-completion-control-03/`, reproducible with
`validation/hyperboloidal/audit_puncture_completion.py`; four independent
analytic-jet/source tests pass. Neither the local control nor its
extrapolation is a binary-constraint qualification.

A separate saved-state relabeling control used the measured c0_y about
plus/minus 86.33 and the existing C6 window (.005,.012). It **worsened** the
representation: the 1368-record momentum selector maximum rose from
.3761 to 8.7726, and the Wy last-four radial/polar tails increased by
factors 1.975/3.956. The selector also worsened inside rho<.005, so its
failure cannot be localized exclusively to the taper. Exact six-amplitude
focus feedback changed the result negligibly. These new-state maxima use
the elliptic selector, not a new independent ADM observer. The artifact is
`build-hyperboloidal/vector-completion-causal-audit/narrow01/report.json`.

Consequently a narrow-cutoff rank-six enrichment is not justified as the
next binary solve merely by its correct local cancellation. A complete
local expansion and a manufactured interpolation/derivative control using
the actual basis and localization must first show an improvement. If that
fails, puncture-centred local patches can represent rho/angular expansions
directly while preserving the same curved bulk equations and free data;
that is a domain-representation change, not a reason to flatten the native
geometry or silently prescribe a previously measured focus value.

## Constrained rational low modes and the native coordinate map

The classic TwoPunctures map uses a=(A_code+1)/2, t=a^2 and
eta=-2B/(1+B^2). Near a focus, rho is comparable to
a^2+(1-|B|)^2. This raises the coordinate differentiability of rho*Y2,
but does not make it analytic: a representative term remains
(a^2-deltaB^2)^2/(a^2+deltaB^2). Moreover an unconstrained polynomial in
a,B loses the current guarantee of ordinary-axis regularity. A factored
smooth coefficient must be even under a -> -a across the inner axis and
invariant under B -> 1/B across an outer axis. Expanding in t and eta
enforces those symmetries but recovers the present function space. The
modern native HiSpID factored solver already uses such t/eta-derived
coordinates. Therefore a raw-AB map is not a justified drop-in cure.

An alternative representation uses the existing smooth computational
coordinates and D=rho_plus*rho_minus/b^2=xi^2-eta^2. In addition to the
existing cap-one factors for |m|>=2, the candidate factors are

\[
m=0:\ P_0/D,\qquad |m|=1:\ qP_m/D,
\qquad q=\sqrt{t}\sqrt{1-\eta^2}.
\]

At a focus (t=0,eta=sigma, sigma=+/-1), D_t=4 and D_eta=-2sigma.
For m=0 impose P=0 and J=D_eta P_t-D_t P_eta=0. Taylor expansion then
gives P=c0 D+O(rho^2), hence a unique bounded limit c0 and an O(rho)
remainder. For |m|=1 impose P=0; q/D is direction dependent but bounded,
so qP/D=O(rho) tends to zero. These conditions are necessary for the
stated continuous bounded branch when the numerator is smooth. They do
not fix c0, impose a zero radial derivative, or prescribe spherical
symmetry. There are four real constraints on m0 and two on each real
m=+1,-1 mode for two foci, per scalar/Cartesian field. A tau formulation
must replace exactly that many equation rows; a reduced-basis formulation
must remove the corresponding unknown dimensions.

Ordinary-axis regularity is preserved exactly by this rational basis.
Away from the foci the distances, t, eta and D are smooth Cartesian
functions, D is positive, and q^|m| times its Fourier factor is a smooth
multiple of (y+iz)^|m|. Dividing by D changes none of that axis parity.
For rhoY2 the new m0 and m1 numerators contain quadratic or linear
Cartesian-focus factors instead of direction-dependent corner limits.
Remaining logarithms and higher angular first-order terms need not have
analytic numerators, so exponential convergence of the complete binary
does not follow. Applying the same continuous bounded class to scalar u
admits its required u0+(a_L u0/4)rho term; the scalar constraint equation
must still enforce that coefficient and any other asymptotic restrictions.

The independent control in `build-hyperboloidal/new-coordinate-control/`
uses a frozen legacy grid with the production new-basis flag disabled. It
assembles quotient jets and low-degree constraint lifts separately, with
the same stretch (.2,2), no artificial cutoffs and both punctures present.
At N40x52 the maximum rho-weighted flat-vector-operator error on 24
directions at rho=.0083, near the largest observed binary momentum defect,
is:

| Manufactured vector | Legacy | Constrained rational |
| --- | ---: | ---: |
| constant plus rho[c+n(n.c)] | .0216885 | 1.8816e-5 |
| constant plus rho log(rho/.005)[c+n(n.c)] | .105875 | .0032695 |
| smooth Cartesian polynomial | 5.40e-9 | 7.37e-5 |

For the first cusp, the exact-axis Hessian error drops .1284 -> 1.04e-6,
and the near-focus rho-weighted operator error drops 2.560 -> .001594.
The logarithmic field retains a large very-near-focus error. N20x28 is
worse with the new basis, while the nonlogarithmic rational errors shrink
rapidly at N32x44 and N40x52. Smooth-field accuracy regresses despite exact
axis regularity: the numerator must approximate smooth D-dependent
factors, and division amplifies its interpolation error near a focus.
This is positive evidence for the targeted cusp at the chosen resolution,
not a universal accuracy improvement or a vacuum-binary validation.
`report-with-horizon.json` and `profiles-with-horizon.npz` retain all
regions, resolutions, raw focus defects and source hashes.

Small normalized tau residuals do not by themselves enforce the branch.
A raw m0 value defect e0 produces W approximately e0*b/(2rho), with a
maximum Cartesian Hessian of order |e0|b/rho^3. At rho=.0083 the factors
are about 12.19 and 3.54e5 respectively; e0=1e-8 can thus inject a .00354
conformal-Hessian error there. For the raw physical-coordinate wedge J,
the mismatch between the two limiting directions is |J|/8. These are
conformal-variable estimates, not direct physical-ADM constraint bounds.
Actual manufactured value defects are about 1e-17 and limiting-direction
defects about 1e-13, so its remaining errors are not explained by the tau
floor. Each binary result must report raw value and direction defects,
their contribution at its actual error locations, and independent ADM
constraints rather than accept only a scaled nonlinear stopping norm.

If structural enforcement is needed, an exact constrained polynomial
parameterization exists in s in [0,1], z in [-1,1]. With
kappa=4t_s(0)/eta_z(1), choose

\[
P_0=(1-z^2)H(z)+s[\kappa H(z)+(1-z^2)J(z)]+s^2Q(s,z).
\]

For an NxM polynomial space take degree(H),degree(J)<=M-3 and
degree_s(Q)<=N-3, degree_z(Q)<=M-1; the dimension is NM-4.
For |m|=1 use P=(1-z^2)H(z)+sQ(s,z), of dimension NM-2.
A projection into these spaces with unchanged NM unknowns creates null
directions unless dimensions or tau rows are handled consistently. A
postsolve projection is also a change of represented data: its field
perturbation and complete residual must be rechecked, and the constrained
coefficients must be the ones archived and exported. The bounded first
trial uses explicit tau rows; no strong projection is silently applied.

## Why positive row rescaling alone did not repair the direction

The saved bounded comparison is
`build-hyperboloidal/binary-focused-01-geometric-weight-audit/report.json`,
against `build-hyperboloidal/binary-focused-01-step-audit/report.json`.
It changed only the core equation weights to rho_plus*rho_minus, retaining
the outer-core tau weight one and the shell weights. The minimum core
weight rose from 2.44e-16 to 2.32e-5. The inexact linear solve reached its
requested forcing (relative residual .0362 versus .0418) in 51 iterations.
Nevertheless, max|delta W| remained 1.12e6, max|delta Ahat| remained 2.02e8,
and the largest coefficient remained 5.39e12; the original weighted solve
gave 1.12e6, 2.01e8 and 5.37e12 respectively. The largest physical increments
were in the outer core/overlap, not at the closest puncture point.

A positive invertible left row scaling does not change an exactly solved
Newton equation J*delta=-F. It can change conditioning, the inexact stopping
norm and the computed approximate direction, but it cannot change the
underlying trial-space focus behavior. The saved experiment rules out
puncture underweighting alone as a sufficient explanation or remedy. It
does not identify the representation as the unique cause: meridional
resolution, the discrete vector inverse, overlap coupling and a coupled
non-CMC near-kernel remain separate checks. Tiny accepted step fractions
are not evidence of useful nonlinear convergence.

## Vector boundary representative in a curved core

The reference vector W_ref=v_ref(r)x has v_ref=v_core=199.8405270279532 in
the entire inner plateau and v_ref=0 in the CMC collar. A Euclidean dilation
C*x is a flat conformal Killing vector, so it contributes no flat
longitudinal tensor. It is generally **not** a conformal Killing vector of
the superposed Liu metric. Consequently the reference representative used
in the flat Schwarzschild solve is not physically neutral when carried into
the curved core. Direct native evaluation finds a nonzero longitudinal
tensor and momentum source there.

The explicit optional choice `background_vector='core-zero'` instead uses

\[
W=W_{\log}+W_{\rm bg}+w,\qquad
W_{\rm bg}=[v_{\rm ref}(r)-v_{\rm core}]x,\qquad
w|_{\mathscr I^+}=0.
\]

The existing choice is retained as `background_vector='none'`; saved
archives must record the option. Since h is exactly flat for r>=.60 and
r0=0.6402906611935943, W_bg is identically zero wherever h is curved, and
L_h W_bg equals the original reference Ahat everywhere outside that region.
For the Schwarzschild data h=delta everywhere, the physical metric and
extrinsic curvature are exactly unchanged. For the curved binary this
changes the global vector Dirichlet data to W|scri=-v_core*x and can change
the physical TT content. It is an intentional free-data choice, not a gauge
equivalence of the curved solution or a numerical cure proved in advance.

There is no requirement that the CTT vector itself vanish at scri. This
finite flat-collar conformal Killing value has zero longitudinal tensor
there and does not add a leading shear or scalar-boundary source. Dirichlet
data of this form are admissible for the elliptic vector operator; global
solvability of the coupled nonlinear puncture problem still needs to be
established numerically. This conclusion depends on the exactly flat collar
and compact curved-metric support stated above.

`python/hyperboloidal_vector_background.py` evaluates no reference profile
in the core: its value and first two derivatives are exactly zero there.
In the CMC collar its jets are exactly (-v_core*x, -v_core*I, 0). In the
transition, v_ref'=3q/(4r) and v_ref''=3(dq/r-q/r^2)/4 supply analytic jets.
Tests compare the full flat longitudinal tensor and its divergence with
the reference q/dq, verify Cartesian derivative refinement, and verify
zero longitudinal contribution on the native curved core. No residual
reference subtraction or prescribed solution correction is introduced.

## Outer collar and angular regularity

The present free data are exactly flat in an outer collar, with K=-3 and
Omega=(1-r^2)/2. The seed cutoff ends before the Omega/K transition. For
finite smooth Ahat at scri, the scalar equation linearized about phi=1 has
indicial polynomial (s-3)(s+1). The singular branch behaves as Omega^-1;
the regular branch is phi=1+Omega^3 w. Its exact equation is

\[
\Omega\Delta w+5\nabla\Omega\cdot\nabla w-15w
-\tfrac{15}{2}\Omega^2w^2-\tfrac{15}{2}\Omega^5w^3
-\tfrac{15}{4}\Omega^8w^4-\tfrac34\Omega^{11}w^5
+\frac{\Omega^2\widehat A^2}{8(1+\Omega^3w)^7}=0.
\]

Its endpoint condition is w_r+3w=0. The angular Laplacian remains in the
equation and w at scri can depend on angle. No spherical average or imposed
constant mass aspect is appropriate for the binary. At the linear resonance
s=3 there is no forcing: Ahat enters the original scalar equation only at
Omega^6 and phi=1 solves the zero-Ahat collar exactly. This explains why the
selected collar admits the regular chart; it is not a license to retain the
same chart after introducing arbitrary curved outer free data.

[Andersson and Chrusciel](https://arxiv.org/abs/gr-qc/9304019) show that generic
hyperboloidal constraint data can contain logarithms at null infinity.
[Schinkel, Ansorg and Macedo](https://arxiv.org/abs/1301.6984) use asymptotically
constant mean curvature K=K0+O(s^4) for a single perturbed Kerr construction
with an excised inner horizon. Neither result establishes smoothness or
existence for this non-CMC puncture binary. The chosen exactly flat,
constant-K collar is a restricted free-data family that avoids introducing
the corresponding leading boundary forcing. It may affect the initial
radiative content and must be assessed by an evolution; constraint
satisfaction alone does not certify a low-junk quasi-circular state.

For this collar, phi|scri=1, its first two normal derivatives vanish, and
the conformal tracefree evolution field is O(Omega^2). The round boundary is
umbilic and meets the leading shear compatibility. The existing production
tensor-pole, clock, and auxiliary-D audits must still evaluate the actual
angular data and reconstructed derivatives. This is not a general proof of
every higher-order no-log condition in a nonspherical development.

## Independent physical validation and export

`python/hyperboloidal_curved_verify.py` samples only physical gamma_ij and
K_ij at a 61-point Cartesian fourth-order stencil. It constructs physical
Christoffels and Ricci curvature and evaluates
H=R+K^2-K_ij K^ij and M_i=D_j K^j_i-D_i K. It does not call the elliptic
residual or assume conformal flatness. Tests cover analytic curved curvature,
a nondiagonal flat-coordinate pullback with covariantly constant K, and
native isolated Liu data. For native data, halving Cartesian h from 4e-4
to 2e-4 to 1e-4 reduces both observed H and M errors by approximately 16.
At h=5e-5 the illustrative maximum H is 9.49e-9 and physical |M| is 1.04e-8;
these are observer/roundoff limits for those three points, not global bounds.

Because det(h) is not one, the evolution conversion must use

\[
\widetilde\gamma_{ij}=h_{ij}/(\det h)^{1/3},\quad
\bar\chi=\phi^{-4}(\det h)^{-1/3},\quad
\bar A_{ij}=\Omega^2\phi^{-6}(\det h)^{-1/3}\widehat A_{ij}.
\]

Recompute the contracted conformal connection from the normalized metric.
Positive phi and positive-definite h, independent off-grid constraints,
interface continuity, puncture asymptotics, angular scri tensor regularity,
and finite production RHS are separate gates. Seed masses, PN momenta and
coordinate separation are input estimates; horizon masses/spins, orbital
eccentricity and junk radiation need measurement and later calibration.

## Optional smooth overlap export and its limits

At finite resolution the two independently represented total fields need
not agree exactly inside the overlap. Selecting the core for r<.46 and the
shell for r>=.46 therefore creates finite jumps in the exported metric and
extrinsic curvature. Accurate explicit-patch constraints do not bound the
Cartesian finite differences that cross this selection surface. The saved
`build-hyperboloidal/export-continuity-audit/wide01/report.json` demonstrates
the defect: on the same crossing stencils the hard-switch Hamiltonian
grows approximately as the inverse square of observer spacing and momentum
as its inverse. This is an export discontinuity, not evidence for a
continuum puncture instability or a timestep restriction.

The optional `sampling.blend_radii=(a,b)`, currently (.41,.49), instead
defines a partition of unity for the **total** fields Q=(phi,W):

\[
Q_b=Q_c+s(r)(Q_s-Q_c),\qquad
s(r)=I_z(7,7),\qquad z=(r-a)/(b-a).
\]

Use s=0 for r<=a and s=1 for r>=b. The band lies strictly within both
patches and within their regular scalar chart. For Delta Q=Q_s-Q_c the
Cartesian jets used by the sampler are

\[
\partial_iQ_b=\partial_iQ_c+s\,\partial_i\Delta Q
 +(\partial_i s)\Delta Q,
\]
\[
\partial_i\partial_jQ_b=\partial_i\partial_jQ_c
 +s\,\partial_i\partial_j\Delta Q
 +(\partial_i s)\partial_j\Delta Q
 +(\partial_j s)\partial_i\Delta Q
 +(\partial_i\partial_j s)\Delta Q.
\]

Inside the band, with n=x/r and d=b-a,

\[
s_r=\frac{12012}{d}z^6(1-z)^6,\qquad
s_{rr}=\frac{72072}{d^2}z^5(1-z)^5(1-2z),
\]
\[
\partial_i s=s_r n_i,\qquad
\partial_i\partial_j s=s_{rr}n_in_j
 +\frac{s_r}{r}(\delta_{ij}-n_in_j).
\]

The shared h, M, K and Omega remain unchanged. The tracefree curvature is
reconstructed from the blended total W, rather than blended independently:

\[
\widehat A_b^{ij}=(1-s)\widehat A_c^{ij}+s\widehat A_s^{ij}
 +(D^is)\Delta W^j+(D^js)\Delta W^i
 -\tfrac23h^{ij}(D_ks)\Delta W^k.
\]

This preserves tracefreeness with respect to h. Convex blending also
preserves positivity of phi when both patch values are positive. The raw
diagnostics `u`, `raw_scalar` and `W_correction` use the same product-rule
blend. Equivalently they subtract the blended analytic baseline
B_b=(1-s)B_c+sB_s from Q_b. They match the explicit patch diagnostics at
both endpoints; these raw corrections are representation-dependent and
are not independent physical observables. Blending the raw corrections
and adding just one patch's baseline would be incorrect when the global
and compact logarithmic splits differ.

This operation is **not a constraint projection**. For example,
Delta_h phi_b includes 2 Ds dot D(Delta phi)+(Delta_h s)Delta phi beyond
the weighted patch Laplacians. The divergence of the extra longitudinal
tensor likewise changes the momentum residual. The present band has
K=0 and DK=0, so the momentum equation is linear in W there, but its
commutator with multiplication by s is still nonzero. The Hamiltonian
also contains nonlinear phi and Ahat terms. Errors can be amplified by
Delta Q/d^2 and D(Delta Q)/d; reducing the band width does not necessarily
improve accuracy. For a fixed band, convergence of the patch fields and
their derivatives implies convergence of the blended field, but a smooth
weight alone proves neither constraint satisfaction nor a convergence rate.

`validation/hyperboloidal/prepare_binary_export.py` writes a new archive
with the explicit sampling configuration and an export receipt. All solved
numerical arrays remain bit-identical; the represented exported field
changes. Its status is therefore prepared, not physically qualified.
Explicit `patch='core'` or `'shell'` sampling deliberately bypasses the
blend for overlap diagnostics. Qualification of the exported data must use
the automatic path. The updated stratified scanner adds automatic records
at every distinct sampled position and requires independent ADM checks
at its automatic H and momentum extrema, separately from explicit-patch
extrema.

The C6 weight removes the new endpoint discontinuities provided each branch
is smooth there: phi/W are then C6 across a and b, gamma is C6 and K_ij is
at least C5 there. This is **not a global C6 or C2 guarantee**. Internal
spherical-shell joins enforce values and first radial derivatives, not
Hessians. In particular r=.45 lies inside the blend. A finite Hessian
mismatch there is inherited by the blend, and finite solver tolerances
also leave small lower-jet mismatches. The local ADM scan deliberately
keeps smooth-probe stencils away from shell joins; it cannot replace
one-sided limits and stencils that deliberately cross each join. Ordinary
axis limits and near-axis extrema also need separate coverage.

The coarse-state scratch controls in `export-continuity-audit/full-wide01`,
`nearaxis01` and `shell-join01` check the automatic field, both blend
endpoints, selected interior extrema and the .45 shell join. They show
bounded crossing constraints where the hard switch diverged. The enlarged
near-axis scan found a momentum maximum missed by the initial direction
set; hence a small generic point set is not a global band bound. At the
.45 join the measured lower-jet defects are small and Hessian defects
finite, which supports a bounded export test but does not establish exact
C2 matching or global evolution accuracy.

The final fine automatic export has a separate bounded all-join audit in
`build-hyperboloidal/all-shell-joins-audit/fine01/`, reproduced by its parent
`audit.py`. It uses all eight interior shell joins, six Cartesian axes and
six generic directions, and four crossing Cartesian ADM spacings from
2e-4 to 2.5e-5. The .45 constraints stay near |H|=1.058e-4 and
|M|=6.04452e-4; the outer joins have sampled |M| below 9.924e-8.
At outer joins the finest H observations are limited by cancellation and
small finite jet defects, reaching 3.70e-7; they do not exhibit uniform
fourth-order observer convergence and the smallest step is not universally
the most accurate. All values here are unscaled physical constraints.

The same audit measures radial one-sided limits at eps=1e-8,1e-10,1e-12,
subtracting the trapezoidal smooth drift from values and gradients. At the
smallest epsilon, the maxima across these directions are 9.17e-16 and
5.70e-12 for phi/grad(phi), and 6.10e-13 and 4.59e-11 for W/grad(W).
The raw Hessian differences remain finite: up to 6.14e-7 for phi at
r=.730218 and 4.14e-6 for W at r=.83. One-sided operator selectors have
H jumps below 2.96e-8 and momentum-covector jumps below 3.02e-11.
These selectors characterize represented limits only; independent
constraint evidence comes from the crossing ADM observer. The finite
sample supports use of this export for bounded diagnostics, not exact C2
continuity, a uniform bound, or qualification for evolution.

An additional near-axis test prevents a stronger convergence claim. The
matched 2,394-point study in
`build-hyperboloidal/pu-refinement-export-audit/coarse-axis01/` and
`fine-axis01/` finds maximum physical momentum norms .0219691 and .0144586,
confirmed independently with four Cartesian FD steps. Their locations
move from r=.423, polar angle .02 to r=.43, angle .01 from the prolate
axis. The reduction is only 1.52-fold while the layer narrows. Broad
direction scans and the earlier fixed probes missed these larger extrema.
At the fine peak, `fine-axis-branches01/report.json` gives .0145596 for
the explicit core, 1.97e-6 for the shell, and .0144586 for the actual blend.
Thus the dominant defect is inherited from the prolate core there; it is
not created primarily by the partition-of-unity commutator.

The ordinary-axis factors remain formally regular away from the foci,
where D is positive. Their algebraic regularity does not exclude a narrow
finite-resolution endpoint layer. The evidence supports a prolate
ordinary-axis truncation/closure problem, but does not uniquely identify
one basis factor, mapping, derivative evaluation or preconditioner as its
cause. The smallest justified next numerical investigation is an
axis-aware endpoint/meridional resolution control on the represented
fields and complete operator, with exact-axis and shrinking-angle tests.
It does not justify changing the continuum gauge or adding evolution
dissipation to hide an initial-data residual. No complete binary or
automatic-export convergence qualification follows from the current pair.

## What the current construction does and does not establish

The selected family retains the native curved Liu wormhole conformal
geometry and spin seed near each puncture, uses a curved trace-projected
orbital BY seed, and solves the original vacuum CTT equations without
inner PDE attenuation. Rational companion weights preserve the specified
leading puncture asymptotics but do not reproduce an isolated Kerr metric
throughout a finite ball. The result is a declared curved CTT binary
construction, not an exactly boosted HiSpID binary or a spinning trumpet.
All configured nonspherical modes remain; neither the elliptic solve nor
the physical observers replace the binary by a spherical average.

Its prescribed K/Omega profiles implement the requested central and
hyperboloidal outer slicing conditions as constraint free data. The
determinant-normalized evolution variables, puncture-centered precollapsed
lapse and native outer shift then match the existing evolution conventions.
These conditions do not construct a known binary height transformation,
establish a stationary lapse/shift, or prove regularity for a subsequent
nonspherical spacetime development. In particular, exact null/shear and
Robin algebra at scri does not replace evaluation of the full production
tensor-pole, clock and auxiliary-D closure on the final exported archive.

The saved rational-family coarse/fine pair uses the same free data and
improves independent constraints on the shared original probes and overlap
differences. Those gains do not establish uniform convergence: the narrow
ordinary-axis layer above gives a substantially worse and more slowly
decreasing momentum maximum. The coordinated increase of radial and
angular resolution also does not determine a unique asymptotic order.
Their old hard-switch checks are not automatically
constraints of the new blended export. That export needs its own matched
band/axis/join study and production-grid transfer audit. Horizon mass/spin
convergence, orbital eccentricity, initial radiation content and a resolved
short evolution remain separate requirements for claiming a quasi-circular
binary evolution dataset.

## Interpreting the outer scalar coefficient and Hawking mass

The Schwarzschild reference has zero CMC radial integration constant. Its
special relation 8w=M must not be applied to arbitrary solved outer data.
For a spherically symmetric flat conformal CMC collar, write
q=Ahat_nn=2C/r^3 and R=Psi^2 r. Then the physical radial tracefree curvature
is 2C/R^3, so K=-3 gives tr_surface K=-2-2C/R^3. The sphere Hawking mass is

\[
m_H=\frac R2\left[1+R^2(1+C/R^3)^2-(dR/d\ell)^2\right].
\]

Thus vacuum CMC Schwarzschild data satisfy
(dR/dell)^2=1+R^2+2(C-M)/R+C^2/R^4. Expanding
phi=1+Omega^3 w at scri yields **M=8w+C=8w+q_scri/2**. A large w can be
cancelled by the radial extrinsic-curvature coefficient; it is not by itself
evidence for a large physical mass.

For general angular data, `python/hyperboloidal_hawking.py` integrates the
actual coordinate-sphere geometry. Set n_i=x_i/r, sigma^2=gamma^ij n_i n_j,
s_i=n_i/sigma, s^i=gamma^ij s_j, and q^ij=gamma^ij-s^i s^j. Then

\[
dA=r^2\sqrt{\det\gamma}\,\sigma\,d\omega,\qquad
H=\frac{q^{ij}}{\sigma}\left[\frac{\delta_{ij}-n_in_j}{r}
-\Gamma^k{}_{ij}n_k\right],\qquad T=q^{ij}K_{ij},
\]
\[
\theta_+=H-T,\quad\theta_-=-H-T,\quad
m_H=\sqrt{A/(16\pi)}\left[1+\frac1{16\pi}\int(T^2-H^2)dA\right].
\]

The metric and extrinsic curvature need not be spherical. In the stated
exactly flat K=-3 collar, the limiting mass is the solid-angle average
of 8w+Ahat_nn/2. The finite-radius integral and angular quadrature refinement
are evaluated separately by `validation/hyperboloidal/diagnose_hawking_mass.py`.
Tests recover M=1/3 for the native reference across core, transition and
CMC regions, recover a nonzero-C CMC Schwarzschild example, and distinguish
a physical ellipsoid in flat space from a round sphere. The numerical
diagnostic does not certify the global constraints or binary calibration.

## Radial interpolation pollution and component-specific puncture spaces

The later causal audit sharpens the preceding description of an
ordinary-axis layer. In the frozen fine state, the physical momentum norm
on the examined native radial/polar rows is at most 5.04e-12. Keeping the
radial rows and moving to polar midpoints or the exact ordinary axis gives
at most 8.10e-7. Moving instead to radial midpoints gives .014925 on native
polar rows and .019614 on polar midpoints. Native and off-grid derivative
paths agree to about 8e-15 in momentum components at the same collocation
points; an independently differentiated Chebyshev representation agrees
within 1.06e-12. Increasing the azimuthal quadrature leaves retained rows
unchanged to roundoff. These controls identify radial between-row
representation error near the axis, rather than a missing elementary
axis-parity condition, a Fourier normalization error or an inconsistent
off-grid derivative routine. The audit is saved in
`build-hyperboloidal/axis-collocation-causal-audit/fine01/`.

The known first-order vector cusp provides a concrete mechanism. For
the positive focus, consider

\[
f=\frac{(x-b)y}{\rho_+}=\rho_+ n_xn_y,\qquad W=(f,0,0),
\qquad \rho_+=b(\xi-\eta),\qquad \xi=\frac{1+t}{1-t}.
\]

With q=sqrt(t)*sqrt(1-eta^2), the old real m=1 mode has the coefficient

\[
P_{\rm old}=\frac{\sqrt2 b(\xi\eta-1)}{(1-t)(\xi-\eta)}.
\]

Near that focus the denominator is proportional to t+(1-eta), so P_old
has a directional corner although f is bounded and vanishes linearly.
Global radial interpolation of this coefficient can contaminate an
ordinary-axis region far from the focus. The alternative qP/D mode, with
D=xi^2-eta^2, represents the same physical f using

\[
P_{\rm new}=D P_{\rm old}
 =\frac{\sqrt2 b(\xi\eta-1)(\xi+\eta)}{1-t},
\]

which is analytic in t and eta on this finite domain and has the required
zero numerator at both foci. The smooth computational maps preserve its
analyticity. The Fourier axis factor is unchanged; the correction removes
a puncture coefficient corner, not the physical ordinary-axis power.

The independent manufactured control in
`build-hyperboloidal/axis-manufactured-audit/cusp01/` uses exact Cartesian
product/quotient derivatives for the complete flat vector operator
Delta_L W=Delta W+grad(div W)/3. It imposes the two m=1 numerator conditions
with a separately constructed low-degree lift. On common fixed-radius
and shrinking-angle probes, maximum operator errors are:

| Radial/polar points | Original coefficient | Constrained numerator |
| --- | ---: | ---: |
| 40/52 | .08706 | 1.03e-7 |
| 40/72 | .10747 | 1.03e-7 |
| 56/72 | .06672 | 9.21e-12 |

The radial/polar-midpoint control shows the same contrast. Polar refinement
alone does not remove this radial corner error. The permanent test
`tests/test_hyperboloidal_axis_cusp.py` extends the oracle to both signed
m=1 sectors and all Cartesian vector components, with independent focus
lifting and shared off-grid midpoint probes. These are representation
controls, not a nonlinear binary qualification. Higher puncture logarithms
can still limit convergence after this particular denominator is removed.

Applying the constrained low-mode space to **all four fields** improved
the binary momentum strongly but introduced a Hamiltonian regression.
That failure is retained in `build-hyperboloidal/axis-fix/`, including both
corrected all-field resolutions and their independent observer reports.
At the coarse Hamiltonian peak x=.19403727084, inside the positive puncture
by .0083 along the inter-puncture axis, frozen scalar/vector substitutions
give the following unscaled H:

| Scalar jets | Vector jets | H |
| --- | --- | ---: |
| Original | Original | -.00065352 |
| Original | All-field correction | +.00024934 |
| All-field correction | Original | -.01688508 |
| All-field correction | All-field correction | -.01598223 |

The prescribed free data are identical. The correction Laplacian changes
H by -.0162665, dominated by the scalar m=0 part; the new vector source
actually improves H at this point by about .000903. Scalar u changes by
only 2.59e-6 while both m=0 transverse Hessians increase from 350.468 to
355.878. Raw focus conditions are much too small to explain this error.
The decomposition in `build-hyperboloidal/scalar-axis-regression/coarse01/`
reconstructs H to 1.6e-14. At the finer all-field resolution the independent
H maximum still exceeds the old fine maximum, despite the much smaller
momentum error. A separate frozen-state conversion back to a legacy
scalar m=0 interpolant also fails to repair H without a new solve; that
negative control is preserved in `scalar-axis-regression/m0-legacy01/`.

The scalar and vector leading puncture classes are different. For
h_rr=1+a_L*rho+O(rho^2), the scalar correction operator has the expansion

\[
(\Delta_h-R[h]/8)u
=\Delta u-a_L\rho\,u_{\rho\rho}
 -\frac{5a_L}{2}u_\rho-\frac{a_L}{2\rho}u+\cdots.
\]

A scalar constant u0 therefore requires the isotropic term
(a_L*u0/4)*rho, together with independently allowed regular linear
Cartesian terms. The original m=0 prolate coefficient already represents
constant, rho and x locally. There is no corresponding leading angular
1/rho forcing that requires an arbitrary scalar rho*Y2 term. In contrast,
the vector's known homogeneous completion and orbital particular terms
contain rho*n(P dot n), with genuine m=0 and m=1 coefficient corners.
Using P/D for scalar m=0 admits an extra rho*Y2 sector after the continuity
conditions are satisfied; the finite PDE approximation then has to suppress
it. This motivates retaining the previous scalar space while changing the
vector space. It does not prove that every higher scalar term is analytic,
or that a mixed-space solve is already accurate.

The explicit `core.low_mode_fields='vector'` option implements

\[
u=\sum_m \frac{q^{|m|}}{D^{\max(|m|-1,0)}}P_m^u F_m(\varphi),
\qquad
w^i=\sum_m\frac{q^{|m|}}{D^{\max(|m|-1,1)}}P_m^i F_m(\varphi).
\]

The fixed analytic fields still give phi=phi0+u and W=W0+w. Both sine and
cosine sectors and all Cartesian vector components remain. At each focus
(t=0,eta=sigma), the **vector only** has the numerator conditions

\[
P_0^i=0,\qquad
(-2\sigma)\partial_t P_0^i-4\partial_\eta P_0^i=0,
\qquad P_{+1}^i=P_{-1}^i=0.
\]

These exclude a pole or direction-dependent constant without fixing the
allowed vector constant limit. Derivatives here are with respect to
physical t and eta; the computational-map Jacobians are included. The
corresponding vector PDE rows are replaced by homogeneous tau equations.
No scalar PDE row is replaced by a vector regularity condition. The raw
value and direction defects are reported separately from the nonlinear
stopping norm and retain their finite-precision interpretation.

`python/hyperboloidal_binary_core.py` composes two grids with identical
coordinates and polynomial derivative matrices but different physical
basis factors. Values, Cartesian jets, fitting, exact outer-spheroid
values, focus rows and elliptic preconditioners use the appropriate
component's space. Residual Fourier projection and computational derivative
caches can be shared because those operations have no physical basis
factor. Total-field core/shell matching and fixed analytic-split offsets
are unchanged. The JVP retains the full nonlinear scalar/vector couplings;
only the fixed interface offsets have zero variation. Preconditioner
boundary/tau rows and scalar Omega^2 scaling must use the same component
selection as the residual, rather than treating every low-mode row as tau.

The 24 integration tests recorded in
`build-hyperboloidal/axis-fix/component-integration-tests-01.log` pass.
They include independent curved manufactured sources with nonconstant K,
the complete JVP amplitude-refinement sequence, recovery by the native
forced nonlinear solver, scalar-PDE weight preservation and component-aware
coefficient transfer. The shell, hyperboloidal layer, physical free data,
gauge and evolution equations are unchanged. The subsequent full suite
passes 163 tests. The native vector-only solves at core 40x52/m4,
48x62/m5 and 56x72/m6 converge with the same shell N44/ell10 and physical
free data. On a common 41,983-point axis/rod/puncture plan, independently
checked H maxima decrease as 5.910e-4, 2.499e-4, 1.171e-4, and physical
momentum-norm maxima as 1.646e-3, 7.324e-4, 4.016e-4. Broader fixed and
dense actual-export probes also decrease across these three resolutions;
their larger maxima, local tradeoffs against the old solution, observer
checks and exact reproduction records are reported in
[HYPERBOLOIDAL_AXIS_FIX.md](HYPERBOLOIDAL_AXIS_FIX.md).

On the original radial/polar midpoint set, the final momentum maximum is
.000115386 instead of .019614337. The normalized last-four m=1 radial and
polar tails are smaller by factors 4565 and 5229. This is evidence that
the identified corner pollution is removed to the measured accuracy. It
does not establish a global constraint bound, a full puncture Frobenius
expansion, exponential convergence, or binary evolution stability. The
tau conditions select bounded continuous leading behavior; they do not
by themselves enforce all subleading logarithmic regularity conditions.
