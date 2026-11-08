# Normalized Cook–Whiting horizon spin

This document specifies the mathematical measurement used to replace the
coordinate-rotation spin diagnostic. It changes the interpretation of a saved
FastFlow surface and the mass/spin measurements used by the external parameter
controller. It does not change the finder flow, bulk constraint equations,
orbital momenta, puncture centers, hyperboloidal layer, or slicing. Implementation
and calibrated numerical results require separate dated receipts; the formulas
below alone do not qualify a measurement. The coordinate-spin baseline remains
available as a distinct historical convention.

## Physical surface geometry and conventions

Let the accepted star-shaped surface be an embedding
\(X^i(\theta,\varphi)\) in the physical initial-data slice. Its tangents,
induced metric, outward unit normal, and area are

\[
 e_A^i=\partial_A X^i,\qquad q_{AB}=\gamma_{ij}e_A^ie_B^j,\qquad
 \gamma_{ij}s^is^j=1,\qquad s_i e_A^i=0,\qquad
 dA=\sqrt{\det q}\,d\theta d\varphi .
\]

Indices \(A,B\) refer to the surface; \(D_A\) and \(R\) below are its
Levi-Civita derivative and intrinsic scalar curvature, not the ambient
three-dimensional quantities. Use the outward orientation
\(\epsilon^{\theta\varphi}=+1/\sqrt{\det q}\). The existing physical
extrinsic-curvature convention is retained in the spin integral.

The saved harmonic radius and its analytic first and second angular derivatives
determine the tangents and surface second fundamental form. Curvature does not
require third derivatives of the shape. With \(\ell=\log\phi-\tfrac12\log\Omega\)
and \(\gamma_{ij}=e^{4\ell}h_{ij}\),

\[
 \partial_a\partial_b\gamma_{ij}=e^{4\ell}
 \left[h_{ij,ab}+4h_{ij,a}\ell_b+4h_{ij,b}\ell_a
       +h_{ij}(4\ell_{ab}+16\ell_a\ell_b)\right].
\]

The already available conformal second jets therefore supply the ambient
Ricci tensor. Independently of surface coordinates, the Gauss relation gives

\[
 R={}^{(3)}R-2\,{}^{(3)}R_{ij}s^is^j+k^2-k_{AB}k^{AB}.
\]

Here \(k_{AB}=e_A^ie_B^j\nabla_i s_j\); reversing its sign does not change this
curvature formula. A closed spherical-topology surface must satisfy
\(\int R\,dA=8\pi\). Check this identity rather than enforcing it by rescaling
the computed curvature.

## Divergence-free variational problem

For a smooth spherical-topology surface, represent the candidate vector by a
scalar potential:

\[
 \xi^A=\epsilon^{AB}D_B z,\qquad D_A\xi^A=0.
\]

The additive constant in \(z\) has no effect. Remove the constant harmonic
from the algebraic problem; a subsequent subtraction of the physical area mean
is only a choice of representative. Do not add a numerical penalty for this
known null mode. The potential has dimensions of area after physical
normalization.

Define the symmetric tracefree Hessian and the symmetric gradient of the
vector by

\[
 T_{AB}(z)=D_AD_Bz-\tfrac12q_{AB}D^2z,\qquad
 S_{AB}(z)=D_{(A}\xi_{B)}.
\]

In two dimensions \(S_{AB}S^{AB}=T_{AB}T^{AB}\). Thus the non-Killing norm is
\(Q[z]=\int T_{AB}T^{AB}\,dA\). Cook–Whiting constrain the
**curvature-weighted** vector norm, not the unweighted vector norm:

\[
 B[u,z]=\int R\,D_AuD^Az\,dA,\qquad
 A[u,z]=2\int T_{AB}(u)T^{AB}(z)\,dA.
\]

The closed-surface Bochner identity, using \(R_{AB}=Rq_{AB}/2\), gives the
independent factor check

\[
 A[u,z]=\int(D^2u)(D^2z)\,dA-\int R\,D_AuD^Az\,dA.
\]

The Galerkin problem on real scalar harmonics with every \(-l\le m\le l\)
retained is

\[
 A_{ab}c_b=\mu B_{ab}c_b,\qquad
 z=\sum_{a\ne00}c_aY_a,\qquad \mu=\frac{2Q[z]}{B[z,z]}.
\]

For implementation, assemble \(A\) directly from tracefree Hessians. This is
a positive-semidefinite Gram matrix and avoids subtracting two large terms to
find a small Killing defect. The Bochner expression is an independent
quadrature/curvature check, not the preferred cancellation-prone construction.
Symmetric matrix roundoff and backward error must be reported.

Our Laplacian is \(D^2=D_AD^A\), negative on nonconstant round-sphere
harmonics. The equivalent strong equation is

\[
 (D^2)^2z+D_A(RD^Az)=-\mu D_A(RD^Az).
\]

Writing the Cook–Whiting multiplier as \(\Theta_{\rm CW}\), variation of
\(Q+\tfrac12\Theta_{\rm CW}B\) gives
\(\mu=-\Theta_{\rm CW}\). This fixes both the sign and the factor of two.
On a radius-\(a\) round sphere, for \(n=l(l+1)\),

\[
 A_{lm,lm}=\frac{n(n-2)}{a^2},\qquad
 B_{lm,lm}=\frac{2n}{a^2},\qquad
 \mu_l=\frac{l(l+1)-2}{2}.
\]

The three \(l=1\) modes have zero eigenvalue; \(l=2,3\) give \(2,5\).
Eigenvalues and eigenspaces are unchanged by a constant physical length-unit
conversion. The unweighted-gradient eigenproblem is a legitimate related
construction, but must not be silently substituted and labeled exact
Cook–Whiting. These distinctions follow from the original variational proposal
and its eigenvalue analysis. [Cook–Whiting (2007)](https://arxiv.org/abs/0706.0199),
[Beetle (2008)](https://arxiv.org/abs/0808.1745).

## Positivity and eigenmode selection

The stated minimum principle requires a positive norm. A sufficient continuum
condition is \(R>0\) everywhere, which makes \(B\) positive definite modulo
constants. Check the sampled minimum with angular refinement and the discrete
matrix's positive definiteness/conditioning. A finite matrix passing Cholesky
does not prove continuum positivity. Negative-curvature regions must not be
clipped, shifted away, or bypassed by changing the functional without a new
explicit method decision.

This limitation is relevant to rapidly spinning Kerr horizons. In standard
Kerr horizon coordinates,

\[
 R(\theta)=\frac{2(r_+^2+a^2)(r_+^2-3a^2\cos^2\theta)}
 {(r_+^2+a^2\cos^2\theta)^3}.
\]

Its polar curvature first vanishes at \(|\chi|=\sqrt3/2\). The target
\(\chi=0.7\) is below this threshold, but actual distorted binary surfaces
still need their own curvature check.

Select the smallest resolved eigenvalue of the positive generalized problem,
without enforcing an axis. Report several lowest eigenvalues, their gaps, and
cross-resolution eigenfunction/subspace comparisons. A materially negative
eigenvalue of the PSD construction is a numerical failure; an eigenvalue within
the reported backward error of zero is consistent with an exact symmetry.

For a well-separated lowest eigenvalue, only an overall sign remains. For an
unresolved cluster, do not treat the arbitrary basis returned by the eigensolver
as a unique physical axis. Compare whole eigenspaces. An explicitly supplied
reference generator may choose a vector **inside an exactly degenerate
eigenspace**, with that external convention recorded. For a merely unresolved
numerical near-degeneracy, refine or return an unqualified axis/spin measurement
rather than rotate together distinct eigenvectors. The round-sphere triplet is
an intentional degeneracy test. A zero-spin spherical control can have a
well-defined area mass while its axis remains undefined.

## Constant normalization and pole orientation

An eigenproblem determines \(z\) only up to scale. Assume the selected
potential has exactly one maximum, one minimum, and no other critical points,
so regular level curves are single closed orbits. In coordinates adapted to
\(z\), the period of \(d/d\tau=\xi\) on an orbit is

\[
 T(z)=\oint\frac{dl}{|Dz|}.
\]

The coarea formula gives

\[
 A_H=\int_{z_{\min}}^{z_{\max}}T(z)\,dz,\qquad
 \langle T\rangle_z=\frac{A_H}{z_{\max}-z_{\min}}.
\]

Set

\[
 z\longleftarrow\frac{A_H}{2\pi(z_{\max}-z_{\min})}\,z.
\]

The **mean orbit parameter period** is then \(2\pi\). A single constant
cannot generally set every nonsymmetric orbit's period to \(2\pi\). An
orbit-dependent rescaling changes the minimizing eigenfield and is excluded.
This potential-range prescription is the extrema normalization in
[Lovelace et al. (2008), Appendix A](https://arxiv.org/abs/0805.4192).

Find extrema using the actual spectral potential between quadrature nodes;
quadrature-grid extrema alone bias the spin scale. Check extremum value and
location convergence, tangent gradient norms, Hessian type, and the absence of
additional critical points with an independent multistart/dense angular search.
Do not silently normalize a mode with saddles as if it generated one family of
rotational orbits. On a round sphere, \(z=a^2\cos\theta\) gives
\(\xi=+\partial_\varphi\), and the potential range is \(2a^2=A_H/(2\pi)\).

If a signed direction is needed, define an embedding-dependent pole direction

\[
 \widehat a=\frac{X(z_{\max})-X(z_{\min})}
 {|X(z_{\max})-X(z_{\min})|}.
\]

Choose the sign using a fixed supplied reference axis, flipping \(z\),
\(\xi\), and the signed charge together. If the reference dot product is
nearly zero, report that sign ambiguity instead of introducing discontinuous
unrecorded flips. This sign choice must not alter the eigenfield itself.

## Spin, mass, and gauge-gradient check

The tangent spacetime vector is \(\xi^i=e_A^i\xi^A\). The scalar charge and
Christodoulou mass used consistently by the controller are

\[
 S=\frac1{8\pi}\int K_{ij}s^i\xi^j\,dA,\qquad
 M_H^2=\frac{A_H}{16\pi}+\frac{4\pi S^2}{A_H},\qquad
 \chi=\frac{S}{M_H^2}.
\]

No coordinate-rotation spin may remain hidden in the mass after switching the
spin residual to AKV. An implementation may expose \(S\widehat a\) for
alignment/transverse-spin monitors, but must label it as the normalized AKV
scalar combined with an embedding-axis convention. It is not three invariant
Cartesian angular-momentum charges. Neither these axes nor three independently
normalized near-Killing modes are generally an orthonormal rotation basis.

Let \(j_A=K_{ij}s^ie_A^j\). Under a normal-frame boost its shift is a surface
gradient, up to the fixed normal/sign convention. For any smooth \(f\),

\[
 \delta S=\frac1{8\pi}\int\xi^AD_Af\,dA
 =-\frac1{8\pi}\int fD_A\xi^A\,dA=0.
\]

This is a useful adversarial test: add a nonaxisymmetric analytic gradient to
\(j_A\) and recover the same spin by quadrature refinement. The test should
use the computed field, not merely return the identity algebraically.

## Numerical evidence required before controller use

Small algebraic residuals of a dense eigensolver are necessary but insufficient.
The measurement qualification should retain all of the following, separately:

1. **Geometry:** positive metric/area; intrinsic curvature minimum; ambient
   Gauss formula checks against analytic surfaces; Gauss–Bonnet error;
   agreement under independent angular quadrature refinement.
2. **Algebra:** matrix symmetry, positive-definite \(B\), condition estimates,
   PSD/backward-error checks on \(A\), and the generalized eigen residual.
3. **Continuum weak residual:** reassemble on a finer independent quadrature
   with the solved potential held fixed. Test against modes beyond the solved
   cutoff. A normalized residual restricted to the original trial space can
   hide unresolved high-angular-order structure.
4. **Mode convergence:** compare eigenvalues and physical eigenfields on a
   shared independent quadrature. Align only the overall sign for a simple
   eigenvalue; report a normalized \(B\)-overlap/principal angle and a vector
   field difference. For a cluster, compare its projectors/principal angles
   rather than individual basis vectors. Never tune a mode rotation to hide
   differences in nondegenerate eigenvalues.
5. **Angular tails and normalization:** report potential/vector spectral tails,
   extremum/critical-point stability, the potential-range scale, and direct
   spin/mass changes when AKV degree and quadrature increase separately. Small
   charge change alone cannot establish field convergence through cancellation.
6. **Physical checks:** analytic round sphere and rotated/distorted Kerr,
   tangent/divergence residuals, gauge-gradient invariance, and sign/unit tests.
   Then compare the same final free data at middle/fine elliptic resolution.

For cross-grid weak residuals, keep an absolute defect as well as a scaled
one. Scaling by very large high-order operator norms can conceal a physical
low-mode error. Report which modes and physical quadrature define every norm.
No controller tolerance may be justified only by an algebraic eigen residual.

Concretely, embed the solved coefficients into a larger test space by zero
padding, without re-solving. On a finer independent quadrature form
\(r=A_{\rm test}\widetilde c-\mu B_{\rm test}\widetilde c\). If
\(B_{\rm test}=LL^T\), a dimensionless absolute weak defect is

\[
 \eta_B=\frac{\|L^{-1}r\|_2}
 {\sqrt{\widetilde c^TB_{\rm test}\widetilde c}}.
\]

Report both its original-space and added-test-mode contributions. This is
different from rechecking the original Galerkin equations. For a simple mode,
the ratio of this defect to the resolved eigenvalue gap is a useful finite
spectral-space sensitivity diagnostic; it is not a continuum bound unless the
unresolved tail is independently controlled. Charge differences, potential
extremum differences, and physical field differences still require their own
checks. For example, compare the normalized vector fields on the same physical
quadrature by \(\|\xi_1-\sigma\xi_2\|_{L^2(q)}/\|\xi_2\|_{L^2(q)}\),
where \(\sigma=\pm1\) is fixed by their overlap. For an eigenvalue cluster,
use the singular values of the cross-Gram matrix of individually
\(B\)-orthonormalized bases to report principal angles.

The analytic Kerr control has
\(q_{\theta\theta}=r_+^2+a^2\cos^2\theta\),
\(q_{\varphi\varphi}=(r_+^2+a^2)^2\sin^2\theta/q_{\theta\theta}\),
\(z=(r_+^2+a^2)\cos\theta\), and \(S=Ma\). Rotate its axis and change
angular/spatial coordinates in the control; a coordinate-rotation surrogate
should fail while the geometric construction converges.

## Fixed reported mass unit

The user requested a unit convention with target total horizon mass one,
preserving the physical binary and its separation and momentum ratios. Keep
the fixed reference mass \(M_0=1/3\) in internal code units. Controller
targets remain \(M_A=M_B=M_0/2=1/6\); only the spin convention and resulting
seed calibration change. Report

\[
 M^{\rm rep}=M/M_0=3M,\quad
 P^{\rm rep}=P/M_0=3P,\quad
 S^{\rm rep}=S/M_0^2=9S,\quad
 A^{\rm rep}=A/M_0^2=9A,\quad
 \chi^{\rm rep}=\chi .
\]

Physical lengths and times are reported divided by the same fixed \(M_0\).
The compact coordinates and layer inputs themselves are not rescaled. The
corresponding inverse-length quantities, including the physical trace of
extrinsic curvature, the expansion, and an angular frequency, are multiplied
by \(M_0\) when reported. Physical curvature scalars and scalar constraint
residuals with dimensions \(L^{-2}\), including the Hamiltonian constraint
and the physical norm of the momentum constraint, are multiplied by
\(M_0^2\). This is a conversion of physical measurements, not a tensor
coordinate transformation of the stored compact-chart components. In
particular, a dimensional statement about a physical momentum-constraint
norm does not prescribe a common factor for every covariant or contravariant
array component in an unchanged dimensionless chart.

The
reported target component masses are \(1/2\), and target spin magnitudes are
\(0.7\). Continue to report the measured normalized mass-sum residual
\((M_A+M_B)/M_0-1\). Dividing each trial by its own measured mass sum would
erase that error and is not allowed. This change of units does not triple
physical masses or turn the existing separation ratio into four.

All of these are initial-data measurements. No evolution, initial RHS
evaluation, eccentricity claim, or post-relaxation spin claim follows from
the AKV calibration.

## Independent analytic control receipt

`build-hyperboloidal/akv-analytic-check-01/check.py` does not import the AKV
implementation. It constructs round-metric coordinate Hessians, checks every
eigenvalue through degree five, verifies the Bochner factor and positive-axis
spin sign, and tests a nonaxisymmetric boost-gradient integral. The recorded
round-spectrum error is below \(1.5\times10^{-13}\); the Bochner matrix
difference is below \(1.9\times10^{-12}\). A deliberately
non-divergence-free field produces its nonzero analytic gauge shift, so the
gradient test has a negative control. A separate varying-period example has
mean \(2\pi\) while its individual periods differ. These checks validate
the formulas; they are not binary measurements or angular convergence evidence.

The separate `check_module.py` compares all round-sphere eigenvalues through
degree five, checks pole-regular potential gradients by independent
great-circle finite differences, and evaluates the returned Kerr field's
spin and boost-gradient invariance. Its maximum round eigenvalue error is
below \(1.6\times10^{-13}\), its pole-gradient error is below
\(2.3\times10^{-10}\), and the nontrivial gradient-flux integral changes
the spin by less than \(4\times10^{-19}\).

`check_affine_kerr.py` pulls an exact rotated Kerr metric and extrinsic
curvature back under \(x=\mathrm{diag}(1.1,1,1)y\), with the horizon represented
as an ellipsoid in the new coordinates. Increasing the AKV degree from eight
to twelve reduces the absolute spin error from \(1.51\times10^{-8}\) to
\(5.03\times10^{-11}\), and the mass error from \(1.85\times10^{-8}\) to
\(6.16\times10^{-11}\). The Euclidean coordinate-rotation spin retains an
error of \(7.56\times10^{-5}\). This is a non-orthogonal coordinate-change
control of the geometric AKV construction, distinct from a rigid rotation.
The fitted surface's relative radius error is below \(3.3\times10^{-13}\).
Both scripts record unchanged observer-source hashes; their JSON receipts
are in the same analytic-check directory. These exact-Kerr controls do not
establish a binary continuum-error bound.

## Selected AKV calibration and bounded validation

The selected solve uses the exact
[accepted configuration](../validation/hyperboloidal/configurations/curved-binary-akv-calibrated.json).
Its dedicated [AKV evidence package](../validation/hyperboloidal/evidence/akv/README.md)
is separate from the preserved
[coordinate-spin baseline](../validation/hyperboloidal/evidence/parameter-control/).
One accepted controller correction gives reported component masses
\(0.500000193572\) and \(0.500000193572\), with signed dimensionless AKV spins
\(0.69999971264\) for both components. The measured reported mass sum is
\(1.000000387144\), retaining the residual instead of resetting it to one.
These are the selected fixed-resolution measurements, with the native-surface
and AKV angular/grid qualifications recorded separately in that package.

The final independent constraint comparison uses the same calibrated free
data and unchanged layer, shell and export, at core resolutions
\(48\times62\), \(m_{\max}=5\), and \(56\times72\), \(m_{\max}=6\).
The new seed-bound plan has exactly the same 32,353 Cartesian probe positions
and labels as the coordinate-spin baseline. Four Cartesian ADM finite-difference
spacings independently check the fixed probes and selected extrema. For the
actual C6-exported field, the sampled maxima in fixed reporting units are

| Core resolution | \(\max M_0^2|\mathcal H|\) | \(\max M_0^2|\mathcal M|_\gamma\) |
|---|---:|---:|
| \(48\times62,\ m_{\max}=5\) | \(3.00109\times10^{-5}\) | \(6.87487\times10^{-4}\) |
| \(56\times72,\ m_{\max}=6\) | \(1.37629\times10^{-5}\) | \(7.18600\times10^{-5}\) |

The measured reduction factors are 2.18 and 9.57. Intentionally forced
individual-patch controls remain saved and are excluded from the actual-export
maxima; every distinct dense-scan coordinate also has an automatic-export
selector. The fine direct scri Robin and trace defects are
\(3.84\times10^{-13}\) and \(2.27\times10^{-13}\); null-normal and leading
shear defects are \(2.22\times10^{-16}\). The prescribed scalar boundary
value and first two Cartesian jets are attained exactly by the outer chart.

On the stated fixed initial cut, the fine conditional charges are
\(E_B/M_0=0.993996404926\) and \(J_z/M_0^2=1.45580540358\).
Fine-minus-middle changes are \(-2.63\times10^{-5}\) and
\(-3.58\times10^{-6}\), respectively. The coordinate-sphere Hawking mass at
\(r=0.995\) differs from the fine Bondi energy by \(-5.91\times10^{-9}\)
in internal units. The package retains all angular quadrature changes and
finite-radius values; their smallness is not an elliptic error estimate.

The compact receipt is `build-hyperboloidal/akv/final-validation-01/report.json`,
with the full FD records linked from
`final-independent-validation-summary-01/report.json`. These are finite sampled
maxima, not volume norms or global constraint bounds. Two calibrated resolutions
measure sensitivity without establishing an asymptotic order. The scri checks
do not prove full no-log regularity or subsequent stability, and no evolution,
initial RHS, eccentricity, or post-relaxation target validation was performed.
