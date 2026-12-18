"""Finite two-focus spectral patch, without an asymptotically flat factor.

The two foci are at ``(+/- b, 0, 0)``.  Open Chebyshev points cover the
entire spheroid except coordinate endpoints: no finite ball is excised.
Unknowns are nodal values of P_m(s, z), with each physical mode equal to
``[sqrt(t)*sqrt(1-eta**2)]**abs(m) P_m F_m(phi)``.  Both sine and cosine
modes are present.  The complete power is retained for every m, without
the optional native C2 cap.  This basis is regular on the ordinary axis;
it does NOT establish the appropriate puncture Frobenius class.  In
particular a boosted curved seed may require an additional singular vector
ansatz, which must be supplied by the constraint formulation.

Optional ``focus_order=1`` further divides each mode by
``D**max(abs(m)-1,0)``, where D=r_plus*r_minus/b**2. This retains its full
ordinary-axis power while allowing O(rho) angular modes at each focus.
For a rho*log(rho) remainder it removes the artificial inverse radial power
from P, but logarithmic coefficient behavior and algebraic convergence may
remain. It is an explicit function-space choice, never a silent repair.

``constrained_low_modes=True`` (requiring focus_order=1) also divides m=0
and |m|=1 by D. Exact endpoint tau functionals exclude the resulting pole
and direction-dependent constant branches. These rows are part of the
operator and preconditioner, not a projection of the unknown. Finite tau
defects must be monitored: a nonzero m=0 endpoint numerator gives a small
1/rho contamination even when its scaled algebraic row is small.

Coefficient shape is (radial_points, polar_points, 2*mmax+1, ...).
Cartesian component axes precede the final derivative axes in returned
jets.  Values use flattened physical collocation nodes.  Boundary rows are
tau rows evaluated on the exact outer spheroid, not on the last root.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import hyperboloidal_cpu as cpu


def _roots(n, lower, upper):
    if not isinstance(n, (int, np.integer)) or n < 4:
        raise ValueError("each meridional direction needs at least four points")
    theta = np.pi * (np.arange(n) + .5) / n
    x = lower + .5 * (upper-lower) * (1-np.cos(theta))
    weights = (-1.)**np.arange(n) * np.sin(theta)
    dx = x[:, None]-x[None, :]
    np.fill_diagonal(dx, 1.)
    first = weights[None, :]/weights[:, None]/dx
    np.fill_diagonal(first, 0.)
    np.fill_diagonal(first, -np.sum(first, axis=1))
    # Analytic second-derivative identity avoids multiplying two rounded D's.
    second = 2*first*(np.diag(first)[:, None]-1/dx)
    np.fill_diagonal(second, 0.)
    np.fill_diagonal(second, -np.sum(second, axis=1))
    return x, weights, first, second


def _interpolation(nodes, weights, points):
    points = np.asarray(points, dtype=float).reshape(-1)
    delta = points[:, None]-nodes[None, :]
    exact = delta == 0
    safe = np.where(exact, 1., delta)
    rows = weights[None, :]/safe
    hit = np.any(exact, axis=1)
    rows[hit] = exact[hit]
    rows /= np.sum(rows, axis=1)[:, None]
    return rows


def _finite_difference(nodes):
    """Three-point local polynomial matrices, including one-sided endpoints."""
    n = len(nodes)
    first, second = sparse.lil_matrix((n, n)), sparse.lil_matrix((n, n))
    for i in range(n):
        index = np.arange(max(0, min(i-1, n-3)), max(0, min(i-1, n-3))+3)
        delta = nodes[index]-nodes[i]
        vandermonde = np.vstack((np.ones(3), delta, delta**2))
        first[i, index] = np.linalg.solve(vandermonde, [0., 1., 0.])
        second[i, index] = np.linalg.solve(vandermonde, [0., 0., 2.])
    return first.tocsr(), second.tocsr()


class ProlatePunctureGrid:
    """Two-focus finite spheroid and its Cartesian differential operators.

    ``transverse_radius`` is the minor semiaxis of the outer spheroid; its
    major semiaxis is sqrt(transverse_radius**2+b**2).  An overlapping
    exterior spherical shell must start at a radius strictly between b and
    transverse_radius.  The patch has no compactified-infinity assumption.

    The optional native-style focus map is
    t=tmax*lambda*s/(1-(1-lambda)*s), eta=tanh(k*z)/tanh(k), with s in [0,1]
    and z in [-1,1]. Defaults (lambda,k)=(1,0) retain the original linear
    map. The native choice (.2,2) concentrates the foci, but also steepens
    smooth fields in computational coordinates; it requires a separate
    resolution check and is never selected implicitly.
    """

    def __init__(self, b, transverse_radius=.5, radial_points=24,
                 polar_points=32, mmax=6, azimuth_points=None,
                 radial_stretch=1., polar_stretch=0., focus_order=None,
                 constrained_low_modes=False, focus_denominator='raw',
                 center=(0.0, 0.0, 0.0), frame=None):
        if not np.isfinite(b) or b <= 0:
            raise ValueError("positive finite focal distance b required")
        if not np.isfinite(transverse_radius) or transverse_radius <= 0:
            raise ValueError("positive finite transverse radius required")
        center_arr = np.asarray(center, dtype=float)
        if center_arr.shape != (3,) or not np.all(np.isfinite(center_arr)):
            raise ValueError("center must be a finite 3-vector")
        frame_arr = np.eye(3, dtype=float) if frame is None else np.asarray(frame, dtype=float)
        if frame_arr.shape != (3, 3) or not np.all(np.isfinite(frame_arr)):
            raise ValueError("frame must be a finite 3x3 orthogonal matrix")
        if (np.max(np.abs(frame_arr.T @ frame_arr - np.eye(3))) >= 1.0e-12 or
                abs(float(np.linalg.det(frame_arr)) - 1.0) >= 1.0e-12):
            raise ValueError("frame must be a proper orthogonal 3x3 matrix")
        if not isinstance(mmax, (int, np.integer)) or mmax < 0:
            raise ValueError("mmax must be a nonnegative integer")
        if not np.isfinite(radial_stretch) or radial_stretch <= 0:
            raise ValueError("radial_stretch must be positive and finite")
        if not np.isfinite(polar_stretch) or polar_stretch < 0 or polar_stretch > 6:
            raise ValueError("polar_stretch must be finite in [0,6]")
        if focus_order not in (None, 1):
            raise ValueError("focus_order must be None (legacy) or 1")
        if focus_denominator not in ('raw', 'rational'):
            raise ValueError("focus_denominator must be 'raw' or 'rational'")
        if not isinstance(constrained_low_modes, (bool, np.bool_)):
            raise ValueError("constrained_low_modes must be boolean")
        if constrained_low_modes and focus_order != 1:
            raise ValueError("constrained low modes require focus_order=1")
        self.constrained_low_modes = bool(constrained_low_modes)
        self.focus_order = focus_order
        self.focus_denominator = focus_denominator
        self.radial_stretch, self.polar_stretch = float(radial_stretch), float(polar_stretch)
        self.b, self.transverse_radius = float(b), float(transverse_radius)
        self.center = center_arr.copy()
        self.frame = frame_arr.copy()
        self._is_canonical = bool(np.all(self.center == 0.0) and np.array_equal(self.frame, np.eye(3)))
        self.foci = np.vstack((self.center + self.b * self.frame[:, 0],
                               self.center - self.b * self.frame[:, 0]))
        self.inner_safe_radius = self.transverse_radius - float(np.linalg.norm(self.center))
        self.major_radius = np.hypot(b, transverse_radius)
        xi_outer = self.major_radius/self.b
        self.tmax = (xi_outer-1)/(xi_outer+1)
        self.radial_coordinate, self.tw, self.Ds, self.Dss = _roots(radial_points, 0., 1.)
        self.polar_coordinate, self.ew, self.Dz, self.Dzz = _roots(polar_points, -1., 1.)
        self.t, ts, tss = self._radial_map(self.radial_coordinate)
        self.eta, ez, ezz = self._polar_map(self.polar_coordinate)
        self.Dt = self.Ds/ts[:, None]
        self.Dtt = self.Dss/ts[:, None]**2-tss[:, None]*self.Ds/ts[:, None]**3
        self.De = self.Dz/ez[:, None]
        self.Dee = self.Dzz/ez[:, None]**2-ezz[:, None]*self.Dz/ez[:, None]**3
        self.modes = (0,) + tuple(v for m in range(1, mmax+1) for v in (m, -m))
        self.exponents = tuple(abs(m) for m in self.modes)
        self.focus_powers = tuple(0 if focus_order is None else max(abs(m)-focus_order, 0) for m in self.modes)
        if self.constrained_low_modes:
            self.focus_powers = tuple(max(abs(m)-1, 1) for m in self.modes)
        self.nm = 2*mmax+1
        if azimuth_points is None:
            azimuth_points = self.nm
        if not isinstance(azimuth_points, (int, np.integer)) or azimuth_points < self.nm:
            raise ValueError("azimuth_points must be an integer at least 2*mmax+1")
        self.nphi = int(azimuth_points)
        self.phi = 2*np.pi*np.arange(self.nphi)/self.nphi
        self.fourier = np.ones((self.nphi, self.nm))
        for k, m in enumerate(self.modes[1:], 1):
            self.fourier[:, k] = np.sqrt(2)*(np.cos(m*self.phi) if m > 0 else np.sin(-m*self.phi))
        self.coefficient_shape = (radial_points, polar_points, self.nm)
        self.point_shape = (radial_points, polar_points, self.nphi)
        self.npoints = int(np.prod(self.point_shape))
        tt, ee, pp = np.meshgrid(self.t, self.eta, self.phi, indexing="ij")
        self.xyz = self._forward(tt, ee, pp).reshape(-1, 3)
        ee, pp = np.meshgrid(self.eta, self.phi, indexing="ij")
        self.outer_xyz = self._forward(self.tmax, ee, pp).reshape(-1, 3)
        center_norm = float(np.linalg.norm(self.center))
        self.min_outer_radius = max(0.0, float(self.transverse_radius - center_norm))
        self.max_outer_radius = float(self.major_radius + center_norm)
        self.outer_weights = _interpolation(self.radial_coordinate, self.tw, [1.])[0]
        self._coordinates = self._coordinate_jets(self.xyz)
        self._basis = self._basis_jets(self.xyz, self._coordinates)
        self.mode_factors = np.sqrt(self.t[:, None, None]*(1-self.eta[None, :, None]**2))**np.array(self.exponents)[None, None, :]
        xi = (1+self.t)/(1-self.t)
        product = (xi[:, None]-self.eta[None, :])*(xi[:, None]+self.eta[None, :])
        self.mode_factors /= self._eval_focus_denom(product)[:, :, None]**np.array(self.focus_powers)[None, None, :]
        self._initialize_focus_constraints()
        self._preconditioners = {}

    def _eval_focus_denom(self, D):
        """Bounded rational focus factor D/(1+D) prevents 1/D^(|m|-1) collapse at large m."""
        return D/(1.+D) if self.focus_denominator == 'rational' else D

    def _initialize_focus_constraints(self):
        """Endpoint numerator conditions, with no smooth-puncture assumption.

        At t=0, eta=side, D_t=4 and D_eta=-2*side. For m=0
        impose P=0 and D_eta*P_t-D_t*P_eta=0. For |m|=1 impose
        P=0 only. The wedge functional is divided by its nodal L1 norm;
        endpoint values keep their physical numerator units. Four m=0
        rows and two rows for each signed m=1 replace near-focus PDE rows.
        """
        nt, ne, _ = self.coefficient_shape
        self.constraint_row_mask = np.zeros(self.coefficient_shape, dtype=bool)
        self._focus_functionals, self._focus_scales, self._focus_indices = {}, {}, {}
        self.focus_constraint_metadata = []
        if not self.constrained_low_modes:
            return
        wt = _interpolation(self.radial_coordinate, self.tw, [0.])[0]
        dt = np.einsum('i,ij->j', wt, self.Ds, optimize=False)
        ts = float(self._radial_map(np.array([0.]))[1][0])
        for order in range(min(1, max(self.exponents))+1):
            rows, scales, indices, descriptions = [], [], [], []
            for side, j in ((-1, 0), (1, ne-1)):
                we = _interpolation(self.polar_coordinate, self.ew, [side])[0]
                value = wt[:, None]*we[None, :]
                rows.append(value);scales.append(1.);indices.append((0,j));descriptions.append((side,'value'))
                if order == 0:
                    de = np.einsum('i,ij->j', we, self.Dz, optimize=False)
                    ez = float(self._polar_map(np.array([float(side)]))[1][0])
                    wedge = (-2*side/ts)*dt[:, None]*we[None, :]-(4/ez)*wt[:, None]*de[None, :]
                    rows.append(wedge);scales.append(1/np.sum(abs(wedge)));indices.append((1,j));descriptions.append((side,'direction'))
            self._focus_functionals[order] = np.array(rows)
            self._focus_scales[order] = np.array(scales)
            self._focus_indices[order] = tuple(indices)
            for k, mode in enumerate(self.modes):
                if abs(mode) != order:
                    continue
                for index, scale, description in zip(indices, scales, descriptions):
                    self.constraint_row_mask[index+(k,)] = True
                    self.focus_constraint_metadata.append(dict(index=index+(k,),mode=mode,
                        side=description[0],kind=description[1],scale=float(scale)))
        # Match NumPy boolean-mask traversal so diagnostics can pair rows.
        self.focus_constraint_metadata.sort(key=lambda v:v['index'])

    def focus_constraint_values(self, coefficients, scaled=True):
        """Tau defects in constraint_row_mask order; trailing fields preserved.

        scaled=False reports endpoint P and raw physical-coordinate wedge
        separately via focus_constraint_metadata. No unknown is projected.
        """
        c, trailing = self._checked(coefficients)
        result = np.zeros_like(c)
        for k, mode in enumerate(self.modes):
            order = abs(mode)
            if order not in self._focus_functionals:
                continue
            weights = self._focus_functionals[order]
            values = np.einsum('qij,ijc->qc', weights, c[:,:,k].reshape(c.shape[:2]+(-1,)), optimize=False)
            if scaled:
                values *= self._focus_scales[order][:,None]
            for index, value in zip(self._focus_indices[order], values):
                result[index+(k,)] = value.reshape(trailing)
        return result[self.constraint_row_mask]

    def apply_focus_rows(self, residual_coefficients, coefficients):
        """Replace only declared Fourier numerator tau rows, linearly."""
        r, _ = self._checked(residual_coefficients)
        c, _ = self._checked(coefficients)
        if r.shape != c.shape:
            raise ValueError('focus residual and coefficient shapes must match')
        out = r.copy()
        out[self.constraint_row_mask] = self.focus_constraint_values(c)
        return out

    def _radial_map(self, s):
        """Finite native-style Mobius map t=tmax*lambda*s/(1-(1-lambda)s)."""
        lam = self.radial_stretch
        denominator = 1-(1-lam)*s
        return (self.tmax*lam*s/denominator, self.tmax*lam/denominator**2,
                2*self.tmax*lam*(1-lam)/denominator**3)

    def _polar_map(self, z):
        k = self.polar_stretch
        if k == 0:
            return z, np.ones_like(z), np.zeros_like(z)
        tanh = np.tanh(k*z)
        first = k*(1-tanh*tanh)/np.tanh(k)
        return tanh/np.tanh(k), first, -2*k*tanh*first

    def _forward(self, t, eta, phi):
        xi = (1+t)/(1-t)
        rho = 2*self.b*np.sqrt(t)*np.sqrt(1-eta**2)/(1-t)
        local = np.stack(np.broadcast_arrays(self.b*xi*eta, rho*np.cos(phi), rho*np.sin(phi)), axis=-1)
        if self._is_canonical:
            return local
        return self.center + local @ self.frame.T

    def _coordinate_jets(self, xyz):
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        distance, gradient, hessian = [], [], []
        for focus in self.foci:
            delta = xyz - focus
            radius = np.linalg.norm(delta, axis=1)
            if np.any(radius == 0):
                raise ValueError("Cartesian jets are undefined at a puncture focus")
            normal = delta/radius[:, None]
            distance.append(radius)
            gradient.append(normal)
            hessian.append((np.eye(3)-normal[:, :, None]*normal[:, None, :])/radius[:, None, None])
        xi = np.maximum(1., (distance[0]+distance[1])/(2*self.b))
        eta = np.clip((distance[1]-distance[0])/(2*self.b), -1., 1.)
        gx = (gradient[0]+gradient[1])/(2*self.b)
        ge = (gradient[1]-gradient[0])/(2*self.b)
        hx = (hessian[0]+hessian[1])/(2*self.b)
        he = (hessian[1]-hessian[0])/(2*self.b)
        t = (xi-1)/(xi+1)
        dt = 2/(xi+1)**2
        ddt = -4/(xi+1)**3
        gt = dt[:, None]*gx
        ht = dt[:, None, None]*hx+ddt[:, None, None]*gx[:, :, None]*gx[:, None, :]
        lam = self.radial_stretch
        denominator = lam+(1-lam)*t/self.tmax
        s = (t/self.tmax)/denominator
        st = lam/(self.tmax*denominator**2)
        stt = -2*lam*(1-lam)/(self.tmax**2*denominator**3)
        gs = st[:, None]*gt
        hs = st[:, None, None]*ht+stt[:, None, None]*gt[:, :, None]*gt[:, None, :]
        k = self.polar_stretch
        if k == 0:
            return s, eta, gs, ge, hs, he
        T = np.tanh(k)
        denominator = 1-T*T*eta*eta
        z = np.arctanh(T*eta)/k
        ze = T/(k*denominator)
        zee = 2*T**3*eta/(k*denominator**2)
        gz = ze[:, None]*ge
        hz = ze[:, None, None]*he+zee[:, None, None]*ge[:, :, None]*ge[:, None, :]
        return s, z, gs, gz, hs, hz

    def _basis_jets(self, xyz, coordinate):
        """Solid cylindrical harmonics avoid any 1/rho on the ordinary axis."""
        s, _, gs, _, hs, _ = coordinate
        t, ts, tss = self._radial_map(s)
        gt = ts[:, None]*gs
        ht = ts[:, None, None]*hs+tss[:, None, None]*gs[:, :, None]*gs[:, None, :]
        xyz_loc = xyz if self._is_canonical else (xyz - self.center) @ self.frame
        z = xyz_loc[:, 1]+1j*xyz_loc[:, 2]
        ez = self.frame[:, 1]+1j*self.frame[:, 2]
        value = np.ones((len(xyz), self.nm))
        grad = np.zeros((len(xyz), self.nm, 3))
        hess = np.zeros((len(xyz), self.nm, 3, 3))
        q = (1-t)/(2*self.b)
        product_jets = self._focus_product_jets(xyz) if self.focus_order is not None else None
        if self.focus_powers[0]:
            power = self.focus_powers[0]
            D, dD, ddD = product_jets
            value[:,0] = D**(-power)
            grad[:,0] = (-power*value[:,0]/D)[:,None]*dD
            hess[:,0] = ((-power*value[:,0]/D)[:,None,None]*ddD
                +(power*(power+1)*value[:,0]/D**2)[:,None,None]*dD[:,:,None]*dD[:,None,:])
        for k, mode in enumerate(self.modes[1:], 1):
            m = abs(mode)
            exponent = self.exponents[k]
            a = q**exponent
            at = -exponent*q**(exponent-1)/(2*self.b)
            att = np.zeros_like(q) if exponent == 1 else exponent*(exponent-1)*q**(exponent-2)/(4*self.b**2)
            ag = at[:, None]*gt
            ah = at[:, None, None]*ht+att[:, None, None]*gt[:, :, None]*gt[:, None, :]
            p = z**m
            pg = m*z[:, None]**(m-1)*ez[None, :]
            ph = np.zeros((len(xyz), 3, 3), dtype=complex) if m == 1 else m*(m-1)*z[:, None, None]**(m-2)*ez[None, :, None]*ez[None, None, :]
            v = a*p
            g = a[:, None]*pg+p[:, None]*ag
            h = a[:, None, None]*ph+p[:, None, None]*ah+ag[:, :, None]*pg[:, None, :]+pg[:, :, None]*ag[:, None, :]
            power = self.focus_powers[k]
            if power:
                D, dD, ddD = product_jets
                factor = D**(-power)
                dfactor = (-power*factor/D)[:, None]*dD
                hfactor = ((-power*factor/D)[:, None, None]*ddD
                           +(power*(power+1)*factor/D**2)[:, None, None]*dD[:, :, None]*dD[:, None, :])
                h = factor[:, None, None]*h+v[:, None, None]*hfactor+dfactor[:, :, None]*g[:, None, :]+g[:, :, None]*dfactor[:, None, :]
                g = factor[:, None]*g+v[:, None]*dfactor
                v = factor*v
            part = np.real if mode > 0 else np.imag
            value[:, k], grad[:, k], hess[:, k] = np.sqrt(2)*part(v), np.sqrt(2)*part(g), np.sqrt(2)*part(h)
        return value, grad, hess

    def _focus_product_jets(self, xyz):
        """D=r_plus*r_minus/b^2 and analytic Cartesian jets, no subtraction."""
        values, gradients, hessians = [], [], []
        for focus in self.foci:
            displacement = xyz - focus
            radius = np.linalg.norm(displacement, axis=-1)
            if np.any(radius == 0):
                raise ValueError("focus factors are undefined exactly at a puncture")
            normal = displacement/radius[:, None]
            values.append(radius);gradients.append(normal)
            hessians.append((np.eye(3)-normal[:, :, None]*normal[:, None, :])/radius[:, None, None])
        a, b = values; da, db = gradients; ha, hb = hessians
        D = (a*b)/self.b**2
        dD = (a[:, None]*db+b[:, None]*da)/self.b**2
        ddD = (a[:, None, None]*hb+b[:, None, None]*ha+da[:, :, None]*db[:, None, :]+db[:, :, None]*da[:, None, :])/self.b**2
        if self.focus_denominator == 'rational':
            inv = 1./(1.+D)
            f1 = inv*inv
            f2 = -2.*f1*inv
            return (D*inv, f1[:, None]*dD,
                    f1[:, None, None]*ddD+f2[:, None, None]*dD[:, :, None]*dD[:, None, :])
        return D, dD, ddD

    def _checked(self, coefficients):
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape[:3] != self.coefficient_shape:
            raise ValueError(f"coefficient leading shape must be {self.coefficient_shape}")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("coefficients must be finite")
        return coefficients, coefficients.shape[3:]

    def _partials(self, coefficients):
        c, _ = self._checked(coefficients)
        c = c.reshape(self.coefficient_shape+(-1,))
        # Difference form annihilates constants exactly in each direction.
        ct = np.einsum("ij,jkmc->ikmc", self.Ds, c-c[:1], optimize=False)
        ce = np.einsum("jk,ikmc->ijmc", self.Dz, c-c[:, :1], optimize=False)
        ctt = np.einsum("ij,jkmc->ikmc", self.Dss, c-c[:1], optimize=False)
        cee = np.einsum("jk,ikmc->ijmc", self.Dzz, c-c[:, :1], optimize=False)
        cte = np.einsum("ij,jkmc->ikmc", self.Ds, ce-ce[:1], optimize=False)
        return c, ct, ce, ctt, cte, cee

    coefficient_partials = _partials

    @staticmethod
    def _assemble(partials, coordinate, basis, trailing, derivative_order=2):
        if cpu.enabled():
            return cpu.assemble(partials, coordinate, basis, trailing, order=derivative_order)
        _, _, gt, ge, ht, he = coordinate
        bv, bg, bh = basis
        n, nm, nc = partials[0].shape
        value, grad, hess = np.zeros((n, nc)), np.zeros((n, nc, 3)), np.zeros((n, nc, 3, 3))
        for m in range(nm):
            p, pt, pe, ptt, pte, pee = (a[:, m] for a in partials)
            pg = pt[:, :, None]*gt[:, None, :]+pe[:, :, None]*ge[:, None, :]
            value += bv[:, m, None]*p
            grad += bv[:, m, None, None]*pg+p[:, :, None]*bg[:, m, None]
            if derivative_order == 2:
                ph = (pt[:, :, None, None]*ht[:, None]+pe[:, :, None, None]*he[:, None]
                      +ptt[:, :, None, None]*(gt[:, :, None]*gt[:, None, :])[:, None]
                      +pee[:, :, None, None]*(ge[:, :, None]*ge[:, None, :])[:, None]
                      +pte[:, :, None, None]*(gt[:, :, None]*ge[:, None, :]+ge[:, :, None]*gt[:, None, :])[:, None])
                hess += (bv[:, m, None, None, None]*ph+p[:, :, None, None]*bh[:, m, None]
                         +bg[:, m, None, :, None]*pg[:, :, None, :]+pg[:, :, :, None]*bg[:, m, None, None, :])
        out = {"values": value.reshape((n,)+trailing), "gradient": grad.reshape((n,)+trailing+(3,))}
        if derivative_order == 2: out['hessian'] = hess.reshape((n,)+trailing+(3,3))
        return out

    def field_jets(self, coefficients):
        """Physical Cartesian jets on all collocation points; no projection."""
        c, trailing = self._checked(coefficients)
        if cpu.enabled():
            return cpu.assemble(self._partials(c), self._coordinates, self._basis,
                                trailing, repeat=self.nphi)
        partials = [np.repeat(a[:, :, None], self.nphi, axis=2).reshape(self.npoints, self.nm, -1) for a in self._partials(c)]
        return self._assemble(partials, self._coordinates, self._basis, trailing)

    def evaluate(self, coefficients):
        c, trailing = self._checked(coefficients)
        c = c.reshape(self.coefficient_shape+(-1,))
        basis = self._basis[0].reshape(self.point_shape+(self.nm,))
        values = np.einsum("ijkm,ijmc->ijkc", basis, c, optimize=False)
        return values.reshape((self.npoints,)+trailing)

    def project(self, values):
        """Fourier transform of physical rows, WITHOUT dividing axis factors.

        This maps residual rows into the coefficient ordering; it is not the
        inverse of evaluate.  Use fit_values for a physical field's unknowns.
        """
        v = np.asarray(values, dtype=float)
        if v.shape[0] != self.npoints:
            raise ValueError("physical values need npoints as their first axis")
        trailing = v.shape[1:]
        v = v.reshape(self.point_shape+(-1,))
        anchor = v[:, :, 0]
        c = np.einsum("km,ijkc->ijmc", self.fourier/self.nphi, v-anchor[:, :, None], optimize=False)
        c[:, :, 0] += anchor
        return c.reshape(self.coefficient_shape+trailing)

    def fit_values(self, values):
        """Convert physical values into modal P; use cautiously near axes."""
        c = self.project(values)
        factor = self.mode_factors
        return c/factor.reshape(factor.shape+(1,)*(c.ndim-3))

    def inverse_project(self, residual_coefficients):
        """Evaluate physical Fourier rows; inverse on the retained subspace.

        With azimuthal oversampling, project(inverse_project(c)) == c, while
        inverse_project(project(v)) intentionally removes unresolved modes.
        There is no axis regularity factor in this residual-row operation.
        """
        c, trailing = self._checked(residual_coefficients)
        values = np.einsum("km,ijmc->ijkc", self.fourier, c.reshape(self.coefficient_shape+(-1,)), optimize=False)
        return values.reshape((self.npoints,)+trailing)

    def plan(self, xyz):
        """Cache an interface-sized arbitrary point set for repeated sampling."""
        return ProlateSamplingPlan(self, xyz)

    def sample(self, coefficients, xyz, chunk_size=1024, partials=None, derivative_order=2):
        """Cartesian jets with bounded memory and optional fixed-state cache.

        ``partials=coefficient_partials(coefficients)`` can be reused across
        arbitrary point sets for a fixed solved state. Refresh it whenever
        the coefficients change; no implicit mutable state cache is used.
        """
        c, trailing = self._checked(coefficients)
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
            raise ValueError("sample points must be finite with shape (n,3)")
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if derivative_order not in (1,2): raise ValueError('derivative order must be 1 or 2')
        if partials is None:
            partials = self._partials(c)
        output = {"values": np.empty((len(xyz),)+trailing), "gradient": np.empty((len(xyz),)+trailing+(3,)),
                  "hessian": np.empty((len(xyz),)+trailing+(3, 3))}
        if derivative_order == 1: del output['hessian']
        for start in range(0, len(xyz), chunk_size):
            rows = slice(start, start+chunk_size)
            part = self.plan(xyz[rows]).from_partials(partials, trailing, derivative_order)
            for key in output:
                output[key][rows] = part[key]
        return output

    def outer_values(self, coefficients):
        """Values on the exact outer spheroid, preserving component axes."""
        c, trailing = self._checked(coefficients)
        endpoint = np.einsum("i,ijmc->jmc", self.outer_weights, c.reshape(self.coefficient_shape+(-1,)), optimize=False)
        q = np.sqrt(self.tmax*(1-self.eta**2))
        basis = self.fourier[None, :, :]*q[:, None, None]**np.array(self.exponents)[None, None, :]
        product = ((1+self.tmax)/(1-self.tmax))**2-self.eta**2
        basis /= self._eval_focus_denom(product)[:, None, None]**np.array(self.focus_powers)[None, None, :]
        endpoint_values = np.einsum("jkm,jmc->jkc", basis, endpoint, optimize=False)
        return endpoint_values.reshape((len(self.outer_xyz),)+trailing)

    def replace_outer_rows(self, residual, coefficients, outer_values):
        """Replace one radial root plane with exact-surface Dirichlet tau rows."""
        c, trailing = self._checked(coefficients)
        r = np.array(residual, dtype=float, copy=True)
        if r.shape != (self.npoints,)+trailing:
            raise ValueError("residual physical point/component shape mismatch")
        outer_values = np.asarray(outer_values, dtype=float)
        if outer_values.shape != (len(self.outer_xyz),)+trailing:
            raise ValueError("outer values point/component shape mismatch")
        r.reshape(self.point_shape+(-1,))[-1] = (self.outer_values(c)-outer_values).reshape(len(self.eta), self.nphi, -1)
        return r

    def _build_preconditioner(self, order):
        nt, ne, _ = self.coefficient_shape
        dt, dtt = _finite_difference(self.t)
        de, dee = _finite_difference(self.eta)
        it, ie = sparse.eye(nt), sparse.eye(ne)
        exponent = self.exponents[self.modes.index(order)]
        radial = (sparse.diags(self.t*(1-self.t)**2)@dtt+sparse.diags((exponent+1)*(1-self.t)**2)@dt
                  +sparse.diags((exponent**2-order**2)*(1-self.t)**2/(4*self.t)))
        polar = (sparse.diags(1-self.eta**2)@dee+sparse.diags(-2*(exponent+1)*self.eta)@de
                 +sparse.diags((exponent**2-order**2)/(1-self.eta**2)))
        operator = sparse.kron(radial, ie)+sparse.kron(it, polar)-exponent*(exponent+1)*sparse.eye(nt*ne)
        xi = (1+self.t)/(1-self.t)
        q = np.sqrt(self.t[:, None]*(1-self.eta[None, :]**2))
        scale = q**exponent/(self.b**2*(xi[:, None]**2-self.eta[None, :]**2))
        operator = (sparse.diags(scale.reshape(-1))@operator).tolil()
        power = self.focus_powers[self.modes.index(order)]
        if power:
            product = (xi[:, None]-self.eta[None, :])*(xi[:, None]+self.eta[None, :])
            # Differentiate the known singular focus factor analytically.
            # Finite differences act only on P. Applying the old FD matrix
            # to D**(-p)*P gives a badly inconsistent near-focus inverse.
            t, eta = self.t[:, None], self.eta[None, :]
            At, Ae = t*(1-t)**2, 1-eta**2
            Bt, Be = (exponent+1)*(1-t)**2, -2*(exponent+1)*eta
            Dt = 4*xi[:, None]/(1-t)**2
            Dtt = 8/(1-t)**4+8*xi[:, None]/(1-t)**3
            De = -2*eta
            Dee = -2.
            if self.focus_denominator == 'rational':
                inv = 1./(1.+product)
                f1 = inv*inv
                f2 = -2.*f1*inv
                D_eff = product*inv
                Dt_eff = f1*Dt
                Dtt_eff = f1*Dtt+f2*Dt*Dt
                De_eff = f1*De
                Dee_eff = f1*Dee+f2*De*De
            else:
                D_eff, Dt_eff, Dtt_eff, De_eff, Dee_eff = product, Dt, Dtt, De, Dee
            ft, fe = -power*Dt_eff/D_eff, -power*De_eff/D_eff
            ftt = power*(power+1)*(Dt_eff/D_eff)**2-power*Dtt_eff/D_eff
            fee = power*(power+1)*(De_eff/D_eff)**2-power*Dee_eff/D_eff
            factor = D_eff**(-power)
            new_scale = scale*factor
            operator = (sparse.diags(factor.reshape(-1))@operator
                        +sparse.diags((new_scale*2*At*ft).reshape(-1))@sparse.kron(dt,ie)
                        +sparse.diags((new_scale*2*Ae*fe).reshape(-1))@sparse.kron(it,de)
                        +sparse.diags((new_scale*(At*ftt+Bt*ft+Ae*fee+Be*fe)).reshape(-1))).tolil()
        for j in range(ne):
            row = (nt-1)*ne+j
            operator.rows[row] = list(np.arange(nt)*ne+j)
            outer_factor = (self.tmax*(1-self.eta[j]**2))**(.5*exponent)
            outer_factor /= self._eval_focus_denom(((1+self.tmax)/(1-self.tmax))**2-self.eta[j]**2)**power
            operator.data[row] = list(self.outer_weights*outer_factor)
        if order in self._focus_functionals:
            weights = self._focus_functionals[order]*self._focus_scales[order][:,None,None]
            for index, functional in zip(self._focus_indices[order], weights):
                row = index[0]*ne+index[1]
                operator.rows[row] = list(range(nt*ne))
                operator.data[row] = list(functional.ravel())
        return splu(operator.tocsc())

    def laplacian_preconditioner(self, residual_coefficients):
        """Sparse modal flat-Laplacian inverse for physical Fourier PDE/tau rows.

        This is a preconditioner, not the spectral constraint operator.  It
        has no symmetry reduction and caches one sparse factor per |m|.
        """
        r, trailing = self._checked(residual_coefficients)
        r = r.reshape(self.coefficient_shape+(-1,))
        out = np.empty_like(r)
        for k, mode in enumerate(self.modes):
            m = abs(mode)
            if m not in self._preconditioners:
                self._preconditioners[m] = self._build_preconditioner(m)
            out[:, :, k] = self._preconditioners[m].solve(r[:, :, k].reshape(-1, r.shape[-1])).reshape(r.shape[0], r.shape[1], -1)
        return out.reshape(self.coefficient_shape+trailing)


class ProlateSamplingPlan:
    """Reusable value-only and complete-jet interpolation on a finite patch."""

    def __init__(self, grid, xyz, shared=None):
        self.grid = grid
        self.xyz = np.asarray(xyz, dtype=float).copy()
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or not np.all(np.isfinite(self.xyz)):
            raise ValueError("sample points must be finite with shape (n,3)")
        self.coordinate = grid._coordinate_jets(self.xyz) if shared is None else shared.coordinate
        s, z = self.coordinate[:2]
        if np.any(s < -2e-14) or np.any(s > 1+2e-14) or np.any(np.abs(z)>1+2e-14):
            raise ValueError("sample lies outside the finite prolate patch")
        if shared is None:
            wt, we = _interpolation(grid.radial_coordinate, grid.tw, s), _interpolation(grid.polar_coordinate, grid.ew, z)
            self.rows = (wt[:, :, None]*we[:, None, :]).reshape(len(self.xyz), -1)
        else:
            self.rows = shared.rows
        self.basis = grid._basis_jets(self.xyz, self.coordinate)

    def _interpolate(self, a, anchored=False):
        c = a.reshape(-1, a.shape[-2], a.shape[-1])
        if anchored:
            anchor = c[0]
            return anchor+np.einsum("pi,imc->pmc", self.rows, c-anchor, optimize=True)
        return np.einsum("pi,imc->pmc", self.rows, c, optimize=True)

    def values(self, coefficients, partials=None):
        c, trailing = self.grid._checked(coefficients)
        c = c.reshape(self.grid.coefficient_shape+(-1,)) if partials is None else partials[0]
        modal = self._interpolate(c, anchored=True)
        result = np.einsum("pm,pmc->pc", self.basis[0], modal, optimize=False)
        return result.reshape((len(self.xyz),)+trailing)

    def from_partials(self, partials, trailing=(), derivative_order=2):
        """Sample a fixed state's six cached meridional coefficient arrays."""
        if len(partials) != 6:
            raise ValueError("six meridional partial arrays are required")
        nc = int(np.prod(trailing)) if trailing else 1
        shape = self.grid.coefficient_shape+(nc,)
        if any(np.shape(a) != shape for a in partials):
            raise ValueError(f"cached partial arrays must have shape {shape}")
        if derivative_order not in (1,2): raise ValueError('derivative order must be 1 or 2')
        selected = partials if derivative_order == 2 else partials[:3]
        evaluated = [self._interpolate(a, anchored=(k == 0)) for k, a in enumerate(selected)]
        if derivative_order == 1: evaluated += [evaluated[0]]*3
        return self.grid._assemble(evaluated, self.coordinate, self.basis, trailing, derivative_order)

    def field_jets(self, coefficients, partials=None):
        c, trailing = self.grid._checked(coefficients)
        if partials is None:
            partials = self.grid._partials(c)
        return self.from_partials(partials, trailing)

    sample = field_jets
    __call__ = field_jets
