"""Coupled finite-prolate/spherical curved-CTT initial-data solver.

The inner spheroid includes both puncture limits. Two overlapping Dirichlet
interfaces join it to the outer shells; both patches solve the same vacuum
equations throughout their overlap. Nothing is excised or spherically
averaged in the residual. Angular averages are used only in preconditioning.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres

from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_solver import SolveFailure


def build_binary_problem(configuration, sampling_only=False):
    """Reconstruct a problem from the complete, versioned run configuration."""
    from hyperboloidal_prolate import ProlatePunctureGrid
    from hyperboloidal_grid import SphericalChebyshevGrid
    from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
    from hyperboloidal_parameter_control import binary_seed_data
    from hyperboloidal_reference import SchwarzschildReference
    holes, momenta, orbit = binary_seed_data(configuration)
    ref_cfg = configuration.get('reference')
    reference = SchwarzschildReference(**ref_cfg) if ref_cfg else SchwarzschildReference()
    free_cfg = dict(configuration.get('free_data', {}))
    orbital_source = free_cfg.pop('orbital_source', 'by-curved')
    free_momenta = momenta if orbital_source in ('by-curved', 'bowen-york') else None
    free = HiSpIDHyperboloidalFreeData(holes=holes, reference=reference,
        orbital_source=orbital_source, orbital_momenta=free_momenta, **free_cfg)
    free.orbit = orbit
    core_free = free
    if configuration.get('core_log_profile') is not None:
        settings = dict(free_cfg)
        settings['log_profile'] = configuration['core_log_profile']
        core_free = HiSpIDHyperboloidalFreeData(holes=holes, reference=free.reference,
            orbital_source=orbital_source, orbital_momenta=free_momenta, **settings)
        core_free.orbit = orbit
    f0 = np.asarray(holes[0].center, dtype=float) * free.k
    f1 = np.asarray(holes[1].center, dtype=float) * free.k
    sep = f0 - f1
    sep_norm = float(np.linalg.norm(sep))
    if not np.isfinite(sep_norm) or sep_norm <= 0.0:
        raise ValueError('binary puncture centers must be distinct and finite')
    b = 0.5 * sep_norm
    center = 0.5 * (f0 + f1)
    e_x = sep / sep_norm
    if np.allclose(e_x, [1.0, 0.0, 0.0], atol=1.0e-15) and np.allclose(center, 0.0, atol=1.0e-15):
        frame = np.eye(3, dtype=float)
    else:
        ref = np.array([0.0, 0.0, 1.0]) if abs(e_x[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e_y = np.cross(ref, e_x)
        e_y /= np.linalg.norm(e_y)
        e_z = np.cross(e_x, e_y)
        frame = np.column_stack((e_x, e_y, e_z))
    core_config = dict(configuration.get('core', {}))
    low_mode_fields = core_config.pop('low_mode_fields', 'all')
    if low_mode_fields not in ('all', 'vector'):
        raise ValueError('low_mode_fields must be all or vector')
    core = ProlatePunctureGrid(b, center=center, frame=frame, **core_config)
    if low_mode_fields == 'vector':
        if not core.constrained_low_modes:
            raise ValueError('vector-only low modes require constrained_low_modes=true')
        from hyperboloidal_binary_core import ComponentwiseProlateGrid
        scalar_config = dict(core_config, constrained_low_modes=False)
        scalar = ProlatePunctureGrid(b, center=center, frame=frame, **scalar_config)
        core = ComponentwiseProlateGrid(scalar, core)
    shell_config = dict(configuration.get('shell', {}))
    shell_config.setdefault('radial_bounds', [.4, .45, .60, free.reference.r0,
        free.reference.r_omega, .83, .9, .94, .97, 1.])
    exterior = SphericalChebyshevGrid(**shell_config)
    cls = BinaryCTTRepresentation if sampling_only else BinaryHyperboloidalCTT
    return cls(core, exterior, free, core_free_data=core_free)


def operator_data(free):
    return dict(h=free['h'], dh=free['dh'], ddh=free['ddh'], R=free['R'],
                omega=free['omega'], grad_omega=free['domega'], hess_omega=free['ddomega'],
                K=free['K'], grad_K=free['dK'], M_cov=free['M_cov'], dM_cov=free['dM_cov'],
                div_M=free['divM'])


def add_fixed_fields(jets, free, homogeneous=False):
    v, d, h = (np.array(jets[k], copy=True) for k in ('values', 'gradient', 'hessian'))
    if not homogeneous:
        v[..., 0] += free['phi0']; d[..., 0, :] += free['dphi0']; h[..., 0, :, :] += free['ddphi0']
        v[..., 1:] += free['W0']; d[..., 1:, :] += free['dW0']; h[..., 1:, :, :] += free['ddW0']
    return v, d, h


def outer_chart_jets(jets, free, mask, homogeneous=False, L=3.0):
    """Replace only the last-domain scalar by phi=1+(L*Omega)^3*w."""
    v, d, h = add_fixed_fields(jets, free, homogeneous)
    o = L * free['omega'][mask]
    go = L * free['domega'][mask]
    ho = L * free['ddomega'][mask]
    w, dw, ddw = jets['values'][mask, 0], jets['gradient'][mask, 0], jets['hessian'][mask, 0]
    v[mask, 0] = (0 if homogeneous else 1)+o**3*w
    d[mask, 0] = o[:, None]**3*dw+3*(o**2*w)[:, None]*go
    h[mask, 0] = o[:, None, None]**3*ddw
    h[mask, 0] += 3*o[:, None, None]**2*(go[:, :, None]*dw[:, None, :]+dw[:, :, None]*go[:, None, :])
    h[mask, 0] += w[:, None, None]*(6*o[:, None, None]*go[:, :, None]*go[:, None, :]+3*o[:, None, None]**2*ho)
    return v, d, h


class BinaryCTTRepresentation:
    """Grids and analytic free data, without collocation operators/factors.

    Sampling a frozen solution needs this representation, not an elliptic
    problem. Keep construction shared so its geometry cannot silently diverge.
    """

    def __init__(self, core, exterior, free_data, core_free_data=None):
        from hyperboloidal_spherical_patch import SphericalPatch
        self.core, self.exterior, self.free_data = core, exterior, free_data
        self.core_free_data = free_data if core_free_data is None else core_free_data
        self.shell = SphericalPatch(exterior)
        foci_r_max = float(np.max(np.linalg.norm(core.foci, axis=1)))
        outer_r_max = float(core.max_outer_radius)
        if (not foci_r_max < exterior.r[0] < core.inner_safe_radius or
                not outer_r_max < exterior.r[-1] or exterior.r[-1] != 1):
            raise ValueError(
                'outer shell and finite prolate patch must strictly overlap '
                f'(foci_r_max={foci_r_max:.6g}, shell_r0={exterior.r[0]:.6g}, '
                f'inner_safe_radius={core.inner_safe_radius:.6g}, outer_r_max={outer_r_max:.6g})'
            )
        if len(exterior.domains) < 2 or exterior.radial_bounds[-2] != .97:
            raise ValueError('use the exact native CMC outer domain [.97,1]')
        self.core_shape = core.coefficient_shape+(4,)
        self.shell_shape = (exterior.nr, exterior.nh, 4)
        self.core_size = int(np.prod(self.core_shape))
        self.size = self.core_size+int(np.prod(self.shell_shape))

    def unpack(self, vector):
        v = np.asarray(vector, dtype=float)
        if v.size != self.size or not np.all(np.isfinite(v)):
            raise ValueError('invalid composite coefficient vector')
        return v[:self.core_size].reshape(self.core_shape), v[self.core_size:].reshape(self.shell_shape)

    def pack(self, core, shell):
        return np.concatenate((core.ravel(), shell.ravel()))


class BinaryHyperboloidalCTT(BinaryCTTRepresentation):
    """Four coupled fields with exact outer chart and analytic puncture split."""

    def __init__(self, core, exterior, free_data, core_free_data=None):
        super().__init__(core, exterior, free_data, core_free_data)
        self.cf = self.core_free_data.sample(core.xyz)
        self.sf = free_data.sample(exterior.xyz.reshape(-1, 3))
        for free in (self.cf, self.sf):
            if not all(key in free for key in ('W0', 'dW0', 'ddW0')):
                raise ValueError('binary free data must provide the explicit puncture vector split')
        self.cop = CurvedCTTOperator(operator_data(self.cf))
        self.sop = CurvedCTTOperator(operator_data(self.sf))
        self.L = float(getattr(getattr(free_data, 'reference', None), 'L', 3.0))
        self.outer_mask = np.repeat(np.arange(exterior.nr) >= exterior.domains[-1].start, exterior.na)
        collar = self.outer_mask
        xcollar = exterior.xyz.reshape(-1, 3)[collar]
        rcollar = np.linalg.norm(xcollar, axis=1)
        L = self.L
        if (np.max(abs(self.sf['h'][collar]-np.eye(3))) > 1e-14 or
                np.max(abs(self.sf['dh'][collar])) > 1e-14 or
                np.max(abs(self.sf['ddh'][collar])) > 1e-14 or
                np.max(abs(self.sf['R'][collar])) > 1e-14 or
                np.max(abs(self.sf['K'][collar]+3.0/L)) > 1e-14 or
                np.max(abs(self.sf['dK'][collar])) > 1e-14 or
                np.max(abs(self.sf['omega'][collar]-(1-rcollar**2)/(2*L))) > 2e-14 or
                np.max(abs(self.sf['domega'][collar]+xcollar/L)) > 2e-14 or
                np.max(abs(self.sf['ddomega'][collar]+np.eye(3)/L)) > 2e-14 or
                np.max(abs(self.sf['phi0'][collar]-1)) > 1e-14 or
                np.max(abs(self.sf['dphi0'][collar])) > 1e-14 or
                np.max(abs(self.sf['ddphi0'][collar])) > 1e-14):
            raise ValueError(f'stable outer chart requires an exactly flat, K={-3.0/L} collar')
        self.core_to_shell_points = exterior.xyz[0].copy()
        self.core_to_shell_plan = core.plan(self.core_to_shell_points)
        self.shell_to_core_plan = self.shell.plan(core.outer_xyz)
        self._core_split_offset = np.zeros((len(core.outer_xyz), 4))
        self._shell_split_offset = np.zeros((exterior.nh, 4))
        if self.core_free_data is not free_data:
            # Match TOTAL fields even when analytic splits differ by patch.
            # Only phi0/W0 may differ; the geometry and PDE must be shared.
            def split_delta(points):
                cfree, sfree = self.core_free_data.sample(points), free_data.sample(points)
                for key in ('h', 'dh', 'ddh', 'R', 'M_cov', 'dM_cov', 'divM', 'K', 'dK',
                            'omega', 'domega', 'ddomega'):
                    if not np.array_equal(cfree[key], sfree[key]):
                        raise ValueError('patch-specific analytic splits must share identical physical free data')
                return np.column_stack((cfree['phi0']-sfree['phi0'], cfree['W0']-sfree['W0']))
            self._core_split_offset = -split_delta(core.outer_xyz)
            self._shell_split_offset = exterior.project_angular(split_delta(self.core_to_shell_points))
        # Fixed positive weights commute with the residual's Fourier transform.
        # They are prescribed meridional/radial averages, never iterate weights.
        cphi = self.cf['phi0'].reshape(core.point_shape).mean(axis=-1)
        co = self.cf['omega'].reshape(core.point_shape).mean(axis=-1)
        self.cweights = np.empty(core.coefficient_shape[:2]+(1, 4))
        self.cweights[..., 0, 0] = cphi**-5
        self.cweights[..., 0, 1:] = (co**3*cphi**-6)[..., None]
        self.cweights[-1] = 1
        if getattr(core, 'constrained_low_modes', False):
            # Puncture regularity is a homogeneous coefficient condition,
            # not a physical PDE row suppressed by the singular seed phi.
            self.cweights = np.broadcast_to(self.cweights, self.core_shape).copy()
            rows = self.cweights[core.constraint_row_mask].copy()
            rows[:, getattr(core, 'constrained_components', (0, 1, 2, 3))] = 1.
            self.cweights[core.constraint_row_mask] = rows
        sp = self.sf['phi0'].reshape(exterior.nr, exterior.na).mean(axis=-1)
        so = self.sf['omega'].reshape(exterior.nr, exterior.na)[:, 0]
        self.sweights = np.empty((exterior.nr, 1, 4))
        self.sweights[:, 0, 0] = sp**-5
        self.sweights[:, 0, 1:] = (np.where(so > 0, so, 1.)**3*sp**-6)[:, None]
        self.sweights[list(exterior.boundary_row_indices)] = 1
        self.sweights[exterior.domains[-1], 0, 0] = 1
        self.cpde = np.ones(core.point_shape, dtype=bool); self.cpde[-1] = False
        self.spde = np.repeat(exterior.interior_rows, exterior.na)

    def unpack(self, vector):
        v = np.asarray(vector, dtype=float)
        if v.size != self.size or not np.all(np.isfinite(v)):
            raise ValueError('invalid composite coefficient vector')
        return v[:self.core_size].reshape(self.core_shape), v[self.core_size:].reshape(self.shell_shape)

    def pack(self, core, shell):
        return np.concatenate((core.ravel(), shell.ravel()))

    def _shell_boundary(self, residual, c, s, homogeneous=False):
        g = self.exterior
        out = g.boundary_rows(residual, s)
        inner = self.core_to_shell_plan.values(c)
        out[0] = s[0]-g.project_angular(inner)
        if not homogeneous:
            out[0] -= self._shell_split_offset
        left, right = g.interfaces[-1]
        o, op = self.L * self.sf['omega'].reshape(g.nr, g.na)[right, 0], -g.r[right]
        d = g.radial_derivative(s)
        out[left, :, 0] = s[left, :, 0]-o**3*s[right, :, 0]
        out[right, :, 0] = d[left, :, 0]-o**3*d[right, :, 0]-3*o**2*op*s[right, :, 0]
        out[-1, :, 0] = d[-1, :, 0]+3*s[-1, :, 0]
        return out

    def _core_boundary(self, residual, c, s, homogeneous=False):
        target = self.shell_to_core_plan.values(s)
        if not homogeneous:
            target = target+self._core_split_offset
        return self.core.replace_outer_rows(residual, c, target)

    def _core_project(self, residual, coefficients):
        rows = self.core.project(residual)
        if getattr(self.core, 'constrained_low_modes', False):
            rows = self.core.apply_focus_rows(rows, coefficients)
        return rows

    def _outer_equation(self, values, raw_jets, fields, direction=None, cross=None):
        t = self.outer_mask
        L = self.L
        inv_L4 = 1.0 / (L ** 4)
        o, go = L * self.sf['omega'][t], L * self.sf['domega'][t]
        w = raw_jets['values'][t, 0]
        gw, hw = raw_jets['gradient'][t, 0], raw_jets['hessian'][t, 0]
        p, a2 = fields['phi'][t], fields['A2'][t]
        if direction is None:
            H = o*np.trace(hw, axis1=-2, axis2=-1)+5*np.sum(go*gw, axis=-1)-15*w
            H += o**2*(a2*inv_L4/(8*p**7)-7.5*w*w-7.5*o**3*w**3-3.75*o**6*w**4-.75*o**9*w**5)
        else:
            dw = direction['values'][t, 0]
            dgw, dhw = direction['gradient'][t, 0], direction['hessian'][t, 0]
            potential = -15-15*o**2*w-22.5*o**5*w*w-15*o**8*w**3-3.75*o**11*w**4
            potential -= 7*o**5*a2*inv_L4/(8*p**8)
            H = o*np.trace(dhw, axis1=-2, axis2=-1)+5*np.sum(go*dgw, axis=-1)+potential*dw
            H += o**2*cross[t]*inv_L4/(4*p**7)
        values[t, 0] = H

    def residual(self, vector, return_fields=False, scaled=True):
        c, s = self.unpack(vector)
        cj, sj = self.core.field_jets(c), self.shell.field_jets(s)
        cv, cd, ch = add_fixed_fields(cj, self.cf)
        sv, sd, sh = outer_chart_jets(sj, self.sf, self.outer_mask, L=self.L)
        cr, cf = self.cop.residual(cv, cd, ch, return_fields=True)
        sr, sf = self.sop.residual(sv, sd, sh, return_fields=True)
        self._outer_equation(sr, sj, sf)
        cb = self._core_boundary(cr, c, s)
        rc = self._core_project(cb, c)
        rs = self.exterior.project(sr.reshape(self.exterior.nr, self.exterior.na, 4))
        rs = self._shell_boundary(rs, c, s)
        if scaled:
            rc *= self.cweights; rs *= self.sweights
        result = self.pack(rc, rs)
        fields = dict(cjets=cj, sjets=sj, cv=cv, cd=cd, ch=ch, sv=sv, sd=sd, sh=sh,
                      cf=cf, sf=sf, cr=cr, sr=sr, cb=cb, shell_boundary=rs/self.sweights if scaled else rs)
        return (result, fields) if return_fields else result

    def jvp(self, vector, direction, fields=None):
        if fields is None:
            _, fields = self.residual(vector, return_fields=True)
        dc, ds = self.unpack(direction)
        cj, sj = self.core.field_jets(dc), self.shell.field_jets(ds)
        cv, cd, ch = add_fixed_fields(cj, self.cf, homogeneous=True)
        sv, sd, sh = outer_chart_jets(sj, self.sf, self.outer_mask, homogeneous=True, L=self.L)
        cr = self.cop.jvp(fields['cv'], fields['cd'], fields['ch'], cv, cd, ch, fields=fields['cf'])
        sr, cross = self.sop.jvp(fields['sv'], fields['sd'], fields['sh'], sv, sd, sh,
                                fields=fields['sf'], return_intermediates=True)
        self._outer_equation(sr, fields['sjets'], fields['sf'], direction=sj, cross=cross)
        rc = self._core_project(self._core_boundary(cr, dc, ds, homogeneous=True), dc)*self.cweights
        rs = self.exterior.project(sr.reshape(self.exterior.nr, self.exterior.na, 4))
        rs = self._shell_boundary(rs, dc, ds, homogeneous=True)*self.sweights
        return self.pack(rc, rs)

    def physical_residual_norms(self, vector, fields=None):
        if fields is None:
            _, fields = self.residual(vector, return_fields=True)
        ch, cm = self.cop.physical_constraints(fields['cr'], fields['cf']['phi'])
        sr = fields['sr'].copy()
        sr[self.outer_mask, 0] *= (self.L * self.sf['omega'][self.outer_mask])**4 / (self.L**2)
        sh, sm = self.sop.physical_constraints(sr, fields['sf']['phi'])
        cp = self.cpde.ravel()
        boundary_c = fields['cb'].reshape(self.core.point_shape+(4,))[-1]
        boundary_s = fields['shell_boundary'][list(self.exterior.boundary_row_indices)]
        return dict(physical_H_linf=float(max(np.max(abs(ch[cp])), np.max(abs(sh[self.spde])))),
                    physical_M_covector_linf=float(max(np.max(abs(cm[cp])), np.max(abs(sm[self.spde])))),
                    boundary_linf=float(max(np.max(abs(boundary_c)), np.max(abs(boundary_s)))))

    def radial_preconditioner(self, vector):
        # Local inverses retain their true boundary rows. Coupling between
        # the overlapping patches is in the global Jacobian, not omitted.
        _, f = self.residual(vector, return_fields=True)
        g = self.exterior
        L_curv = self.L
        inv_L4 = 1.0 / (L_curv ** 4)
        o = self.sf['omega'].reshape(g.nr, g.na)[:, 0]
        op = np.einsum('rai,ai->ra', self.sf['domega'].reshape(g.nr, g.na, 3), g.directions)[:, 0]
        phi = f['sf']['phi'].reshape(g.nr, g.na)
        a2 = f['sf']['A2'].reshape(g.nr, g.na)
        K = self.sf['K'].reshape(g.nr, g.na)
        C = self.sop.C.reshape(g.nr, g.na)
        potential = np.average(C-5*K*K*phi**4/12-7*o[:, None]**6*a2/(8*phi**8), axis=1, weights=g.weights)
        bank = {}
        for ell, _ in g.modes:
            if ell in bank:
                continue
            L = g.Drr+(2/g.r)[:, None]*g.Dr-np.diag(ell*(ell+1)/g.r**2)
            H = o[:, None]**2*L-(o*op)[:, None]*g.Dr+np.diag(potential)
            t = g.domains[-1]; w = f['sjets']['values'][:, 0].reshape(g.nr, g.na)[t]
            ot = L_curv * o[t, None]; opt = L_curv * op[t, None]; pt = phi[t]
            pot = -15-15*ot**2*w-22.5*ot**5*w*w-15*ot**8*w**3-3.75*ot**11*w**4-7*ot**5*a2[t]*inv_L4/(8*pt**8)
            H[t] = ot*L[t]+5*opt*g.Dr[t]
            H[np.arange(g.nr)[t], np.arange(g.nr)[t]] += np.average(pot, axis=1, weights=g.weights)
            matrices = []
            for i, matrix in enumerate((H, L)):
                matrix = matrix.copy(); g.radial_boundary_matrix(matrix, ell)
                if i == 0:
                    left, right = g.interfaces[-1]; oo, dop = L_curv * o[right], L_curv * op[right]
                    matrix[left] = 0; matrix[left, left] = 1; matrix[left, right] = -oo**3
                    matrix[right] = g.Dr[left]-oo**3*g.Dr[right]; matrix[right, right] -= 3*oo**2*dop
                    matrix[-1] = g.Dr[-1]; matrix[-1, -1] += 3
                matrices.append(lu_factor(matrix))
            bank[ell] = matrices
        co = self.cf['omega'].reshape(self.core.point_shape).mean(axis=-1)
        def apply(rhs):
            c, s = self.unpack(rhs)
            c = c/self.cweights
            c = c.copy()
            scalar_scale = np.broadcast_to(co[..., None]**2, self.core.coefficient_shape).copy()
            scalar_scale[-1] = 1.
            if (getattr(self.core, 'constrained_low_modes', False) and
                    0 in getattr(self.core, 'constrained_components', (0, 1, 2, 3))):
                scalar_scale[self.core.constraint_row_mask] = 1.
            c[..., 0] /= scalar_scale
            ci = self.core.laplacian_preconditioner(c)
            s = s/self.sweights
            si = np.empty_like(s)
            for j, (ell, _) in enumerate(g.modes):
                si[:, j, 0] = lu_solve(bank[ell][0], s[:, j, 0])
                si[:, j, 1:] = lu_solve(bank[ell][1], s[:, j, 1:])
            return self.pack(ci, si)
        return LinearOperator((self.size, self.size), matvec=apply, dtype=float)

    def initial_guess(self):
        """Blend only a spherical far-field guess with the two native seeds."""
        def values(x, f):
            r = np.linalg.norm(x, axis=-1)
            ref = self.free_data.reference.sample(np.clip(r, 1e-14, 1.))
            out = np.zeros((len(x), 4))
            scalar_weight = f.get('scalar_weight', f['outer_weight'])
            transition = scalar_weight != 1
            out[transition, 0] = (1-scalar_weight[transition])*(ref['phi'][transition]-1)
            if getattr(self.free_data, 'background_vector', 'none') == 'none':
                out[:, 1:] = x*ref['v'][:, None]
            return out
        c = self.core.fit_values(values(self.core.xyz, self.cf))
        raw = values(self.exterior.xyz.reshape(-1, 3), self.sf)
        # w is initialized to zero; its endpoint is solved by the Robin row.
        raw[self.outer_mask, 0] = 0
        s = self.exterior.project(raw.reshape(self.exterior.nr, self.exterior.na, 4))
        return self.pack(c, s)

    def solve(self, initial, tolerance=1e-9, max_newton=15, max_krylov=300,
              restart=60, monitor=None, linear_backend=None, source=None, stopping='native',
              checkpoint=None, walltime=None, abort=None, linear_monitor=None):
        """Newton/native Krylov solve with bounded work and accepted-state saves.

        The old Schwarzschild solver is unchanged. This uses its fixed-weight
        equations and backtracking policy, but keeps an accepted-state
        checkpoint before each linear solve and permits safe interruption.
        """
        z = np.asarray(initial, dtype=float).reshape(-1).copy()
        if stopping not in ('native', 'physical') or (stopping == 'physical' and source is not None):
            raise ValueError('physical stopping is defined only for unforced vacuum equations')
        source = np.zeros_like(z) if source is None else np.asarray(source).reshape(z.shape)
        history = []; started = time.monotonic()
        def budget():
            if (walltime is not None and time.monotonic()-started > walltime) or (abort is not None and abort()):
                raise SolveFailure('bounded solve interrupted; last accepted state retained', z, history)
        for iteration in range(max_newton+1):
            budget()
            residual, fields = self.residual(z, return_fields=True); residual -= source
            norm, norm2 = float(np.max(abs(residual))), float(np.linalg.norm(residual))
            record = dict(iteration=iteration, residual_linf=norm, residual_l2=norm2, stopping_criterion=stopping)
            accepted = norm < tolerance
            if stopping == 'physical':
                record.update(self.physical_residual_norms(z, fields))
                accepted = max(record[k] for k in ('physical_H_linf', 'physical_M_covector_linf', 'boundary_linf')) < tolerance
            history.append(record)
            if checkpoint is not None:
                checkpoint(z, history)
            if monitor is not None:
                monitor(record.copy())
            if accepted:
                return z, history
            if iteration == max_newton:
                break
            calls = [0]
            def action(d):
                budget(); calls[0] += 1
                if linear_monitor is not None and calls[0] % 50 == 0:
                    linear_monitor(dict(iteration=iteration, operator_calls=calls[0], elapsed_seconds=time.monotonic()-started))
                return self.jvp(z, d, fields)
            inverse = self.radial_preconditioner(z)
            forcing = min(.05, max(1e-9, .01*np.sqrt(norm)))
            if linear_backend is None:
                J = LinearOperator((self.size, self.size), matvec=action, dtype=float)
                count = [0]
                def callback(_):
                    count[0] += 1
                step, status = gmres(J, -residual, M=inverse, rtol=forcing, atol=0,
                    restart=restart, maxiter=max_krylov, callback=callback, callback_type='legacy')
                record['krylov_iterations'] = count[0]
            else:
                step, info = linear_backend.solve(action, inverse.matvec, -residual,
                    forcing*norm2, max_krylov, restart)
                status = info['status']; record.update(info)
            relative = float(np.linalg.norm(action(step)+residual)/norm2)
            record['true_linear_relative_residual'] = relative
            if status or relative > max(1.01*forcing, 1e-8):
                raise SolveFailure(f'linear solve failed: {record}', z, history)
            accepted = False
            for backtrack in range(16):
                budget(); factor = 2.**(-backtrack); trial = z+factor*step
                try:
                    trial_norm = np.linalg.norm(self.residual(trial)-source)
                except ValueError:
                    continue
                if trial_norm < (1-1e-4*factor)*norm2:
                    z = trial; accepted = True; record['step_factor'] = factor
                    break
            if not accepted:
                raise SolveFailure('Newton line search failed', z, history)
        raise SolveFailure('Newton iteration limit reached', z, history)
