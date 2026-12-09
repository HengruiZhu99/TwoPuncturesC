"""Composite all-m controls, with independently manufactured Cartesian data.

These smooth forced controls test the coupled discretization, not puncture
asymptotics, orbital calibration, or vacuum-binary accuracy.
"""
import unittest
import os
from pathlib import Path
import numpy as np

from hyperboloidal_binary_solver import BinaryHyperboloidalCTT
from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_prolate import ProlatePunctureGrid
from hyperboloidal_solver import PunctureKrylov


class Jet:
    """Small independent Cartesian polynomial value/gradient/Hessian algebra."""
    def __init__(self, v, d=None, h=None):
        self.v = np.asarray(v, dtype=float)
        self.d = np.zeros(self.v.shape+(3,)) if d is None else d
        self.h = np.zeros(self.v.shape+(3, 3)) if h is None else h

    def __add__(self, other):
        if not isinstance(other, Jet):
            other = Jet(np.full_like(self.v, other))
        return Jet(self.v+other.v, self.d+other.d, self.h+other.h)
    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, -self.d, -self.h)

    def __sub__(self, other):
        return self+-other

    def __rsub__(self, other):
        return -self+other

    def __mul__(self, other):
        if not isinstance(other, Jet):
            other = Jet(np.full_like(self.v, other))
        return Jet(self.v*other.v, self.d*other.v[:, None]+other.d*self.v[:, None],
                   self.h*other.v[:, None, None]+other.h*self.v[:, None, None]
                   +self.d[:, :, None]*other.d[:, None, :]+other.d[:, :, None]*self.d[:, None, :])
    __rmul__ = __mul__

    def __pow__(self, n):
        out = Jet(np.ones_like(self.v))
        for _ in range(n):
            out = out*self
        return out


def cartesian_fields(points, L=3.0):
    n = len(points)
    x, y, z = [Jet(points[:, i], np.broadcast_to(np.eye(3)[i], (n, 3))) for i in range(3)]
    r2 = x*x+y*y+z*z
    omega_tilde = .5*(1-r2)
    omega_tilde.v[np.abs(omega_tilde.v) < 4e-15] = 0
    omega = omega_tilde * (1.0 / L)
    # Each homogeneous angular polynomial has the radial Robin factor
    # 1-(ell+3)/(ell+5)r^2, so w_r+3w=0 exactly on r=1.
    w = (.012*(1-.6*r2)+.009*x*(1-(2/3)*r2)
         +.011*x*y*(1-(5/7)*r2)+.006*(x*x-y*y)*(1-(5/7)*r2))
    phi = 1+omega_tilde**3*w
    W = [.012*(1-r2)*(x+y*z), -.009*(1-r2)*(y+x*z), .008*(1-r2)*(z+x*y)]
    q = x*y+.3*y*z+.2*x*z
    cutoff = (1-r2*(1/.65**2))**6
    outside = np.sum(points*points, axis=1) >= .65**2
    for array in (cutoff.v, cutoff.d, cutoff.h):
        array[outside] = 0
    f, K = .03*q*cutoff, -3.0/L+.05*q*cutoff
    return omega, phi, W, w, f, K


class SmoothCurvedFreeData:
    def sample(self, points):
        points = np.asarray(points)
        n = len(points)
        omega, _, _, _, f, K = cartesian_fields(points)
        h = np.exp(4*f.v)[:, None, None]*np.eye(3)
        dh = 4*h[..., None]*f.d[:, None, None, :]
        ddh = h[..., None, None]*(4*f.h+16*f.d[:, :, None]*f.d[:, None, :])[:, None, None]
        R = -8*np.exp(-4*f.v)*(np.trace(f.h, axis1=-2, axis2=-1)+np.sum(f.d*f.d, axis=-1))
        return dict(h=h, hinv=np.exp(-4*f.v)[:, None, None]*np.eye(3),
                    dh=dh, ddh=ddh, R=R, omega=omega.v, domega=omega.d, ddomega=omega.h,
                    K=K.v, dK=K.d, M_cov=np.zeros((n, 3, 3)), M_up=np.zeros((n, 3, 3)),
                    dM_cov=np.zeros((n, 3, 3, 3)),
                    divM=np.zeros((n, 3)), phi0=np.ones(n), dphi0=np.zeros((n, 3)), ddphi0=np.zeros((n, 3, 3)),
                    W0=np.zeros((n, 3)), dW0=np.zeros((n, 3, 3)), ddW0=np.zeros((n, 3, 3, 3)))


def independent_source(points, outer_chart_mask=None):
    """Conformal covariance formulas, no solver metric/constraint routine."""
    o, p, W, w, f, K = cartesian_fields(points)
    dw = np.stack([component.d for component in W], axis=1)
    ddw = np.stack([component.h for component in W], axis=1)
    L = dw+dw.swapaxes(-1, -2)-(2/3)*np.trace(dw, axis1=-2, axis2=-1)[:, None, None]*np.eye(3)
    divL = np.trace(ddw, axis1=-2, axis2=-1)+np.einsum("pjij->pi", ddw)/3
    exp = np.exp(-4*f.v)
    lap_phi = exp*(np.trace(p.h, axis1=-2, axis2=-1)+2*np.sum(f.d*p.d, axis=-1))
    lap_o = exp*(np.trace(o.h, axis1=-2, axis2=-1)+2*np.sum(f.d*o.d, axis=-1))
    R = -8*exp*(np.trace(f.h, axis1=-2, axis2=-1)+np.sum(f.d*f.d, axis=-1))
    A2 = np.sum(L*L, axis=(-2, -1))
    H = o.v**2*lap_phi-o.v*exp*np.sum(o.d*p.d, axis=-1)
    H += (.75*exp*np.sum(o.d*o.d, axis=-1)-.5*o.v*lap_o-.125*o.v**2*R)*p.v
    H += -K.v**2*p.v**5/12+o.v**6*A2/(8*p.v**7)
    safe_o = np.where(o.v == 0, 1., o.v)
    M = exp[:, None]*(divL+6*np.einsum("pij,pj->pi", L, f.d)-(2/3)*(p.v**6/safe_o**3)[:, None]*K.d)
    if outer_chart_mask is not None:
        mask = np.asarray(outer_chart_mask)
        L = 3.0
        inv_L4 = 1.0 / (L ** 4)
        om, gom, wm = L * o.v[mask], L * o.d[mask], w.v[mask]
        # Evaluate L^2 * Hreg / (L*Omega)^4 analytically at scri; never divide a small
        # cancellation residual by Omega^4.
        H[mask] = om*np.trace(w.h[mask], axis1=-2, axis2=-1)+5*np.sum(gom*w.d[mask], axis=-1)-15*wm
        H[mask] += om**2*(A2[mask]*inv_L4/(8*p.v[mask]**7)-7.5*wm**2-7.5*om**3*wm**3-3.75*om**6*wm**4-.75*om**9*wm**5)
    return np.column_stack((H, M))


def fixture(radial=18, polar=18, focus_order=None, constrained_low_modes=False,
            core_free_data=None, low_mode_fields='all'):
    core = ProlatePunctureGrid(.2, .5, radial, polar, mmax=2, azimuth_points=9,
                             focus_order=focus_order, constrained_low_modes=constrained_low_modes)
    if low_mode_fields == 'vector':
        from hyperboloidal_binary_core import ComponentwiseProlateGrid
        scalar = ProlatePunctureGrid(.2, .5, radial, polar, mmax=2, azimuth_points=9,
                                    focus_order=focus_order, constrained_low_modes=False)
        core = ComponentwiseProlateGrid(scalar, core)
    shell = SphericalChebyshevGrid((.4, .7, .97, 1.), 12, 2)
    p = BinaryHyperboloidalCTT(core, shell, SmoothCurvedFreeData(), core_free_data=core_free_data)
    def target(points, collar=None, fixed=None):
        _, phi, W, w, _, _ = cartesian_fields(points)
        out = np.column_stack((phi.v-1, *(component.v for component in W)))
        if collar is not None:
            out[collar, 0] = w.v[collar]
        if fixed is not None:
            out[:, 0] -= fixed['phi0']-1.
            out[:, 1:] -= fixed['W0']
        return out
    c = core.fit_values(target(core.xyz, fixed=p.cf))
    s = shell.project(target(shell.xyz.reshape(-1, 3), p.outer_mask).reshape(shell.nr, shell.na, 4))
    exact = p.pack(c, s)
    cr = independent_source(core.xyz)
    cr.reshape(core.point_shape+(4,))[-1] = 0
    sr = independent_source(shell.xyz.reshape(-1, 3), p.outer_mask)
    cs = core.project(cr)*p.cweights
    if constrained_low_modes:
        # The independent Cartesian target is regular at the foci. Its
        # continuous regularity source is zero, without importing sampled
        # target-coefficient roundoff into the manufactured forcing.
        rows = cs[core.constraint_row_mask].copy()
        rows[:, getattr(core, 'constrained_components', (0, 1, 2, 3))] = 0.
        cs[core.constraint_row_mask] = rows
    ss = shell.project(sr.reshape(shell.nr, shell.na, 4))*p.sweights
    ss[list(shell.boundary_row_indices)] = 0
    return p, exact, p.pack(cs, ss)


class CompositeBinaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem, cls.exact, cls.source = fixture()

    def test_manufactured_residual_interfaces_and_curvature(self):
        p = self.problem
        error, fields = p.residual(self.exact, return_fields=True)
        self.assertLess(np.max(np.abs(error-self.source)), 1e-8)
        self.assertGreater(np.max(abs(p.cf['R'])), 1e-4)
        self.assertGreater(np.max(abs(p.cf['dK'])), 1e-4)
        self.assertLess(np.max(abs(fields['cb'].reshape(p.core.point_shape+(4,))[-1])), 2e-12)
        self.assertLess(np.max(abs(fields['shell_boundary'][list(p.exterior.boundary_row_indices)])), 2e-10)
        # Nonspherical Cartesian vector and sine sectors are present.
        c, s = p.unpack(self.exact)
        self.assertGreater(np.linalg.norm(c[:, :, p.core.modes.index(-1), 1:]), 1e-3)
        self.assertGreater(np.linalg.norm(s[:, p.exterior.modes.index((2, -2)), 0]), 1e-4)

    def test_complete_jvp_amplitude_sequence_and_boundary_coupling(self):
        p = self.problem
        rng = np.random.default_rng(812)
        c, s = p.unpack(self.exact)
        dc = rng.normal(size=c.shape)*.02
        ds = rng.normal(size=s.shape)*.02
        direction = p.pack(dc, ds)
        exact = p.jvp(self.exact, direction)
        errors = []
        for epsilon in (.04, .02, .01):
            difference = (p.residual(self.exact+epsilon*direction)-p.residual(self.exact-epsilon*direction))/(2*epsilon)
            errors.append(np.max(abs(difference-exact))/max(1., np.max(abs(exact))))
        self.assertGreater(errors[0]/errors[1], 3.5)
        self.assertGreater(errors[1]/errors[2], 3.3)
        # Cross-patch rows must see perturbations in the opposite patch.
        only_core = p.jvp(self.exact, p.pack(dc, np.zeros_like(ds)))
        only_shell = p.jvp(self.exact, p.pack(np.zeros_like(dc), ds))
        _, shell_rows = p.unpack(only_core)
        core_rows, _ = p.unpack(only_shell)
        self.assertGreater(np.max(abs(shell_rows[0])), 1e-3)
        self.assertGreater(np.max(abs(core_rows[-1])), 1e-3)

    def test_forced_solve_and_physical_stopping_rejection(self):
        p = self.problem
        # Start from zero correction in all four fields. The independent
        # source is fixed; exact coefficients do not enter the Newton driver.
        library = Path(os.environ.get('HYPERBOLOIDAL_KRYLOV_LIBRARY',
                       str(Path(__file__).resolve().parents[1]/'build-hyperboloidal/libHyperboloidalKrylov.dylib')))
        backend = PunctureKrylov(library) if library.exists() else None
        result, history = p.solve(np.zeros(p.size), source=self.source, tolerance=2e-8,
                                  max_newton=8, max_krylov=350, restart=70, linear_backend=backend)
        self.assertLess(history[-1]['residual_linf'], 2e-8)
        c, s = p.unpack(result)
        ce, se = p.unpack(self.exact)
        self.assertLess(np.max(abs(p.core.evaluate(c)-p.core.evaluate(ce))), 1e-7)
        self.assertLess(np.max(abs(p.exterior.evaluate(s)-p.exterior.evaluate(se))), 1e-7)
        with self.assertRaises(ValueError):
            p.solve(np.zeros(p.size), source=self.source, stopping='physical')

    def test_outer_chart_rejects_incompatible_free_jets(self):
        core = ProlatePunctureGrid(.2, .5, 6, 8, 1)
        shell = SphericalChebyshevGrid((.4, .97, 1.), 6, 1)
        for key in ('omega', 'domega', 'ddomega', 'phi0', 'dphi0', 'ddphi0', 'ddh', 'R'):
            class IncompatibleFreeData(SmoothCurvedFreeData):
                def sample(self, points):
                    free = super().sample(points)
                    collar = np.linalg.norm(points, axis=1) >= .97-1e-14
                    free[key][collar] += .001
                    return free
            with self.subTest(key=key), self.assertRaises(ValueError):
                BinaryHyperboloidalCTT(core, shell, IncompatibleFreeData())

    def test_focus_order_one_manufactured_full_system(self):
        p,exact,source=fixture(focus_order=1)
        self.assertLess(np.max(abs(p.residual(exact)-source)),1e-7)
        library=Path(os.environ.get('HYPERBOLOIDAL_KRYLOV_LIBRARY',
                     str(Path(__file__).resolve().parents[1]/'build-hyperboloidal/libHyperboloidalKrylov.dylib')))
        backend=PunctureKrylov(library) if library.exists() else None
        solved,history=p.solve(np.zeros(p.size),source=source,tolerance=2e-8,
                               max_newton=8,max_krylov=350,restart=70,linear_backend=backend)
        self.assertLess(history[-1]['residual_linf'],2e-8)
        c,s=p.unpack(solved);ce,se=p.unpack(exact)
        self.assertLess(np.max(abs(p.core.evaluate(c)-p.core.evaluate(ce))),1e-7)
        self.assertLess(np.max(abs(p.exterior.evaluate(s)-p.exterior.evaluate(se))),1e-7)

    def test_constrained_low_modes_coupled_system(self):
        p, exact, source = fixture(radial=26, polar=24, focus_order=1,
                                   constrained_low_modes=True)
        self.assertLess(np.max(abs(p.residual(exact)-source)), 2e-7)
        c, s = p.unpack(exact)
        rng = np.random.default_rng(641)
        dc = .001*rng.normal(size=c.shape)
        ds = .001*rng.normal(size=s.shape)
        direction = p.pack(dc, ds)
        jacobian = p.jvp(exact, direction)
        errors = []
        for epsilon in (.02, .01, .005):
            fd = (p.residual(exact+epsilon*direction)-p.residual(exact-epsilon*direction))/(2*epsilon)
            errors.append(np.max(abs(fd-jacobian))/max(1., np.max(abs(jacobian))))
        self.assertGreater(errors[0]/errors[1], 3.4)
        self.assertGreater(errors[1]/errors[2], 3.2)
        library = Path(os.environ.get('HYPERBOLOIDAL_KRYLOV_LIBRARY',
                       str(Path(__file__).resolve().parents[1]/'build-hyperboloidal/libHyperboloidalKrylov.dylib')))
        backend = PunctureKrylov(library) if library.exists() else None
        result, history = p.solve(np.zeros(p.size), source=source, tolerance=2e-8,
                                  max_newton=8, max_krylov=350, restart=70, linear_backend=backend)
        self.assertLess(history[-1]['residual_linf'], 2e-8)
        recovered_c, recovered_s = p.unpack(result)
        self.assertLess(np.max(abs(p.core.evaluate(recovered_c)-p.core.evaluate(c))), 2e-7)
        self.assertLess(np.max(abs(p.exterior.evaluate(recovered_s)-p.exterior.evaluate(s))), 2e-7)
        focus = p.core.apply_focus_rows(np.zeros_like(c), recovered_c)
        self.assertLess(np.max(abs(focus[p.core.constraint_row_mask])), 2e-10)

    def test_patch_specific_splits_match_total_fields_and_jacobian(self):
        class CoreSplit(SmoothCurvedFreeData):
            def sample(self, points):
                f = super().sample(points)
                diagonal = np.array([.011, -.017, .009])
                f['W0'] = points*diagonal
                f['dW0'] = np.broadcast_to(np.diag(diagonal), (len(points), 3, 3)).copy()
                f['phi0'] += .002*np.sum(points*points, axis=1)
                f['dphi0'] += .004*points
                f['ddphi0'] += .004*np.eye(3)
                return f
        p, exact, source = fixture(core_free_data=CoreSplit())
        self.assertGreater(np.max(abs(p._core_split_offset)), .001)
        self.assertGreater(np.max(abs(p._shell_split_offset)), .001)
        self.assertLess(np.max(abs(p.residual(exact)-source)), 1e-8)
        rng = np.random.default_rng(517)
        c, s = p.unpack(exact)
        direction = p.pack(.02*rng.normal(size=c.shape), .02*rng.normal(size=s.shape))
        jacobian = p.jvp(exact, direction)
        errors = []
        for epsilon in (.04, .02, .01):
            fd = (p.residual(exact+epsilon*direction)-p.residual(exact-epsilon*direction))/(2*epsilon)
            errors.append(np.max(abs(fd-jacobian))/max(1., np.max(abs(jacobian))))
        self.assertGreater(errors[0]/errors[1], 3.4)
        self.assertGreater(errors[1]/errors[2], 3.2)
        from hyperboloidal_binary_sampler import BinaryCTTSampler
        sampler = BinaryCTTSampler(p, exact)
        x = np.array([[.43, .03, -.04], [-.42, .05, .08]])
        a, b = sampler.conformal(x, patch='core'), sampler.conformal(x, patch='shell')
        for key in ('phi', 'W', 'grad_phi', 'grad_W', 'Ahat'):
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=2e-8)

    def test_vector_only_basis_coupled_equations_jacobian_and_solve(self):
        p, exact, source = fixture(radial=26, polar=24, focus_order=1,
            constrained_low_modes=True, low_mode_fields='vector')
        self.assertLess(np.max(abs(p.residual(exact)-source)), 2e-7)
        c, s = p.unpack(exact)
        rng = np.random.default_rng(646)
        direction = p.pack(.001*rng.normal(size=c.shape), .001*rng.normal(size=s.shape))
        jacobian = p.jvp(exact, direction)
        errors = []
        for epsilon in (.02, .01, .005):
            fd = (p.residual(exact+epsilon*direction)-p.residual(exact-epsilon*direction))/(2*epsilon)
            errors.append(np.max(abs(fd-jacobian))/max(1., np.max(abs(jacobian))))
        self.assertGreater(errors[0]/errors[1], 3.4)
        self.assertGreater(errors[1]/errors[2], 3.2)
        # The forcing is an independent curved Cartesian construction. This
        # checks interface rows and both distinct scalar/vector inverses.
        library = Path(os.environ.get('HYPERBOLOIDAL_KRYLOV_LIBRARY',
            str(Path(__file__).resolve().parents[1]/'build-hyperboloidal/libHyperboloidalKrylov.dylib')))
        backend = PunctureKrylov(library) if library.exists() else None
        result, history = p.solve(np.zeros(p.size), source=source, tolerance=2e-8,
            max_newton=8, max_krylov=350, restart=70, linear_backend=backend)
        self.assertLess(history[-1]['residual_linf'], 2e-8)
        recovered_c, recovered_s = p.unpack(result)
        self.assertLess(np.max(abs(p.core.evaluate(recovered_c)-p.core.evaluate(c))), 2e-7)
        self.assertLess(np.max(abs(p.exterior.evaluate(recovered_s)-p.exterior.evaluate(s))), 2e-7)

    def test_native_vector_tau_retains_scalar_pde_weights(self):
        from hyperboloidal_binary_solver import build_binary_problem
        p = build_binary_problem(dict(core=dict(radial_points=6, polar_points=8,
            mmax=1, focus_order=1, constrained_low_modes=True, low_mode_fields='vector'),
            shell=dict(radial_points=6, lmax=1)))
        mask = p.core.constraint_row_mask
        expected = p.cf['phi0'].reshape(p.core.point_shape).mean(axis=-1)**-5
        expected = np.broadcast_to(expected[...,None], p.core.coefficient_shape)
        self.assertGreater(np.max(abs(expected[mask]-1)), .1)
        np.testing.assert_array_equal(p.cweights[...,0][mask], expected[mask])
        np.testing.assert_array_equal(p.cweights[mask][:,1:], 1.)


if __name__ == "__main__":
    unittest.main()
