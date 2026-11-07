"""Independent controls of the regular outer scalar chart phi=1+Omega^3*w.

Forced nonspherical polynomial data validate the chart and matching.  The
optional saved-Schwarzschild test consumes a separately executed production
recovery; it does not quietly substitute an analytic reference for a solve.
"""

from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import unittest

import numpy as np

from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_solver import FlatHyperboloidalCTT, Puncture, SolveFailure
from test_hyperboloidal_solver import manufactured_fields, native_backend, interpolate_radial


SAVED_SCHWARZSCHILD_REGRESSION = {}


def outer_free_data(r):
    return dict(omega=(1-r*r)/2, domega=-r, ddomega=-np.ones_like(r),
                K=-3*np.ones_like(r), dK=np.zeros_like(r))


def puncture_compatible_free_data(r):
    """Flat-Omega maximal core and exact outer collar for matching tests."""
    t = np.clip((r-.3)/.4, 0, 1)
    s = t**3*(10-15*t+6*t*t)
    sp = 30*t*t*(1-t)**2/.4
    spp = 60*t*(1-t)*(1-2*t)/.4**2
    result = dict(omega=.5-.5*s*r*r, domega=-.5*sp*r*r-s*r,
                  ddomega=-.5*spp*r*r-2*sp*r-s, K=-3*s, dK=-3*sp)
    core, outer = r <= .3, r >= .7
    for name in ('domega', 'ddomega', 'K', 'dK'):
        result[name][core] = 0
    result['omega'][core] = .5
    exact_outer = outer_free_data(r)
    for name in result:
        result[name][outer] = exact_outer[name][outer]
    return result


def outer_oracle(x):
    """Independent Cartesian polynomial jets, including nonconstant w_scri."""
    s = np.sum(x*x, axis=-1)
    o = (1-s)/2
    Q = np.array([[.3, .5, .1], [.5, -.3, -.05], [.1, -.05, 0.]])
    q = np.einsum('...i,ij,...j->...', x, Q, x)
    dq = 2*np.einsum('ij,...j->...i', Q, x)
    a, b = .03, .02
    w = a*(5-3*s)+b*(7-5*s)*q
    dw = -6*a*x+b*((7-5*s)[..., None]*dq-10*q[..., None]*x)
    ddw = -6*a*np.eye(3)+b*((7-5*s)[..., None, None]*(2*Q)
        -10*(x[..., :, None]*dq[..., None, :]+dq[..., :, None]*x[..., None, :])
        -10*q[..., None, None]*np.eye(3))
    go = -x
    phi = 1+o**3*w
    dphi = o[..., None]**3*dw+3*(o*o*w)[..., None]*go
    ddphi = o[..., None, None]**3*ddw
    ddphi += 3*o[..., None, None]**2*(go[..., :, None]*dw[..., None, :]+dw[..., :, None]*go[..., None, :])
    ddphi += 6*(o*w)[..., None, None]*go[..., :, None]*go[..., None, :]
    ddphi -= 3*(o*o*w)[..., None, None]*np.eye(3)
    vector = manufactured_fields(x, epsilon=.04, kappa=0)
    values = vector['value'].copy()
    values[..., 0] = phi
    A2 = np.sum(vector['A']**2, axis=(-2, -1))
    # Factored binomial remainder.  The Decimal control below independently
    # checks this against the original, singular psi-form Hamiltonian.
    delta = o**3*w
    scalar = o*np.trace(ddw, axis1=-2, axis2=-1)-5*np.sum(x*dw, axis=-1)-15*w
    scalar -= .75*o*o*w*w*(10+delta*(10+delta*(5+delta)))
    scalar += o*o*A2/(8*phi**7)
    source = np.concatenate(((o**4*scalar)[..., None], vector['divergence']), axis=-1)
    return dict(value=values, w=w, dw=dw, ddw=ddw, dphi=dphi, ddphi=ddphi,
                A=vector['A'], source=source, chart_scalar=scalar)


def decimal_original_scalar(point, tensor_square):
    """Hreg/Omega^4 through the original psi equation, using 70-digit arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 70
        D = Decimal
        x = [D.from_float(float(v)) for v in point]
        Q = [[D('.3'), D('.5'), D('.1')], [D('.5'), -D('.3'), -D('.05')],
             [D('.1'), -D('.05'), D(0)]]
        s = sum(v*v for v in x)
        o = (1-s)/2
        q = sum(x[i]*Q[i][j]*x[j] for i in range(3) for j in range(3))
        dq = [2*sum(Q[i][j]*x[j] for j in range(3)) for i in range(3)]
        a, b = D('.03'), D('.02')
        w = a*(5-3*s)+b*(7-5*s)*q
        dw = [-6*a*x[i]+b*((7-5*s)*dq[i]-10*q*x[i]) for i in range(3)]
        # Trace of the polynomial Hessian, with trace(Q)=0.
        lw = -18*a+b*(-20*sum(x[i]*dq[i] for i in range(3))-30*q)
        p = 1+o**3*w
        gp = [o**3*dw[i]-3*o*o*w*x[i] for i in range(3)]
        lp = o**3*lw-6*o*o*sum(x[i]*dw[i] for i in range(3))+(6*o*s-9*o*o)*w
        root = o.sqrt()
        psi = p/root
        lap_psi = lp/root+sum(gp[i]*x[i] for i in range(3))/(o*root)
        lap_psi += D('1.5')*p/(o*root)+D('.75')*p*s/(o*o*root)
        F = lap_psi-D('.75')*psi**5+D.from_float(float(tensor_square))/(8*psi**7)
        return float(F/(o*root))


class OuterChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = SphericalChebyshevGrid((0, .3, .7, 1), 12, lmax=3, ntheta=12, nphi=27)
        cls.problem = FlatHyperboloidalCTT(cls.grid, outer_free_data(cls.grid.r), [], outer_chart=True)
        cls.oracle = outer_oracle(cls.grid.x)
        values = cls.oracle['value'].copy()
        values[cls.problem.outer_rows, :, 0] = cls.oracle['w'][cls.problem.outer_rows]
        cls.exact = cls.grid.project(values)

    def chart_source(self):
        values = self.oracle['source'].copy()
        values[self.problem.outer_rows, :, 0] = self.oracle['chart_scalar'][self.problem.outer_rows]
        return self.problem.project_source(values)

    def test_independent_original_scalar_identity_near_scri(self):
        g, p, oracle = self.grid, self.problem, self.oracle
        A2 = np.sum(oracle['A']**2, axis=(-2, -1))
        for radial in (p.outer_rows.start+1, g.nr-3, g.nr-2):
            for angular in (0, 17, g.na//2+3):
                independent = decimal_original_scalar(g.x[radial, angular], A2[radial, angular])
                self.assertAlmostEqual(independent, oracle['chart_scalar'][radial, angular], places=11)
        difference = p.residual(self.exact)-self.chart_source()
        self.assertLess(np.max(abs(difference)), 3e-10)
        f = p.fields(self.exact)
        good = g.derivative_valid
        np.testing.assert_allclose(f['phi'][good], oracle['value'][good, :, 0], atol=3e-14)
        np.testing.assert_allclose(f['grad_phi'][good], oracle['dphi'][good], atol=2e-12)
        np.testing.assert_allclose(f['lap_phi'][good], np.trace(oracle['ddphi'][good], axis1=-2, axis2=-1), atol=2e-10)

    def test_endpoint_traces_are_chart_identities_not_boundary_projection(self):
        g, p = self.grid, self.problem
        unknown = self.exact.copy()
        mode = g.modes.index((3, -2))
        unknown[p.outer_rows, mode, 0] += .05  # violates the Robin boundary row
        f = p.fields(unknown)
        np.testing.assert_array_equal(f['phi'][-1], 1)
        np.testing.assert_array_equal(f['grad_phi'][-1], 0)
        np.testing.assert_array_equal(f['lap_phi'][-1], 0)
        # Constant endpoint phi has zero angular Laplacian, so phi_rr equals
        # lap_phi-2*phi_r there and is exactly zero as well.
        radial_first = np.sum(f['grad_phi'][-1]*g.directions, axis=-1)
        radial_second = f['lap_phi'][-1]-2*radial_first
        np.testing.assert_array_equal(radial_second, 0)
        boundary = p.residual(unknown).reshape(p.shape)[-1, mode, 0]
        self.assertGreater(abs(boundary), .1)
        self.assertGreater(np.ptp(f['outer_w'][-1]), .01)

    def test_physical_interface_and_all_m_boundary_jacobian(self):
        g, p = self.grid, self.problem
        rng = np.random.default_rng(8128)
        direction = np.empty(p.shape)
        for domain, rows in enumerate(g.domains):
            for m, (ell, _) in enumerate(g.modes):
                direction[rows, m] = .01*rng.normal(size=4)[None, :]*g.r[rows, None]**ell*(1+.1*g.r[rows, None]**2)
        base = self.exact+.1*direction
        action = p.jvp(base, direction).reshape(p.shape)
        epsilon = 1e-4
        fd = (p.residual(base+epsilon*direction)-p.residual(base-epsilon*direction))/(2*epsilon)
        relative = np.linalg.norm(fd-action.ravel())/np.linalg.norm(action)
        self.assertLess(relative, 2e-7)
        left, right = g.interfaces[-1]
        o, op = p.o[right, 0], p.op[right, 0]
        dr = np.einsum('ij,jmc->imc', g.Dr, direction)
        np.testing.assert_allclose(action[left, :, 0], direction[left, :, 0]-o**3*direction[right, :, 0], atol=2e-13)
        np.testing.assert_allclose(action[right, :, 0], dr[left, :, 0]-o**3*dr[right, :, 0]-3*o*o*op*direction[right, :, 0], atol=2e-12)
        np.testing.assert_allclose(action[-1, :, 0], dr[-1, :, 0]+3*direction[-1, :, 0], atol=2e-12)
        # Inhomogeneous matching includes the analytically differentiated
        # puncture term on the inner side and none on the outer-chart side.
        punctured = FlatHyperboloidalCTT(g, puncture_compatible_free_data(g.r), [Puncture(.02)], outer_chart=True)
        physical = punctured.fields(base)
        constraints = punctured.boundary_rows(np.zeros_like(base), base)
        expected_value = g.project_angular(physical['phi'][left]-physical['phi'][right])
        expected_derivative = g.project_angular(np.sum((physical['grad_phi'][left]-physical['grad_phi'][right])*g.directions, axis=-1))
        np.testing.assert_allclose(constraints[left, :, 0], expected_value, atol=3e-14)
        np.testing.assert_allclose(constraints[right, :, 0], expected_derivative, atol=3e-12)

    def test_nonspherical_chart_manufactured_solve_and_offgrid(self):
        g, p = self.grid, self.problem
        initial = np.zeros(p.shape)
        initial[:p.outer_rows.start, 0, 0] = np.sqrt(4*np.pi)
        solution, history = p.solve(initial, source=self.chart_source(), tolerance=3e-11,
            max_newton=10, max_krylov=300, restart=60, linear_backend=native_backend())
        self.assertLess(history[-1]['residual_linf'], 3e-11)
        self.assertLess(np.max(abs(solution.reshape(p.shape)-self.exact)), 3e-9)
        check = SphericalChebyshevGrid(g.radial_bounds, 15, lmax=g.lmax, ntheta=15, nphi=31)
        coefficient = interpolate_radial(g, check, solution.reshape(p.shape))
        check_problem = FlatHyperboloidalCTT(check, outer_free_data(check.r), [], outer_chart=True)
        fields = check_problem.fields(coefficient)
        oracle = outer_oracle(check.x)
        good = check.derivative_valid
        np.testing.assert_allclose(fields['phi'][good], oracle['value'][good, :, 0], atol=4e-9)
        np.testing.assert_allclose(fields['A'][good], oracle['A'][good], atol=2e-8)
        np.testing.assert_allclose(fields['outer_w'], oracle['w'][check_problem.outer_rows], atol=4e-9)

    def test_invalid_outer_chart_free_data(self):
        g = self.grid
        free = outer_free_data(g.r)
        free['K'][-3] += .01
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, free, [], outer_chart=True)
        with self.assertRaises(ValueError):
            FlatHyperboloidalCTT(g, puncture_compatible_free_data(g.r),
                                [Puncture(.02, (.8, 0, 0))], outer_chart=True)

    def test_physical_stopping_normalization_uses_pointwise_equations(self):
        g, p, oracle = self.grid, self.problem, self.oracle
        observed = p.physical_residual_norms(self.exact)
        good = g.interior_rows
        phi = oracle['value'][..., 0]
        expected_h = -8*oracle['source'][..., 0]/phi**5
        expected_m = p.o[..., None]**3*oracle['source'][..., 1:]/phi[..., None]**6
        self.assertAlmostEqual(observed['physical_H_linf'], np.max(abs(expected_h[good])), places=10)
        self.assertAlmostEqual(observed['physical_M_covector_linf'], np.max(abs(expected_m[good])), places=10)
        # Isolate the outer-chart normalization and an unresolved angular
        # spike.  This must use the point values, not their harmonic projection.
        _, fields = p.residual(self.exact, return_fields=True)
        fields = dict(fields)
        values = np.zeros((g.nr, g.na, 4))
        row = p.outer_rows.start+2
        values[row, 7, 0] = -2
        values[row, 11, 2] = 3
        fields['native_equations'] = values
        result = p.physical_residual_norms(self.exact, fields)
        self.assertAlmostEqual(result['physical_H_linf'], 16*p.o[row, 0]**4/fields['phi'][row, 7]**5, places=14)
        self.assertAlmostEqual(result['physical_M_covector_linf'], 3*p.o[row, 0]**3/fields['phi'][row, 11]**6, places=14)

    def test_physical_stopping_does_not_mask_negative_boundary_or_forcing(self):
        g, p = self.grid, self.problem
        minkowski = np.zeros(p.shape)
        minkowski[:p.outer_rows.start, 0, 0] = np.sqrt(4*np.pi)
        # A constant Cartesian W has LW=0 and no momentum residual.  Its
        # negative, nonzero Dirichlet datum must still fail acceptance.
        minkowski[:, 0, 1] = -.1
        norms = p.physical_residual_norms(minkowski)
        self.assertLess(norms['physical_H_linf'], 1e-12)
        self.assertEqual(norms['physical_M_covector_linf'], 0)
        self.assertAlmostEqual(norms['boundary_linf'], .1, places=14)
        with self.assertRaises(SolveFailure):
            p.solve(minkowski, stopping='physical', tolerance=1e-8, max_newton=0)
        with self.assertRaises(ValueError):
            p.solve(minkowski, stopping='physical', source=np.zeros(p.size))
        with self.assertRaises(ValueError):
            p.solve(minkowski, stopping='physical', source=self.chart_source())

    @unittest.skipUnless(os.environ.get('HYPERBOLOIDAL_SCHWARZSCHILD_RESULT'),
                         'explicit saved full Schwarzschild solve required')
    def test_saved_simple_guess_schwarzschild_offgrid(self):
        from hyperboloidal_reference import SchwarzschildReference
        from run_schwarzschild import simple_guess
        path = Path(os.environ['HYPERBOLOIDAL_SCHWARZSCHILD_RESULT'])
        with np.load(path, allow_pickle=False) as data:
            self.assertTrue(bool(data['outer_chart']))
            n, lmax = int(data['n']), int(data['lmax'])
            bounds, saved_initial, solution = data['bounds'], data['initial'], data['solution']
        ref = SchwarzschildReference()
        g = SphericalChebyshevGrid(bounds, n, lmax=lmax)
        p = FlatHyperboloidalCTT(g, ref.free_data(g.r), [Puncture(ref.c)], outer_chart=True)
        np.testing.assert_array_equal(saved_initial, simple_guess(p))
        report = json.loads((path.parent/'report.json').read_text())
        self.assertEqual(report['newton_tolerance'], 1e-8)
        self.assertEqual(report['stopping_criterion'], 'physical')
        self.assertIn('historical failures', report['tolerance_note'])
        declared = report['newton_tolerance']
        matching = [entry for entry in report['levels']
                    if entry['nodes_per_domain'] == n and entry['lmax'] == lmax]
        self.assertEqual(len(matching), 1)
        terminal_record = matching[0]['history'][-1]
        self.assertEqual(terminal_record['stopping_criterion'], 'physical')
        terminal = terminal_record['residual_linf']
        recomputed = float(np.max(abs(p.residual(solution))))
        physical = p.physical_residual_norms(solution)
        SAVED_SCHWARZSCHILD_REGRESSION.update(
            original_tolerance=2e-9, declared_tolerance=declared,
            history_final_residual_linf=terminal, recomputed_residual_linf=recomputed,
            passes_original_tolerance=bool(recomputed < 2e-9),
            passes_native_1e8=bool(recomputed < 1e-8),
            stopping_criterion='physical', physical_norms=physical,
            passes_declared_criterion=bool(max(physical.values()) < declared),
            offgrid_gates_changed=False, tolerance_note=report['tolerance_note'])
        for name, value in physical.items():
            self.assertLess(terminal_record[name], declared)
            self.assertLess(value, declared)
        check = SphericalChebyshevGrid(bounds, n+5, lmax=lmax, ntheta=lmax+5, nphi=2*(lmax+5)+1)
        coefficient = interpolate_radial(g, check, solution.reshape(p.shape))
        check_problem = FlatHyperboloidalCTT(check, ref.free_data(check.r), [Puncture(ref.c)], outer_chart=True)
        fields = check_problem.fields(coefficient)
        exact = ref.sample(check.r)
        good = check.derivative_valid
        relative = fields['phi'][good]/exact['phi'][good, None]-1
        q = np.einsum('ai,raij,aj->ra', check.directions, fields['A'], check.directions)
        q_error = (q[good]-exact['q'][good, None])/(1+abs(exact['q'][good, None]))
        SAVED_SCHWARZSCHILD_REGRESSION.update(
            offgrid_phi_relative_linf=float(np.max(abs(relative))),
            offgrid_q_normalized_linf=float(np.max(abs(q_error))))
        self.assertLess(np.max(abs(relative)), 1e-5)
        self.assertLess(np.max(abs(q_error)), 1e-5)


if __name__ == '__main__':
    unittest.main()
