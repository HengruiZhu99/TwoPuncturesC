"""Tests for the independent radial diagnostic, not the general 3-D backend."""
import unittest
from types import SimpleNamespace
import numpy as np

from hyperboloidal_radial import RadialProblem, RadialOuterChartProblem, chebyshev_block


class DifferentiationTests(unittest.TestCase):
    def test_polynomial(self):
        r, D, D2 = chebyshev_block(0.2, 0.9, 19)
        np.testing.assert_allclose(D @ r ** 5, 5 * r ** 4, rtol=2e-11, atol=3e-12)
        np.testing.assert_allclose(D2 @ r ** 5, 20 * r ** 3, rtol=2e-10, atol=3e-10)


class CoupledBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hyperboloidal_reference import SchwarzschildReference
        cls.reference = SchwarzschildReference()

    def test_full_jacobian_direction(self):
        problem = RadialProblem(self.reference, n=12)
        state = problem.initial_guess(amplitude=0.06)
        _, J = problem.residual_jacobian(state)
        direction = np.random.default_rng(1739).normal(size=state.size)
        direction /= np.linalg.norm(direction)
        epsilon = 2e-5
        plus, _ = problem.residual_jacobian(state + epsilon * direction, False)
        minus, _ = problem.residual_jacobian(state - epsilon * direction, False)
        finite_difference = (plus - minus) / (2 * epsilon)
        analytic = np.einsum("ij,j->i", J, direction, optimize=False)
        relative = np.linalg.norm(finite_difference - analytic) / np.linalg.norm(analytic)
        self.assertLess(relative, 2e-7)

    def test_both_nonlinear_cross_couplings(self):
        problem = RadialProblem(self.reference, n=15)
        state = problem.initial_guess(amplitude=0.04)
        _, J = problem.residual_jacobian(state)
        c = problem.count
        for varied_field, measured_field in ((0, 1), (1, 0)):
            direction = np.zeros_like(state)
            direction[varied_field * c:(varied_field + 1) * c] = (1 - problem.r.ravel() ** 2) ** 2
            epsilon = 1e-5
            plus, _ = problem.residual_jacobian(state + epsilon * direction, False)
            minus, _ = problem.residual_jacobian(state - epsilon * direction, False)
            measured = slice(measured_field * c, (measured_field + 1) * c)
            finite_difference = ((plus - minus) / (2 * epsilon))[measured]
            analytic = np.einsum("ij,j->i", J, direction, optimize=False)[measured]
            self.assertGreater(np.linalg.norm(analytic), 1e-4)
            self.assertLess(np.linalg.norm(finite_difference - analytic) / np.linalg.norm(analytic), 2e-6)

    def test_recovery_and_refinement(self):
        reports = []
        for n in (20, 30):
            problem = RadialProblem(self.reference, n=n)
            initial = problem.initial_guess(amplitude=0.08)
            result = problem.solve(initial)
            self.assertTrue(result.converged, result.iterations)
            self.assertGreater(np.max(np.abs(result.values - initial)), 0.01)
            self.assertEqual(problem.breaks[0], 0.0)
            self.assertEqual(problem.breaks[-1], 1.0)
            report = result.diagnostics(points_per_block=49)
            self.assertLess(abs(report["scri_phi"] - 1), 1e-10)
            self.assertLess(abs(report["scri_v"]), 1e-10)
            reports.append(report)
        self.assertLess(reports[-1]["max_phi_relative_error"], 2e-6)
        self.assertLess(reports[-1]["max_H_physical"], 2e-5)
        self.assertLess(reports[-1]["max_M_covector_radial"], 2e-5)
        for key in ("max_phi_relative_error", "max_H_physical", "max_M_covector_radial"):
            self.assertLess(reports[-1][key], max(reports[0][key] * 0.4, 2e-8), reports)

    def test_simple_guess_without_reference_solution_access(self):
        # This object has no sample(), phi, q, v, or target residual.  The solve
        # therefore cannot succeed by replacing the equations with the oracle.
        free_only = SimpleNamespace(c=self.reference.c, free_data=self.reference.free_data)
        breaks = [0, self.reference.r0, self.reference.r_omega, .83, .9, .97, 1]
        problem = RadialProblem(free_only, n=30, breaks=breaks)
        result = problem.solve("simple")
        self.assertTrue(result.converged, result.iterations)
        radius = np.linspace(.005, .995, 173)
        exact = self.reference.sample(radius)
        computed = result.evaluate(radius)
        self.assertLess(np.max(np.abs(computed["phi"] / exact["phi"] - 1)), 3e-8)

    def test_outer_chart_coupled_jacobian(self):
        problem = RadialOuterChartProblem(self.reference, n=13)
        state = problem.initial_guess()
        _, J = problem.residual_jacobian(state)
        direction = np.random.default_rng(654).normal(size=state.size)
        direction /= np.linalg.norm(direction)
        epsilon = 1e-5
        plus, _ = problem.residual_jacobian(state+epsilon*direction, False)
        minus, _ = problem.residual_jacobian(state-epsilon*direction, False)
        analytic = np.einsum("ij,j->i", J, direction, optimize=False)
        difference = (plus-minus)/(2*epsilon)
        self.assertLess(np.linalg.norm(difference-analytic)/np.linalg.norm(analytic), 3e-7)
        # The endpoint row remains a solved equation rather than an automatic
        # declaration of compatibility based on phi's factored representation.
        state[problem.count-problem.n:problem.count] = .05
        residual, _ = problem.residual_jacobian(state, False)
        self.assertAlmostEqual(residual[problem.count-1], .15, places=12)

    def test_outer_chart_recovery_and_interface_equivalence(self):
        result = RadialOuterChartProblem(self.reference, n=30).solve("simple")
        self.assertTrue(result.converged, result.iterations)
        radius = np.linspace(.005, 1, 231)
        fields = result.evaluate(radius)
        exact = self.reference.sample(radius)
        self.assertLess(np.max(np.abs(fields["phi"]/exact["phi"]-1)), 3e-8)
        w, wp, _ = result.outer_w(np.array([1.]))
        self.assertLess(abs(wp[0]+3*w[0]), 1e-10)
        self.assertLess(abs(w[0]-self.reference.mass/8), 2e-6)
        self.assertLess(abs(fields["dphi"][-1]), 1e-14)
        self.assertLess(abs(fields["ddphi"][-1]), 1e-14)


if __name__ == "__main__":
    unittest.main()
