"""Independent spherical reduction of the non-CMC hyperboloidal CTT problem.

This is a diagnostic benchmark, not a three-dimensional initial-data backend.
The two solved fields are phi=c/r+u and W^i=x^i v.  Only prescribed Omega,
K, and their derivatives enter the nonlinear residual.  Reference phi/q/v are
used exclusively to construct an explicitly perturbed guess and report errors.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import numpy as np
from scipy.linalg import solve
from scipy.fft import dct


def chebyshev_block(a: float, b: float, n: int):
    """Lobatto nodes and physical differentiation matrices, increasing in r."""
    if n < 5 or not b > a:
        raise ValueError("need n>=5 and an increasing interval")
    x = np.cos(np.pi * np.arange(n) / (n - 1))[::-1]
    weights = ((-1.0) ** np.arange(n))[::-1]
    weights[[0, -1]] *= 0.5
    difference = x[:, None] - x[None, :]
    np.fill_diagonal(difference, 1.0)
    D = weights[None, :] / weights[:, None] / difference
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(axis=1))
    r = a + (b - a) * (x + 1) / 2
    r[0], r[-1] = a, b
    D *= 2 / (b - a)
    # Explicit contraction avoids spurious floating-point exception flags from
    # some Accelerate BLAS builds on these small dense matrix products.
    return r, D, np.einsum("ij,jk->ik", D, D, optimize=False)


def _attribute(reference, *names, default=None):
    for name in names:
        if hasattr(reference, name):
            return getattr(reference, name)
    if default is not None:
        return default
    raise AttributeError(f"reference must provide one of {names}")


def _sample(reference, radius):
    result = reference.sample(np.asarray(radius, dtype=float))
    return {key: np.broadcast_to(np.asarray(value, dtype=float), np.shape(radius))
            for key, value in result.items()}


@dataclass
class RadialResult:
    problem: "RadialProblem"
    values: np.ndarray
    iterations: list
    converged: bool

    @property
    def u(self):
        return self.values[:self.problem.count].reshape(self.problem.blocks, -1)

    @property
    def v(self):
        return (self.problem.vector_scale * self.values[self.problem.count:]).reshape(
            self.problem.blocks, -1)

    def evaluate(self, radius):
        radius = np.asarray(radius, dtype=float)
        if np.any((radius < 0) | (radius > 1)):
            raise ValueError("radius outside full compactified domain")
        fields = {key: np.zeros_like(radius) for key in ("u", "du", "ddu", "v", "dv", "ddv", "dddv")}
        for block, (a, b) in enumerate(zip(self.problem.breaks[:-1], self.problem.breaks[1:])):
            mask = (radius >= a) & (radius <= b)
            for name, data in (("u", self.u[block]), ("v", self.v[block])):
                # Differentiate the SAME polynomial through deterministic
                # Chebyshev coefficients after removing its constant part.
                # No analytic/reference derivative or scri limit is inserted.
                anchor = data[0]
                coefficient = dct((data - anchor)[::-1], type=1) / (len(data) - 1)
                coefficient[[0, -1]] *= 0.5
                coordinate = 2 * (radius[mask] - a) / (b - a) - 1
                fields[name][mask] = anchor + np.polynomial.chebyshev.chebval(coordinate, coefficient)
                for order in range(1, 4 if name == "v" else 3):
                    derivative = np.polynomial.chebyshev.chebder(coefficient, m=order, scl=2 / (b - a))
                    fields["d" * order + name][mask] = np.polynomial.chebyshev.chebval(coordinate, derivative)
        positive = radius > 0
        phi = np.full_like(radius, np.inf)
        dphi = np.full_like(radius, -np.inf)
        ddphi = np.full_like(radius, np.inf)
        phi[positive] = fields["u"][positive] + self.problem.c / radius[positive]
        dphi[positive] = fields["du"][positive] - self.problem.c / radius[positive] ** 2
        ddphi[positive] = fields["ddu"][positive] + 2 * self.problem.c / radius[positive] ** 3
        fields.update(phi=phi, dphi=dphi, ddphi=ddphi,
                      q=4 * radius * fields["dv"] / 3,
                      dq=4 * (fields["dv"] + radius * fields["ddv"]) / 3,
                      ddq=4 * (2 * fields["ddv"] + radius * fields["dddv"]) / 3)
        return fields

    def diagnostics(self, points_per_block=81):
        # Off-collocation points avoid evaluating the equations only at the
        # points where Newton drove them to zero.  Keep both singular ends out
        # of physical division; endpoint compatibility is reported separately.
        radii = np.concatenate([
            a + (b - a) * (np.arange(points_per_block) + 0.37) / points_per_block
            for a, b in zip(self.problem.breaks[:-1], self.problem.breaks[1:])])
        f = self.evaluate(radii)
        data = _sample(self.problem.reference, radii)
        o, op, opp, K, Kp = (data[key] for key in ("omega", "domega", "ddomega", "K", "dK"))
        C = 0.75 * op ** 2 - 0.5 * o * (opp + 2 * op / radii)
        # Independent evaluation on interpolated polynomials.  Delta(c/r)=0
        # analytically, preventing a meaningless cancellation near the pole.
        phi = f["phi"]
        Hreg = (o ** 2 * (f["ddu"] + 2 * f["du"] / radii)
                - o * op * f["dphi"] + C * phi
                + 3 / 16 * o ** 6 * f["q"] ** 2 * phi ** -7 - K ** 2 * phi ** 5 / 12)
        qprime = 4 / 3 * (f["dv"] + radii * f["ddv"])
        Mphysical = o ** 3 * phi ** -6 * (qprime + 3 * f["q"] / radii) - 2 * Kp / 3
        Hphysical = -8 * phi ** -5 * Hreg
        reference_phi = data["phi"]
        out = {
            "converged": self.converged,
            "nodes_per_block": self.problem.n,
            "blocks": self.problem.blocks,
            "newton_steps": len(self.iterations),
            "max_H_physical": float(np.max(np.abs(Hphysical))),
            "max_M_covector_radial": float(np.max(np.abs(Mphysical))),
            "max_H_regularized": float(np.max(np.abs(Hreg))),
            "max_phi_relative_error": float(np.max(np.abs(phi / reference_phi - 1))),
            "max_q_absolute_error": float(np.max(np.abs(f["q"] - data["q"]))),
            "max_v_absolute_error": float(np.max(np.abs(f["v"] - data["v"]))),
            "puncture_regular_u": float(self.u[0, 0]),
        }
        end = self.evaluate(np.array([1.0]))
        out.update(scri_phi=float(end["phi"][0]), scri_dphi=float(end["dphi"][0]),
                   scri_ddphi=float(end["ddphi"][0]), scri_q=float(end["q"][0]),
                   scri_v=float(end["v"][0]))
        omega0 = float(_sample(self.problem.reference, np.array([0.0]))["omega"][0])
        out["core_horizon_mass"] = float(2 * self.problem.c * self.u[0, 0] / omega0)
        return out


class RadialProblem:
    def __init__(self, reference, n=28, breaks=None, vector_scale=100.0):
        self.reference = reference
        self.c = float(reference.c)
        self.n = int(n)
        self.vector_scale = float(vector_scale)
        if breaks is None:
            r0 = float(_attribute(reference, "r0", "inner_radius"))
            ro = float(_attribute(reference, "r_omega", "rOmega", "omega_outer"))
            re = float(_attribute(reference, "compact_end", "r_end", default=0.97))
            # The native compact switch (shape about 23) produces its steep
            # non-CMC source near r=.85.  Split that smooth transition rather
            # than increasing the order of every block to resolve it.
            breaks = [0.0, r0, ro, 0.83, 0.9, re, 1.0]
        self.breaks = np.asarray(breaks, dtype=float)
        if self.breaks[0] != 0 or self.breaks[-1] != 1 or np.any(np.diff(self.breaks) <= 0):
            raise ValueError("blocks must cover the untruncated [0,1] domain")
        self.blocks = len(self.breaks) - 1
        self.count = self.blocks * self.n
        grid = [chebyshev_block(a, b, self.n) for a, b in zip(self.breaks[:-1], self.breaks[1:])]
        self.r = np.array([entry[0] for entry in grid])
        self.D = np.array([entry[1] for entry in grid])
        self.D2 = np.array([entry[2] for entry in grid])
        # Freeze ONLY free data, never the target solution or a target residual.
        free_method = getattr(reference, "free_data", None)
        if free_method is None:
            free_method = reference.sample
        keys = ("omega", "domega", "ddomega", "K", "dK")
        self.free = [{key: np.asarray(value, dtype=float) for key, value in free_method(r[1:-1]).items()
                      if key in keys} for r in self.r]

    def initial_guess(self, kind="perturbed", amplitude=0.08):
        r = self.r
        if kind == "simple":
            u = (1 - self.c) + 0.75 * (1 - r ** 2)
            v = np.zeros_like(r)
        elif kind == "perturbed":
            sampled_r = np.where(r == 0, 1.0e-5, r)
            exact = _sample(self.reference, sampled_r)
            u = exact.get("u", exact["phi"] - self.c / sampled_r).copy()
            # Both perturbations satisfy all endpoint conditions; they are
            # nonzero in the core and transition and excite both solved fields.
            u += amplitude * (1 - r ** 2) ** 2
            v = exact["v"] + amplitude * self.vector_scale * (1 - r ** 2) ** 2
        else:
            raise ValueError("guess must be 'simple' or 'perturbed'")
        return np.concatenate([u.ravel(), (v / self.vector_scale).ravel()])

    def residual_jacobian(self, state, jacobian=True):
        n, count, scale = self.n, self.count, self.vector_scale
        u = np.asarray(state[:count]).reshape(self.blocks, n)
        v = scale * np.asarray(state[count:]).reshape(self.blocks, n)
        residual = np.zeros(2 * count)
        J = np.zeros((2 * count, 2 * count)) if jacobian else None
        for block in range(self.blocks):
            start = block * n
            rows = start + np.arange(1, n - 1)
            cols = start + np.arange(n)
            r = self.r[block, 1:-1]
            D, D2 = self.D[block][1:-1], self.D2[block][1:-1]
            data = self.free[block]
            o, op, opp, K, Kp = (data[key] for key in ("omega", "domega", "ddomega", "K", "dK"))
            p = self.c / r
            phi = p + u[block, 1:-1]
            if np.any(phi <= 0):
                return np.full(2 * count, np.inf), J
            centered_u, centered_v = u[block]-u[block, 0], v[block]-v[block, 0]
            du = np.einsum("ij,j->i", D, centered_u, optimize=False)
            ddu = np.einsum("ij,j->i", D2, centered_u, optimize=False)
            dv = np.einsum("ij,j->i", D, centered_v, optimize=False)
            ddv = np.einsum("ij,j->i", D2, centered_v, optimize=False)
            q = 4 / 3 * r * dv
            C = 0.75 * op ** 2 - 0.5 * o * (opp + 2 * op / r)
            residual[rows] = (o ** 2 * (ddu + 2 * du / r) - o * op * (du - self.c / r ** 2)
                              + C * phi + 3 / 16 * o ** 6 * q ** 2 * phi ** -7
                              - K ** 2 * phi ** 5 / 12)
            residual[count + rows] = (ddv + 4 * dv / r - phi ** 6 * Kp / (2 * r * o ** 3)) / scale
            if jacobian:
                A = o[:, None] ** 2 * D2 + (2 * o ** 2 / r - o * op)[:, None] * D
                A[np.arange(n - 2), np.arange(1, n - 1)] += (
                    C - 21 / 16 * o ** 6 * q ** 2 * phi ** -8 - 5 / 12 * K ** 2 * phi ** 4)
                J[np.ix_(rows, cols)] = A
                J[np.ix_(rows, count + cols)] = (0.5 * o ** 6 * r * q * phi ** -7 * scale)[:, None] * D
                J[np.ix_(count + rows, count + cols)] = D2 + (4 / r)[:, None] * D
                J[count + rows, rows] = -3 * phi ** 5 * Kp / (r * o ** 3 * scale)
        # Each block endpoint supplies one row for each field.  At an interface
        # the left row imposes value continuity, the right derivative continuity.
        for field, values in enumerate((u, v / scale)):
            offset = field * count
            residual[offset] = np.dot(self.D[0, 0], values[0]-values[0, 0])
            residual[offset + count - 1] = values[-1, -1] - ((1 - self.c) if field == 0 else 0.0)
            if jacobian:
                J[offset, offset:offset + n] = self.D[0, 0]
                J[offset + count - 1, offset + count - 1] = 1
            for block in range(self.blocks - 1):
                left = (block + 1) * n - 1
                right = left + 1
                residual[offset + left] = values[block, -1] - values[block + 1, 0]
                residual[offset + right] = (np.dot(self.D[block, -1], values[block]-values[block, 0])
                    - np.dot(self.D[block + 1, 0], values[block + 1]-values[block + 1, 0]))
                if jacobian:
                    J[offset + left, offset + left] = 1
                    J[offset + left, offset + right] = -1
                    J[offset + right, offset + block * n:offset + (block + 1) * n] = self.D[block, -1]
                    J[offset + right, offset + (block + 1) * n:offset + (block + 2) * n] = -self.D[block + 1, 0]
        return residual, J

    def solve(self, guess="perturbed", amplitude=0.08, tolerance=2e-11, max_iterations=35):
        state = self.initial_guess(guess, amplitude) if isinstance(guess, str) else np.asarray(guess).copy()
        history = []
        converged = False
        for iteration in range(max_iterations):
            residual, J = self.residual_jacobian(state)
            # Row equilibration is only linear-algebra scaling: all zeros and
            # all nonlinear coupling terms are unchanged.
            row_scale = 1 / np.maximum(np.sum(np.abs(J), axis=1), 1.0)
            merit = np.max(np.abs(row_scale * residual))
            delta = solve(row_scale[:, None] * J, -row_scale * residual, assume_a="gen")
            raw_correction = np.max(np.abs(delta) / (1 + np.abs(state)))
            correction = self.correction_norm(state, delta)
            alpha = 1.0
            while alpha >= 2 ** -18:
                trial = state + alpha * delta
                trial_residual, _ = self.residual_jacobian(trial, jacobian=False)
                trial_merit = np.max(np.abs(row_scale * trial_residual))
                if np.isfinite(trial_merit) and (trial_merit <= merit * (1 - 1e-4 * alpha) or correction < tolerance):
                    break
                alpha *= 0.5
            history.append({"iteration": iteration, "scaled_residual": float(merit),
                            "relative_correction": float(correction),
                            "raw_chart_relative_correction": float(raw_correction), "step_length": alpha})
            if alpha < 2 ** -18:
                break
            state = trial
            if correction < tolerance and trial_merit < tolerance:
                converged = True
                break
        return RadialResult(self, state, history, converged)

    def correction_norm(self, state, delta):
        return float(np.max(np.abs(delta)/(1+np.abs(state))))


@dataclass
class RadialOuterChartResult(RadialResult):
    @property
    def u(self):
        values = self.values[:self.problem.count].reshape(self.problem.blocks, -1).copy()
        r = self.problem.r[-1]
        omega = (1-r*r)/2
        values[-1] = 1+omega**3*values[-1]-self.problem.c/r
        return values

    def outer_w(self, radius):
        radius = np.asarray(radius, dtype=float)
        a, b = self.problem.breaks[-2:]
        data = self.values[:self.problem.count].reshape(self.problem.blocks, -1)[-1]
        coefficients = dct((data-data[0])[::-1], type=1)/(len(data)-1)
        coefficients[[0, -1]] *= .5
        coordinate = 2*(radius-a)/(b-a)-1
        value = data[0]+np.polynomial.chebyshev.chebval(coordinate, coefficients)
        first = np.polynomial.chebyshev.chebval(coordinate, np.polynomial.chebyshev.chebder(coefficients, scl=2/(b-a)))
        second = np.polynomial.chebyshev.chebval(coordinate, np.polynomial.chebyshev.chebder(coefficients, m=2, scl=2/(b-a)))
        return value, first, second

    def evaluate(self, radius):
        radius = np.asarray(radius, dtype=float)
        out = super().evaluate(radius)
        outer = radius >= self.problem.breaks[-2]
        r = radius[outer]
        w, wp, wpp = self.outer_w(r)
        omega, op, opp = (1-r*r)/2, -r, -np.ones_like(r)
        phi = 1+omega**3*w
        phip = omega**3*wp+3*omega**2*op*w
        phipp = omega**3*wpp+6*omega**2*op*wp+(6*omega*op**2+3*omega**2*opp)*w
        out["phi"][outer], out["dphi"][outer], out["ddphi"][outer] = phi, phip, phipp
        out["u"][outer] = phi-self.problem.c/r
        out["du"][outer] = phip+self.problem.c/r**2
        out["ddu"][outer] = phipp-2*self.problem.c/r**3
        return out

    def diagnostics(self, points_per_block=81):
        report = super().diagnostics(points_per_block)
        w, wp, _ = self.outer_w(np.array([1.]))
        report.update(outer_chart=True, scri_w=float(w[0]), scri_w_robin=float(wp[0]+3*w[0]))
        return report


class RadialOuterChartProblem(RadialProblem):
    """Equivalent smooth outer-collar chart phi=1+Omega^3 w.

    This optional diagnostic retains the original interior u and both vector
    fields.  Its endpoint row is w_r+3w=0, derived from the divided equation;
    the free coefficient w(1) is not prescribed.  The chart is valid only for
    an exact flat, K=-3, Omega=(1-r^2)/2 collar with smooth CTT curvature.
    """
    outer_chart = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        r = self.r[-1]
        free = self.reference.free_data(r)
        if not (np.allclose(free["omega"], (1-r*r)/2, atol=2e-14, rtol=0)
                and np.allclose(free["K"], -3, atol=2e-14, rtol=0)):
            raise ValueError("outer chart requires the exact CMC collar")

    def initial_guess(self, kind="perturbed", amplitude=.08):
        state = super().initial_guess(kind, amplitude)
        # An arbitrary smooth coefficient guess; no mass/endpoint coefficient
        # from the exact solution is supplied to the nonlinear problem.
        r = self.r[-1]
        state[self.count-self.n:self.count] = .05*(1+3*(1-r))
        return state

    def correction_norm(self, state, delta):
        # Compare the same physical scalar correction as the original chart.
        # Near scri, float64-sized delta_phi appears as an amplified delta_w;
        # demanding the unscaled w correction match a u tolerance would create
        # false Newton failures.  Residual and Robin gates remain unchanged.
        relative = np.abs(delta)/(1+np.abs(state))
        start = self.count-self.n
        omega = (1-self.r[-1]**2)/2
        phi = 1+omega**3*state[start:self.count]
        relative[start:self.count] = np.abs(omega**3*delta[start:self.count])/(1+np.abs(phi))
        return float(np.max(relative))

    def residual_jacobian(self, state, jacobian=True):
        n, count, scale = self.n, self.count, self.vector_scale
        start = count-n
        rnode = self.r[-1]
        onode = (1-rnode*rnode)/2
        w = np.asarray(state[start:count])
        converted = np.array(state, copy=True)
        converted[start:count] = 1+onode**3*w-self.c/rnode
        residual, J = super().residual_jacobian(converted, jacobian)
        if not np.all(np.isfinite(residual)):
            return residual, J
        if jacobian:
            J[:, start:count] *= onode[None, :]**3
        rows = start+np.arange(1, n-1)
        columns = start+np.arange(n)
        r, omega = rnode[1:-1], onode[1:-1]
        op = -r
        D, D2 = self.D[-1][1:-1], self.D2[-1][1:-1]
        wp = np.einsum("ij,j->i", D, w-w[0], optimize=False)
        wpp = np.einsum("ij,j->i", D2, w-w[0], optimize=False)
        vi = np.asarray(state[count+start:2*count])*scale
        vp = np.einsum("ij,j->i", D, vi-vi[0], optimize=False)
        wi = w[1:-1]
        phi = 1+omega**3*wi
        if np.any(phi <= 0):
            return np.full(2*count, np.inf), J
        q = 4*r*vp/3
        residual[rows] = (omega*(wpp+2*wp/r)+5*op*wp-15*wi
            -7.5*omega**2*wi**2-7.5*omega**5*wi**3-3.75*omega**8*wi**4-.75*omega**11*wi**5
            +3/16*omega**2*q**2*phi**-7)
        if jacobian:
            J[rows] = 0
            block = omega[:, None]*D2+(2*omega/r+5*op)[:, None]*D
            block[np.arange(n-2), np.arange(1, n-1)] += (-15-15*omega**2*wi
                -22.5*omega**5*wi**2-15*omega**8*wi**3-3.75*omega**11*wi**4
                -21/16*omega**5*q**2*phi**-8)
            J[np.ix_(rows, columns)] = block
            J[np.ix_(rows, count+columns)] = (.5*omega**2*r*q*phi**-7*scale)[:, None]*D
        # Scalar derivative continuity uses analytic chart conversion, not
        # differentiation of rounded values of 1+Omega^3 w.
        previous = np.asarray(state[start-n:start])
        left_derivative = np.dot(self.D[-2, -1], previous-previous[0])-self.c/rnode[0]**2
        right_derivative = onode[0]**3*np.dot(self.D[-1, 0], w-w[0])-3*onode[0]**2*rnode[0]*w[0]
        residual[start] = left_derivative-right_derivative
        residual[count-1] = np.dot(self.D[-1, -1], w-w[0])+3*w[-1]
        if jacobian:
            J[start] = 0
            J[start, start-n:start] = self.D[-2, -1]
            J[start, start:count] = -onode[0]**3*self.D[-1, 0]
            J[start, start] += 3*onode[0]**2*rnode[0]
            J[count-1] = 0
            J[count-1, start:count] = self.D[-1, -1]
            J[count-1, count-1] += 3
        return residual, J

    def solve(self, *args, **kwargs):
        result = super().solve(*args, **kwargs)
        return RadialOuterChartResult(result.problem, result.values, result.iterations, result.converged)


def main():
    import argparse
    from hyperboloidal_reference import SchwarzschildReference
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=28)
    parser.add_argument("--guess", choices=("perturbed", "simple"), default="perturbed")
    parser.add_argument("--amplitude", type=float, default=0.08)
    args = parser.parse_args()
    result = RadialProblem(SchwarzschildReference(), args.nodes).solve(args.guess, args.amplitude)
    report = result.diagnostics()
    report["iterations"] = result.iterations
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if result.converged else 1)


if __name__ == "__main__":
    main()
