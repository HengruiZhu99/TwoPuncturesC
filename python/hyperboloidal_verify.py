"""Independent off-grid ADM observer for the flat-conformal CTT backend.

This module never calls the elliptic residual, its Jacobian, or the grid's
derivative matrices.  Its supported free metric is explicitly h_ij=delta_ij;
nonzero TT seeds require an independent callable seed evaluator.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BarycentricInterpolator
try:
    from scipy.special import sph_harm
except ImportError:
    from scipy.special import sph_harm_y as _sph_harm_y
    def sph_harm(m, n, phi, theta):
        return _sph_harm_y(n, m, theta, phi)
from scipy.fft import dct


def real_harmonic_values_and_tangents(lmax, directions):
    """Same real-harmonic convention as the solver; no coordinate-pole divide.

    Cartesian angular gradients follow T Y = -i n cross (L Y), with the
    angular-momentum ladder acting on the complex harmonics.  This expression
    is regular on the polar axes and retains every azimuthal mode.
    """
    n = np.asarray(directions, dtype=float)
    theta = np.arccos(np.clip(n[:, 2], -1, 1))
    azimuth = np.arctan2(n[:, 1], n[:, 0])
    modes = [(ell, m) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
    Y = np.empty((len(n), len(modes)))
    tangent = np.empty((len(n), len(modes), 3))
    for column, (ell, m) in enumerate(modes):
        order = abs(m)
        z = sph_harm(order, ell, azimuth, theta)
        up = (np.sqrt((ell - order) * (ell + order + 1)) *
              sph_harm(order + 1, ell, azimuth, theta)) if order < ell else np.zeros_like(z)
        down = (np.sqrt((ell + order) * (ell - order + 1)) *
                sph_harm(order - 1, ell, azimuth, theta)) if order > -ell else np.zeros_like(z)
        angular_momentum = np.stack(((up + down) / 2, (up - down) / (2j), order * z), axis=-1)
        complex_tangent = -1j * np.cross(n, angular_momentum)
        scale = np.sqrt(2) * (-1.) ** order if order else 1.
        component = np.imag if m < 0 else np.real
        Y[:, column] = scale * component(z)
        tangent[:, column] = scale * component(complex_tangent)
    return Y, tangent


class FlatCTTSampler:
    """Sample solved coefficients at arbitrary nonpuncture Cartesian points.

    ``coefficients`` have shape (nr,nh,4): regular u and Cartesian W^i.
    ``free_data`` is a callable of radius returning Omega jets and K, but no
    reference solution is required.  ``punctures`` expose coefficient/center.
    """
    def __init__(self, grid, coefficients, punctures, free_data, seed=None, outer_chart=False):
        self.grid = grid
        self.coefficients = np.asarray(coefficients, dtype=float).reshape(grid.nr, grid.nh, 4).copy()
        self.punctures = tuple(punctures)
        self.free_data = free_data
        self.seed = seed
        self.outer_chart = bool(outer_chart)
        if self.outer_chart:
            collar = grid.r[grid.domains[-1]]
            check = free_data(collar)
            if not (np.allclose(check["omega"], (1-collar**2)/2, atol=2e-14, rtol=0)
                    and np.allclose(check["K"], -3, atol=2e-14, rtol=0)):
                raise ValueError("outer scalar chart requires the exact flat/CMC Omega collar")
        self.interpolants, self.anchors, self.derivative_coefficients = [], [], []
        for rows in grid.domains:
            data = self.coefficients[rows]
            anchor = data[0].copy()
            weights = (-1.) ** np.arange(len(data))
            weights[[0, -1]] *= .5
            self.interpolants.append(BarycentricInterpolator(grid.r[rows], data-anchor, axis=0, wi=weights))
            self.anchors.append(anchor)
            coefficients = dct((data-anchor)[::-1], type=1, axis=0) / (len(data)-1)
            coefficients[[0, -1]] *= .5
            width = grid.r[rows][-1]-grid.r[rows][0]
            self.derivative_coefficients.append(np.polynomial.chebyshev.chebder(coefficients, scl=2/width, axis=0))

    @classmethod
    def from_problem(cls, problem, state, free_data, seed=None):
        if seed is None and np.any(problem.seed != 0):
            raise ValueError("nonzero CTT seed requires an independent off-grid seed evaluator")
        return cls(problem.grid, problem.unpack(state), problem.punctures, free_data, seed,
                   outer_chart=getattr(problem, "outer_chart", False))

    def regular_fields(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError("points must have shape (...,3)")
        leading = points.shape[:-1]
        x = points.reshape(-1, 3)
        r = np.linalg.norm(x, axis=1)
        if (np.any(r == 0) or np.any(r < self.grid.radial_bounds[0])
                or np.any(r > self.grid.radial_bounds[-1] + 2e-14)):
            raise ValueError("sampler excludes the coordinate origin and points outside its domain")
        r = np.minimum(r, self.grid.radial_bounds[-1])
        n = x / r[:, None]
        Y, tangent = real_harmonic_values_and_tangents(self.grid.lmax, n)
        block = np.searchsorted(self.grid.radial_bounds, r, side="right") - 1
        block = np.clip(block, 0, len(self.interpolants) - 1)
        coefficient = np.empty((len(r), self.grid.nh, 4))
        radial_derivative = np.empty_like(coefficient)
        for index, interpolant in enumerate(self.interpolants):
            mask = block == index
            if np.any(mask):
                coefficient[mask] = self.anchors[index] + interpolant(r[mask])
                a, b = self.grid.radial_bounds[index:index+2]
                coordinate = 2*(r[mask]-a)/(b-a)-1
                derivative = self.derivative_coefficients[index]
                basis = np.polynomial.chebyshev.chebvander(coordinate, len(derivative)-1)
                radial_derivative[mask] = np.einsum("pn,nhf->phf", basis, derivative, optimize=False)
        value = np.einsum("phf,ph->pf", coefficient, Y, optimize=False)
        radial = np.einsum("phf,ph->pf", radial_derivative, Y, optimize=False)
        derivative = radial[:, :, None] * n[:, None, :]
        derivative += np.einsum("phf,phi->pfi", coefficient, tangent, optimize=False) / r[:, None, None]
        singular = np.zeros_like(r)
        singular_gradient = np.zeros_like(x)
        for puncture in self.punctures:
            displacement = x - np.asarray(puncture.center)
            distance = np.linalg.norm(displacement, axis=1)
            if np.any(distance == 0):
                raise ValueError("sampling an exact puncture is undefined")
            singular += puncture.coefficient / distance
            singular_gradient -= puncture.coefficient * displacement / distance[:, None] ** 3
        free = self.free_data(r)
        omega = np.asarray(free["omega"])
        K = np.asarray(free["K"])
        phi = value[:, 0] + singular
        grad_phi = derivative[:, 0] + singular_gradient
        if self.outer_chart:
            outer = block == len(self.interpolants)-1
            w = value[outer, 0]
            om = omega[outer]
            grad_omega = np.asarray(free["domega"])[outer, None]*n[outer]
            phi[outer] = 1+om**3*w
            grad_phi[outer] = om[:, None]**3*derivative[outer, 0]+3*om[:, None]**2*w[:, None]*grad_omega
        dW = derivative[:, 1:]
        divW = np.trace(dW, axis1=-2, axis2=-1)
        Ahat = dW + dW.swapaxes(-1, -2) - 2 / 3 * divW[:, None, None] * np.eye(3)
        if self.seed is not None:
            tensor = np.asarray(self.seed(x), dtype=float)
            if tensor.shape != Ahat.shape:
                raise ValueError("off-grid seed must return shape (...,3,3)")
            Ahat += tensor
        if np.any(phi <= 0) or not np.all(np.isfinite(phi)):
            raise ValueError("sampled conformal factor is not finite and positive")
        result = dict(x=x, radius=r, u=phi-singular, W=value[:, 1:], grad_u=grad_phi-singular_gradient,
                      scalar_chart=value[:, 0], grad_scalar_chart=derivative[:, 0],
                      grad_W=dW, phi=phi, grad_phi=grad_phi, Ahat=Ahat, omega=omega, K=K,
                      bar_chi=phi ** -4, bar_A=omega[:, None, None] ** 2 * phi[:, None, None] ** -6 * Ahat)
        return {key: data.reshape(leading + data.shape[1:]) for key, data in result.items()}

    def sample(self, points):
        """Physical ADM fields; scri itself uses regular_fields instead."""
        result = self.regular_fields(points)
        omega, phi = result["omega"], result["phi"]
        if np.any(omega <= 0):
            raise ValueError("physical ADM fields are singular at scri")
        psi = phi / np.sqrt(omega)
        gamma = psi[..., None, None] ** 4 * np.eye(3)
        A_cov = psi[..., None, None] ** -2 * result["Ahat"]
        K_cov = A_cov + result["K"][..., None, None] * gamma / 3
        result.update(psi=psi, gamma=gamma, inverse_gamma=psi[..., None, None] ** -4 * np.eye(3),
                      A_cov=A_cov, A_mixed=psi[..., None, None] ** -6 * result["Ahat"], K_cov=K_cov)
        return result

    def conformal(self, points):
        """Finite fields including exact scri; alias used by evolution exporters."""
        return self.regular_fields(points)

    def physical(self, points):
        """Physical ADM fields, explicitly rejecting Omega=0."""
        return self.sample(points)

    def export_points(self, path, points):
        """Portable physical and stored fields at explicitly supplied points."""
        np.savez_compressed(path, **self.sample(points))


def cartesian_constraints(sampler, points, step=1e-4):
    """Fourth-order Cartesian FD vacuum constraints of physical ADM fields.

    Ricci scalar uses the exact conformally-flat identity R=-8 psi^-5 Delta psi,
    but Delta is independently differenced in Cartesian coordinates. Momentum
    differentiates physical A^j_i, adds both physical Christoffel contractions,
    and independently differences K. No elliptic derivative or residual enters.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    h = np.broadcast_to(np.asarray(step, dtype=float), (len(points),))
    if np.any(h <= 0):
        raise ValueError("finite-difference steps must be positive")
    offsets = np.array([-2., -1., 1., 2.])
    probes = np.repeat(points[:, None, :], 13, axis=1)
    for axis in range(3):
        probes[:, 1 + 4 * axis:5 + 4 * axis, axis] += h[:, None] * offsets
    values = sampler.sample(probes)
    psi = values["psi"]
    first_weights = np.array([1., -8., 8., -1.])
    second_weights = np.array([-1., 16., 16., -1.])
    gradient_psi = np.empty_like(points)
    gradient_K = np.empty_like(points)
    derivative_A = np.empty((len(points), 3, 3, 3))
    laplacian_psi = np.zeros(len(points))
    for axis in range(3):
        rows = slice(1 + 4 * axis, 5 + 4 * axis)
        gradient_psi[:, axis] = np.sum(psi[:, rows] * first_weights, axis=1) / (12 * h)
        gradient_K[:, axis] = np.sum(values["K"][:, rows] * first_weights, axis=1) / (12 * h)
        laplacian_psi += (np.sum(psi[:, rows] * second_weights, axis=1) - 30 * psi[:, 0]) / (12 * h ** 2)
        derivative_A[:, axis] = np.einsum("pbij,b->pij", values["A_mixed"][:, rows], first_weights,
                                         optimize=False) / (12 * h[:, None, None])
    log_gradient = gradient_psi / psi[:, :1]
    identity = np.eye(3)
    connection = 2 * (np.einsum("ki,pj->pkij", identity, log_gradient)
                      + np.einsum("kj,pi->pkij", identity, log_gradient)
                      - np.einsum("ij,pk->pkij", identity, log_gradient))
    A = values["A_mixed"][:, 0]
    momentum = np.einsum("pjji->pi", derivative_A)
    momentum += np.einsum("pjjk,pki->pi", connection, A)
    momentum -= np.einsum("pkji,pjk->pi", connection, A)
    momentum -= 2 / 3 * gradient_K
    inverse = values["inverse_gamma"][:, 0]
    K_cov = values["K_cov"][:, 0]
    curvature_squared = np.einsum("pij,pkl,pik,pjl->p", inverse, inverse, K_cov, K_cov)
    ricci = -8 * psi[:, 0] ** -5 * laplacian_psi
    hamiltonian = ricci + values["K"][:, 0] ** 2 - curvature_squared
    momentum_norm = np.sqrt(np.einsum("pij,pi,pj->p", inverse, momentum, momentum))
    return dict(points=points, step=h.copy(), H=hamiltonian, M=momentum, M_norm=momentum_norm,
                Ricci=ricci, K_squared=curvature_squared, psi=psi[:, 0])


def constraint_step_study(sampler, points, base_step=1e-4, levels=3):
    """Report raw residuals and observer differences under h -> h/2."""
    records = []
    previous = None
    for level in range(levels):
        result = cartesian_constraints(sampler, points, np.asarray(base_step) / 2 ** level)
        record = dict(level=level, step_max=float(np.max(result["step"])),
                      H_linf=float(np.max(np.abs(result["H"]))),
                      M_component_linf=float(np.max(np.abs(result["M"]))),
                      M_norm_linf=float(np.max(result["M_norm"])))
        if previous is not None:
            record.update(H_observer_change=float(np.max(np.abs(result["H"] - previous["H"]))),
                          M_observer_change=float(np.max(np.abs(result["M"] - previous["M"]))))
        records.append(record)
        previous = result
    return records


def scri_compatibility(sampler, directions=None):
    """Continuum algebraic/tensor traces; no endpoint derivatives are replaced.

    These are initial-data checks in the existing alpha_bar=1, K=-3 chart,
    not a substitute for the coupled production boundary/clock audit.
    """
    if directions is None:
        directions = np.array([[1., 2., 3.], [-2., 1., .7], [.3, -1., 2.], [0., 0., 1.]])
    directions = np.array(directions, dtype=float, copy=True)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    data = sampler.regular_fields(directions)
    free = sampler.free_data(np.ones(len(directions)))
    op, opp = np.asarray(free["domega"]), np.asarray(free["ddomega"])
    grad_o = op[:, None] * directions
    hessian_o = ((opp - op)[:, None, None] * directions[:, :, None] * directions[:, None, :]
                 + op[:, None, None] * np.eye(3))
    g = data["grad_phi"]
    connection_hessian = 2 / data["phi"][:, None, None] * (
        g[:, :, None] * grad_o[:, None, :] + grad_o[:, :, None] * g[:, None, :]
        - np.einsum("pi,pi->p", g, grad_o)[:, None, None] * np.eye(3))
    penrose_hessian = data["bar_chi"][:, None, None] * (hessian_o - connection_hessian)
    target = penrose_hessian - np.trace(penrose_hessian, axis1=-2, axis2=-1)[:, None, None] * np.eye(3) / 3
    tensor = data["bar_A"] - target
    null_normal = data["bar_chi"] * np.sum(grad_o ** 2, axis=1) - data["K"] ** 2 / 9
    normal_phi = np.einsum("pi,pi->p", g, directions)
    result = dict(directions=directions, phi=data["phi"], normal_phi=normal_phi,
                tangential_phi=g - normal_phi[:, None] * directions,
                null_normal=null_normal, K_plus_3=data["K"] + 3, tensor=tensor,
                null_normal_linf=float(np.max(np.abs(null_normal))),
                tensor_linf=float(np.max(np.abs(tensor))),
                normal_phi_linf=float(np.max(np.abs(normal_phi))))
    if sampler.outer_chart:
        robin = np.einsum("pi,pi->p", data["grad_scalar_chart"], directions)+3*data["scalar_chart"]
        result.update(outer_robin=robin, outer_robin_linf=float(np.max(np.abs(robin))))
    return result


def schwarzschild_probe_points(reference):
    """Fixed nonspherical directions spanning the current benchmark regions."""
    radii = np.array([.5 * reference.puncture_radius, reference.puncture_radius,
                      2 * reference.puncture_radius, .3,
                      reference.r0 - .003, reference.r0 + .003,
                      reference.r_omega - .002, reference.r_omega + .002,
                      .82, .849, .875, .92, .968, .982, .995])
    directions = np.array([[1., 2., 3.], [-2., 1., .7], [.3, -1., 2.]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    return (radii[:, None, None] * directions[None, :, :]).reshape(-1, 3)
