"""Full-angular, multidomain spectral grid for compact-domain constraints.

This module supplies differentiation and boundary rows, not an initial-data
solver.  A coefficient array has shape ``(nr, (lmax + 1)**2)`` and represents
Cartesian scalar components in real orthonormal spherical harmonics.  Every
azimuthal mode is retained.  Radial domains use ascending Chebyshev--Lobatto
points; both copies of an interface are independent unknowns until continuity
rows are imposed.

Cartesian derivatives at r=0 are deliberately zero placeholders.  The
corresponding PDE rows must be replaced by regularity conditions; use
``derivative_valid`` when inspecting pointwise derivative errors.  This grid
does not by itself regularize off-origin punctures or qualify binary data.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
try:
    from scipy.special import sph_harm
except ImportError:
    from scipy.special import sph_harm_y as _sph_harm_y
    def sph_harm(m, n, phi, theta):
        return _sph_harm_y(n, m, theta, phi)


def _real_harmonics(lmax, theta, phi):
    """Values and analytic theta/phi derivatives, away from the polar axes."""
    modes = [(ell, m) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
    values = np.empty((theta.size, len(modes)))
    dtheta = np.empty_like(values)
    dphi = np.empty_like(values)
    # Use the angular-momentum recurrence rather than differentiating a
    # polynomial interpolant of P_l^m(mu), which is not polynomial for odd m.
    for column, (ell, m) in enumerate(modes):
        order = abs(m)
        z = sph_harm(order, ell, phi, theta)
        dz = order / np.tan(theta) * z
        if order < ell:
            dz += np.sqrt((ell - order) * (ell + order + 1)) * np.exp(-1j * phi) * sph_harm(order + 1, ell, phi, theta)
        scale = np.sqrt(2.0) * (-1.0) ** order if order else 1.0
        if m < 0:
            values[:, column] = scale * z.imag
            dtheta[:, column] = scale * dz.imag
            dphi[:, column] = scale * order * z.real
        else:
            values[:, column] = scale * z.real
            dtheta[:, column] = scale * dz.real
            dphi[:, column] = -scale * order * z.imag
    return modes, values, dtheta, dphi


def _lobatto(count, lower, upper):
    if not isinstance(count, (int, np.integer)) or count < 3:
        raise ValueError("each radial domain needs at least three Lobatto points")
    t = -np.cos(np.pi * np.arange(count) / (count - 1))
    radius = lower + (upper - lower) * (1 + t) / 2
    radius[0], radius[-1] = lower, upper
    weights = (-1.0) ** np.arange(count)
    weights[[0, -1]] *= 0.5
    difference = radius[:, None] - radius[None, :]
    np.fill_diagonal(difference, 1)
    first = weights[None, :] / weights[:, None] / difference
    np.fill_diagonal(first, 0)
    np.fill_diagonal(first, -first.sum(axis=1))
    second = np.einsum("ij,jk->ik", first, first, optimize=False)
    np.fill_diagonal(second, 0)
    np.fill_diagonal(second, -second.sum(axis=1))
    return radius, first, second


class SphericalChebyshevGrid:
    """Real spherical harmonics on an arbitrary radial domain partition.

    Parameters
    ----------
    radial_bounds : sequence
        Domain edges, normally ``(0, ..., 1)``; an inner radius above zero
        instead defines an excised shell.
    radial_points : int or sequence
        Lobatto point count per domain, including each domain's endpoints.
    lmax : int
        Largest angular degree; all ``-ell <= m <= ell`` are present.
    ntheta, nphi : optional int
        Product quadrature sizes.  Minimum sizes ``lmax+3`` and
        ``2*(lmax+3)+1`` retain the L+1 Cartesian-gradient closure without
        angular aliasing in the Hessian construction.  Nonlinear equations
        may require additional quadrature and a separate aliasing audit.

    ``Y[a,m]`` evaluates coefficients at angular point a, and
    ``projection[m,a]`` integrates against the same real harmonic.  The
    quadrature weights sum to 4*pi.  The m>0 real modes are cosine modes,
    m<0 are sine modes, with the Condon--Shortley phase removed; hence the
    three ell=1 modes are proportional to y, z and x, respectively.
    """

    def __init__(self, radial_bounds=(0.0, 1.0), radial_points=16, lmax=4,
                 ntheta=None, nphi=None):
        if not isinstance(lmax, (int, np.integer)) or lmax < 0:
            raise ValueError("lmax must be a nonnegative integer")
        bounds = np.asarray(radial_bounds, dtype=float)
        if bounds.ndim != 1 or bounds.size < 2 or not np.all(np.isfinite(bounds)) or bounds[0] < 0 or np.any(np.diff(bounds) <= 0):
            raise ValueError("radial_bounds must be finite, nonnegative and strictly increasing")
        if isinstance(radial_points, (int, np.integer)):
            counts = [int(radial_points)] * (bounds.size - 1)
        else:
            counts = list(radial_points)
        if len(counts) != bounds.size - 1:
            raise ValueError("one radial point count is required per domain")
        for count in counts:
            if not isinstance(count, (int, np.integer)) or count < 3:
                raise ValueError("each radial domain needs at least three Lobatto points")
        self.radial_bounds = bounds.copy()
        self.radial_points = tuple(int(n) for n in counts)
        self.lmax = int(lmax)
        self.nr = sum(self.radial_points)
        self.nh = (self.lmax + 1) ** 2
        self.r = np.empty(self.nr)
        self.Dr = np.zeros((self.nr, self.nr))
        self.Drr = np.zeros_like(self.Dr)
        self.domains = []
        self.interfaces = []
        start = 0
        for domain, count in enumerate(self.radial_points):
            rows = slice(start, start + count)
            self.domains.append(rows)
            r, first, second = _lobatto(count, bounds[domain], bounds[domain + 1])
            self.r[rows] = r
            self.Dr[rows, rows] = first
            self.Drr[rows, rows] = second
            start += count
            if domain + 1 < len(self.radial_points):
                self.interfaces.append((start - 1, start))
        self.domains = tuple(self.domains)
        self.interfaces = tuple(self.interfaces)
        self.derivative_valid = self.r > 0
        self.inverse_r = np.zeros_like(self.r)
        self.inverse_r[self.derivative_valid] = 1 / self.r[self.derivative_valid]
        minimum_theta, minimum_phi = self.lmax + 3, 2 * (self.lmax + 3) + 1
        ntheta = minimum_theta if ntheta is None else ntheta
        nphi = minimum_phi if nphi is None else nphi
        if not isinstance(ntheta, (int, np.integer)) or ntheta < minimum_theta:
            raise ValueError(f"ntheta must be an integer at least {minimum_theta}")
        if not isinstance(nphi, (int, np.integer)) or nphi < minimum_phi:
            raise ValueError(f"nphi must be an integer at least {minimum_phi}")
        self.ntheta, self.nphi = int(ntheta), int(nphi)
        self.na = self.ntheta * self.nphi
        mu, weight = leggauss(self.ntheta)
        phi = 2 * np.pi * np.arange(self.nphi) / self.nphi
        self.mu = np.repeat(mu, self.nphi)
        self.theta = np.arccos(self.mu)
        self.phi = np.tile(phi, self.ntheta)
        self.weights = np.repeat(weight, self.nphi) * (2 * np.pi / self.nphi)
        sin_theta = np.sin(self.theta)
        cos_phi, sin_phi = np.cos(self.phi), np.sin(self.phi)
        self.directions = np.stack((sin_theta * cos_phi, sin_theta * sin_phi, self.mu), axis=-1)
        theta_hat = np.stack((self.mu * cos_phi, self.mu * sin_phi, -sin_theta), axis=-1)
        phi_hat = np.stack((-sin_phi, cos_phi, np.zeros(self.na)), axis=-1)
        all_modes, extended_y, extended_theta, extended_phi = _real_harmonics(self.lmax + 1, self.theta, self.phi)
        extended_tangent = extended_theta[:, :, None] * theta_hat[:, None, :] + (extended_phi / sin_theta[:, None])[:, :, None] * phi_hat[:, None, :]
        self.modes = tuple(all_modes[:self.nh])
        self.ell = np.array([ell for ell, _ in self.modes])
        self.Y = extended_y[:, :self.nh].copy()
        self.projection = self.Y.T * self.weights[None, :]
        self.tangent = extended_tangent[:, :self.nh, :].copy()
        self.x = self.r[:, None, None] * self.directions[None, :, :]
        self.xyz = self.x

        # Differentiate each Cartesian component of the angular gradient in
        # an L+1 basis.  n_i Y_lm and T_i Y_lm both live in that closure.  This
        # avoids loss of the highest-l gradient mode and never differentiates
        # sampled 1/r radial data across the center.
        extended_projection = extended_y.T * self.weights[None, :]
        tangent_coefficients = np.einsum("ma,ani->mni", extended_projection, self.tangent, optimize=True)
        tangent_derivative = np.einsum("mni,amj->anij", tangent_coefficients, extended_tangent, optimize=True)
        n = self.directions
        self._hessian_second_angular = tangent_derivative - self.tangent[:, :, :, None] * n[:, None, None, :]
        transverse = np.eye(3)[None, :, :] - n[:, :, None] * n[:, None, :]
        self._hessian_first_angular = (
            self.tangent[:, :, :, None] * n[:, None, None, :]
            + n[:, None, :, None] * self.tangent[:, :, None, :]
            + self.Y[:, :, None, None] * transverse[:, None, :, :]
        )
        self.boundary_row_indices = tuple(sorted({0, self.nr - 1, *(p for pair in self.interfaces for p in pair)}))
        self.interior_rows = np.ones(self.nr, dtype=bool)
        self.interior_rows[list(self.boundary_row_indices)] = False

    def _coefficients(self, coefficients, scalar=False):
        value = np.asarray(coefficients, dtype=float)
        if value.ndim < 2 or value.shape[:2] != (self.nr, self.nh) or (scalar and value.ndim != 2):
            raise ValueError(f"coefficients require shape ({self.nr}, {self.nh})" + ("" if scalar else " with optional trailing components"))
        return value

    def evaluate(self, coefficients):
        """Evaluate coefficients; arbitrary trailing component axes are kept."""
        value = self._coefficients(coefficients)
        return np.einsum("rm...,am->ra...", value, self.Y, optimize=True)

    def project(self, values):
        """Quadrature projection of (nr, na, ...) values onto all retained modes."""
        value = np.asarray(values, dtype=float)
        if value.ndim < 2 or value.shape[:2] != (self.nr, self.na):
            raise ValueError(f"values require shape ({self.nr}, {self.na}) with optional trailing components")
        # Put the angular axis first so the same compensated projection is
        # used for fields, vector components and boundary data.
        return np.moveaxis(self.project_angular(np.moveaxis(value, 1, 0)), 0, 1)

    def project_angular(self, values):
        """Project (na, ...) angular data, integrating its constant exactly.

        Subtract one angular sample before quadrature and restore its exact
        ell=0 integral.  This preserves the polynomial quadrature while
        preventing a large constant from leaking into tiny higher modes.
        """
        value = np.asarray(values, dtype=float)
        if value.ndim < 1 or value.shape[0] != self.na:
            raise ValueError(f"angular values require leading extent {self.na}")
        anchor = value[0]
        result = np.einsum("a...,ma->m...", value-anchor, self.projection, optimize=True)
        result[0] += np.sqrt(4*np.pi)*anchor
        return result

    def radial_derivative(self, coefficients, order=1):
        """Differentiate after removing each domain's constant anchor value.

        This is the same polynomial derivative in exact arithmetic.  Removing
        the constant before applying a narrow-domain differentiation matrix
        avoids cancellation proportional to its large entries, and makes a
        coefficient constant on a domain differentiate to exactly zero.
        """
        c = self._coefficients(coefficients)
        if order not in (1, 2):
            raise ValueError("radial derivative order must be one or two")
        matrix = self.Dr if order == 1 else self.Drr
        result = np.empty_like(c)
        for rows in self.domains:
            difference = c[rows] - c[rows.start]
            result[rows] = np.einsum("ij,j...->i...", matrix[rows, rows], difference, optimize=False)
        return result

    def gradient(self, coefficients):
        """Cartesian gradient, shape (nr, na, 3); center rows are placeholders."""
        c = self._coefficients(coefficients, scalar=True)
        derivative = self.radial_derivative(c)
        radial = np.einsum("rm,am->ra", derivative, self.Y, optimize=False)
        angular = np.einsum("rm,ami->rai", c, self.tangent, optimize=True)
        result = radial[:, :, None] * self.directions[None, :, :] + angular * self.inverse_r[:, None, None]
        result[~self.derivative_valid] = 0
        return result

    def hessian(self, coefficients):
        """Cartesian Hessian using the complete L+1 angular-gradient closure."""
        c = self._coefficients(coefficients, scalar=True)
        cr = self.radial_derivative(c)
        crr = self.radial_derivative(c, order=2)
        n = self.directions
        radial_second = np.einsum("rm,am->ra", crr, self.Y, optimize=False)
        result = radial_second[:, :, None, None] * n[None, :, :, None] * n[None, :, None, :]
        result += np.einsum("rm,amij->raij", cr, self._hessian_first_angular, optimize=True) * self.inverse_r[:, None, None, None]
        result += np.einsum("rm,amij->raij", c, self._hessian_second_angular, optimize=True) * self.inverse_r[:, None, None, None] ** 2
        result[~self.derivative_valid] = 0
        return result

    def laplacian(self, coefficients):
        """Scalar Cartesian Laplacian; independent check of the Hessian trace."""
        c = self._coefficients(coefficients, scalar=True)
        value = self.radial_derivative(c, order=2)
        value += 2 * self.inverse_r[:, None] * self.radial_derivative(c)
        value -= self.inverse_r[:, None] ** 2 * (self.ell * (self.ell + 1))[None, :] * c
        result = np.einsum("rm,am->ra", value, self.Y, optimize=False)
        result[~self.derivative_valid] = 0
        return result

    def _boundary_coefficients(self, data, component_shape=()):
        value = np.asarray(data, dtype=float)
        if value.ndim == 0:
            out = np.zeros((self.nh,) + component_shape)
            out[0] = np.sqrt(4 * np.pi) * value
            return out
        if value.shape == (self.nh,) + component_shape:
            return value
        if value.shape == (self.na,) + component_shape:
            return self.project_angular(value)
        if component_shape and value.shape == component_shape:
            out = np.zeros((self.nh,) + component_shape)
            out[0] = np.sqrt(4 * np.pi) * value
            return out
        raise ValueError("boundary data must be a physical constant, harmonic coefficients, or angular point values")

    def interface_residuals(self, coefficients):
        """Pairs (value jump, radial derivative jump), both in harmonic modes."""
        c = self._coefficients(coefficients)
        derivative = self.radial_derivative(c)
        return tuple((c[left] - c[right], derivative[left] - derivative[right]) for left, right in self.interfaces)

    def boundary_rows(self, residual, coefficients=None, outer_value=0.0, inner_value=0.0):
        """Replace boundary residual rows, or return their index/value mapping.

        ``boundary_rows(residual, coefficients, outer_value)`` returns a copy
        of the residual with the constraints applied.  With coefficients
        omitted, the first argument is the unknown array and a dictionary of
        replacement rows is returned.  Trailing component axes are retained.

        At r=0, ell=0 uses d_r f=0 and ell>0 uses f=0.  A positive inner
        radius instead uses Dirichlet data.  Each interface consumes its
        left row for value continuity and right row for d_r continuity.
        The outer row is Dirichlet.  These helpers impose no momentum/scri
        physics: a coupled solver must supply its correctly derived rows.
        """
        c = self._coefficients(residual if coefficients is None else coefficients)
        derivative = self.radial_derivative(c)
        component_shape = c.shape[2:]
        rows = {}
        if self.r[0] == 0:
            rows[0] = c[0].copy()
            rows[0][0] = derivative[0, 0]
        else:
            rows[0] = c[0] - self._boundary_coefficients(inner_value, component_shape)
        rows[self.nr - 1] = c[-1] - self._boundary_coefficients(outer_value, component_shape)
        for left, right in self.interfaces:
            rows[left] = c[left] - c[right]
            rows[right] = derivative[left] - derivative[right]
        if coefficients is None:
            return rows
        result = self._coefficients(residual).copy()
        if result.shape != c.shape:
            raise ValueError("residual and coefficients must have identical shapes")
        for row, constraint in rows.items():
            result[row] = constraint
        return result

    def apply_boundary_conditions(self, residual, coefficients, outer_value=0.0,
                                  inner_value=0.0, inplace=False):
        """Apply ``boundary_rows`` to an (nr, nh) coefficient residual."""
        value = self._coefficients(residual)
        result = value if inplace else value.copy()
        for row, constraint in self.boundary_rows(coefficients, outer_value=outer_value, inner_value=inner_value).items():
            result[row] = constraint
        return result

    def radial_boundary_matrix(self, matrix, ell):
        """Replace homogeneous boundary/interface rows of a radial operator.

        Mutates and returns the supplied (nr, nr) floating-point matrix.
        This is the linear counterpart of ``boundary_rows`` for one angular
        degree, useful when factoring an approximate mode-separated inverse.
        """
        if not isinstance(matrix, np.ndarray) or matrix.shape != (self.nr, self.nr) or matrix.dtype.kind != 'f':
            raise ValueError("matrix must be a floating-point ndarray of shape (nr, nr)")
        if not isinstance(ell, (int, np.integer)) or ell < 0:
            raise ValueError("ell must be a nonnegative integer")
        for row in self.boundary_row_indices:
            matrix[row] = 0
        if self.r[0] == 0 and ell == 0:
            matrix[0] = self.Dr[0]
        else:
            matrix[0, 0] = 1
        matrix[-1, -1] = 1
        for left, right in self.interfaces:
            matrix[left, left], matrix[left, right] = 1, -1
            matrix[right] = self.Dr[left] - self.Dr[right]
        return matrix


# Short alias for callers; one implementation and one coefficient convention.
HyperboloidalGrid = SphericalChebyshevGrid
