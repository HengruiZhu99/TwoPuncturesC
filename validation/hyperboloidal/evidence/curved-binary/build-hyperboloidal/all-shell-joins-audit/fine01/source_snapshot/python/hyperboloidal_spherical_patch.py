"""Cartesian jets and reusable interpolation plans for a spherical shell.

This is a polynomial sampler, independent of puncture and scri charts.  It
retains all real spherical harmonics.  Angular derivatives use a complete
L+1 closure and a Cartesian angular-momentum formula that is regular at the
poles.  Radial derivatives are analytic polynomial derivatives, never
finite differences of sampled fields.  The coordinate origin is excluded.
"""

from __future__ import annotations

import numpy as np

from hyperboloidal_verify import real_harmonic_values_and_tangents


def _barycentric_rows(nodes, points):
    weights = (-1.)**np.arange(len(nodes))
    weights[[0, -1]] *= .5
    delta = np.asarray(points)[:, None]-nodes[None, :]
    exact = delta == 0
    rows = weights[None, :]/np.where(exact, 1., delta)
    hit = np.any(exact, axis=1)
    rows[hit] = exact[hit]
    rows /= rows.sum(axis=1)[:, None]
    return rows


class SphericalSamplingPlan:
    """Precomputed analytic sampling rows for a repeatedly used point set."""

    def __init__(self, patch, points, side="right"):
        self.patch = patch
        self.points = np.asarray(points, dtype=float).copy()
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not np.all(np.isfinite(self.points)):
            raise ValueError("points must be finite with shape (n,3)")
        if side not in ("left", "right"):
            raise ValueError("interface side must be left or right")
        g = patch.grid
        r = np.linalg.norm(self.points, axis=1)
        lower, upper = g.radial_bounds[[0, -1]]
        if np.any(r == 0) or np.any(r < lower-2e-14) or np.any(r > upper+2e-14):
            raise ValueError("sampling excludes the origin and points outside the spherical shell")
        self.r = np.clip(r, lower, upper)
        self.directions = self.points/r[:, None]
        self.blocks = np.clip(np.searchsorted(g.radial_bounds, self.r, side=side)-1, 0, len(g.domains)-1)
        self.radial_rows = []
        for index, domain in enumerate(g.domains):
            selected = np.flatnonzero(self.blocks == index)
            if not len(selected):
                continue
            value = _barycentric_rows(g.r[domain], self.r[selected])
            first = np.einsum("pi,ij->pj", value, g.Dr[domain, domain], optimize=False)
            second = np.einsum("pi,ij->pj", value, g.Drr[domain, domain], optimize=False)
            self.radial_rows.append((domain, selected, value, first, second))
        y, tangent = real_harmonic_values_and_tangents(g.lmax+1, self.directions)
        self.Y, self.tangent = y[:, :g.nh], tangent[:, :g.nh]
        tangent_derivative = np.einsum("mni,pmj->pnij", patch.tangent_coefficients, tangent, optimize=True)
        n = self.directions
        self.second_angular = tangent_derivative-self.tangent[:, :, :, None]*n[:, None, None, :]
        transverse = np.eye(3)[None]-n[:, :, None]*n[:, None, :]
        self.first_angular = (self.tangent[:, :, :, None]*n[:, None, None, :]
                              +n[:, None, :, None]*self.tangent[:, :, None, :]
                              +self.Y[:, :, None, None]*transverse[:, None])

    def values(self, coefficients):
        """Value-only interface interpolation, avoiding derivative work."""
        c, trailing = self.patch._checked(coefficients)
        g = self.patch.grid
        c = c.reshape(g.nr, g.nh, -1)
        value = np.empty((len(self.r), g.nh, c.shape[-1]))
        for domain, selected, w, _, _ in self.radial_rows:
            anchor = c[domain.start]
            value[selected] = anchor+np.einsum("pn,nmc->pmc", w, c[domain]-anchor, optimize=False)
        physical = np.einsum("pmc,pm->pc", value, self.Y, optimize=False)
        return physical.reshape((len(self.r),)+trailing)

    def field_jets(self, coefficients):
        c, trailing = self.patch._checked(coefficients)
        g = self.patch.grid
        c = c.reshape(g.nr, g.nh, -1)
        shape = (len(self.r), g.nh, c.shape[-1])
        value, first, second = np.empty(shape), np.empty(shape), np.empty(shape)
        for domain, selected, w, d, dd in self.radial_rows:
            anchor = c[domain.start]
            difference = c[domain]-anchor
            value[selected] = anchor+np.einsum("pn,nmc->pmc", w, difference, optimize=False)
            first[selected] = np.einsum("pn,nmc->pmc", d, difference, optimize=False)
            second[selected] = np.einsum("pn,nmc->pmc", dd, difference, optimize=False)
        physical = np.einsum("pmc,pm->pc", value, self.Y, optimize=False)
        dr = np.einsum("pmc,pm->pc", first, self.Y, optimize=False)
        drr = np.einsum("pmc,pm->pc", second, self.Y, optimize=False)
        n, r = self.directions, self.r
        gradient = dr[:, :, None]*n[:, None]+np.einsum("pmc,pmi->pci", value, self.tangent, optimize=True)/r[:, None, None]
        hessian = (drr[:, :, None, None]*n[:, None, :, None]*n[:, None, None, :]
                   +np.einsum("pmc,pmij->pcij", first, self.first_angular, optimize=True)/r[:, None, None, None]
                   +np.einsum("pmc,pmij->pcij", value, self.second_angular, optimize=True)/r[:, None, None, None]**2)
        p = len(r)
        return {"values": physical.reshape((p,)+trailing), "gradient": gradient.reshape((p,)+trailing+(3,)),
                "hessian": hessian.reshape((p,)+trailing+(3, 3))}

    __call__ = field_jets
    sample = field_jets


class SphericalPatch:
    """Adapt SphericalChebyshevGrid to flattened Cartesian point/jet arrays."""

    def __init__(self, grid):
        self.grid = grid
        self.xyz = np.asarray(grid.xyz).reshape(-1, 3)
        self.npoints = len(self.xyz)
        self.coefficient_shape = (grid.nr, grid.nh)
        if np.any(grid.r <= 0):
            raise ValueError("SphericalPatch requires a positive inner shell radius")
        extended_y, _ = real_harmonic_values_and_tangents(grid.lmax+1, grid.directions)
        extended_projection = extended_y.T*grid.weights[None, :]
        self.tangent_coefficients = np.einsum("ma,ani->mni", extended_projection, grid.tangent, optimize=True)

    def _checked(self, coefficients):
        c = np.asarray(coefficients, dtype=float)
        if c.shape[:2] != self.coefficient_shape or not np.all(np.isfinite(c)):
            raise ValueError(f"finite coefficients require leading shape {self.coefficient_shape}")
        return c, c.shape[2:]

    def field_jets(self, coefficients):
        """Fast tensor contractions at the original collocation points."""
        c, trailing = self._checked(coefficients)
        g = self.grid
        c = c.reshape(g.nr, g.nh, -1)
        cr, crr = g.radial_derivative(c), g.radial_derivative(c, 2)
        value = np.einsum("rmc,am->rac", c, g.Y, optimize=True)
        radial = np.einsum("rmc,am->rac", cr, g.Y, optimize=True)
        radial_second = np.einsum("rmc,am->rac", crr, g.Y, optimize=True)
        n = g.directions
        gradient = (radial[:, :, :, None]*n[None, :, None]
                    +np.einsum("rmc,ami->raci", c, g.tangent, optimize=True)*g.inverse_r[:, None, None, None])
        hessian = (radial_second[:, :, :, None, None]*n[None, :, None, :, None]*n[None, :, None, None, :]
                   +np.einsum("rmc,amij->racij", cr, g._hessian_first_angular, optimize=True)*g.inverse_r[:, None, None, None, None]
                   +np.einsum("rmc,amij->racij", c, g._hessian_second_angular, optimize=True)*g.inverse_r[:, None, None, None, None]**2)
        return {"values": value.reshape((self.npoints,)+trailing), "gradient": gradient.reshape((self.npoints,)+trailing+(3,)),
                "hessian": hessian.reshape((self.npoints,)+trailing+(3, 3))}

    def plan(self, points, side="right"):
        """Cache a modest repeated point set, e.g. a patch-interface surface."""
        return SphericalSamplingPlan(self, points, side=side)

    def sample(self, coefficients, points, chunk_size=4096, side="right"):
        """One-shot analytic sampling with bounded angular-plan memory.

        Large exports (for example 200,000 points) construct and discard one
        plan per chunk; only the requested output arrays grow with point count.
        Use plan(points) instead when the same small surface is sampled often.
        """
        c, trailing = self._checked(coefficients)
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (n,3)")
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        output = {"values": np.empty((len(points),)+trailing), "gradient": np.empty((len(points),)+trailing+(3,)),
                  "hessian": np.empty((len(points),)+trailing+(3, 3))}
        for start in range(0, len(points), chunk_size):
            rows = slice(start, start+chunk_size)
            part = self.plan(points[rows], side=side).field_jets(c)
            for key in output:
                output[key][rows] = part[key]
        return output
