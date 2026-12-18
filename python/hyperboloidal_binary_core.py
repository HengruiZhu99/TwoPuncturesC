"""Component-wise prolate function spaces for (u, W^x, W^y, W^z).

The scalar retains the legacy focus-order-one basis. Vector components use
its optional constrained low-mode numerator basis. Coordinates, numerical
polynomial derivatives and Fourier projection are shared; physical basis
factors, focus rows and elliptic preconditioners remain component-specific.
No projection of the unknown coefficients or alteration of free data occurs.
"""
from __future__ import annotations

import numpy as np
from hyperboloidal_prolate import ProlatePunctureGrid


class ComponentwiseProlateGrid:
    """Compose matching scalar/vector grids for exactly four state fields.

    ``constraint_row_mask`` locates vector tau rows; it must be combined with
    ``constrained_components`` by any caller that scales residual rows.
    ``focus_powers`` describes the vector basis; ``scalar_focus_powers``
    describes the scalar basis. Neither can be broadcast over all fields.
    """
    constrained_low_modes = True
    constrained_components = (1, 2, 3)
    _shared = frozenset(('b','transverse_radius','major_radius','tmax',
        'center','frame','foci','inner_safe_radius','min_outer_radius','max_outer_radius',
        'radial_stretch','polar_stretch','radial_coordinate','polar_coordinate',
        'tw','ew','Ds','Dss','Dz','Dzz','Dt','Dtt','De','Dee','t','eta',
        'modes','exponents','focus_order','focus_denominator','focus_powers','nphi','nm','phi','fourier',
        'coefficient_shape','point_shape','npoints','xyz','outer_xyz','outer_weights',
        'constraint_row_mask','focus_constraint_metadata','mode_factors',
        '_forward','_radial_map','_polar_map','_coordinate_jets','_focus_product_jets'))

    def __init__(self, scalar, vector):
        if not isinstance(scalar, ProlatePunctureGrid) or not isinstance(vector, ProlatePunctureGrid):
            raise TypeError('scalar and vector must be ProlatePunctureGrid instances')
        if (scalar.focus_order != 1 or vector.focus_order != 1 or
                scalar.constrained_low_modes or not vector.constrained_low_modes):
            raise ValueError('require scalar legacy focus-order-one and constrained vector grids')
        for name in ('b','transverse_radius','radial_stretch','polar_stretch','focus_denominator',
                     'coefficient_shape','point_shape','modes','exponents'):
            if getattr(scalar, name) != getattr(vector, name):
                raise ValueError(f'component grids differ in {name}')
        for name in ('radial_coordinate','polar_coordinate','t','eta','phi',
                     'Ds','Dss','Dz','Dzz','xyz','outer_xyz','center','frame'):
            if not np.array_equal(getattr(scalar, name), getattr(vector, name)):
                raise ValueError(f'component grids differ in {name}')
        self.scalar, self.vector = scalar, vector
        self.scalar_focus_powers = scalar.focus_powers
        self.scalar_mode_factors = scalar.mode_factors

    def __getattr__(self, name):
        if name in self._shared:
            return getattr(self.vector, name)
        raise AttributeError(name)

    def _checked(self, coefficients):
        c = np.asarray(coefficients, dtype=float)
        shape = self.coefficient_shape+(4,)
        if c.shape != shape or not np.all(np.isfinite(c)):
            raise ValueError(f'finite component-wise coefficient shape {shape} required')
        return c, (4,)

    def _checked_partials(self, partials):
        shape = self.coefficient_shape+(4,)
        if len(partials) != 6 or any(np.shape(p) != shape for p in partials):
            raise ValueError('six matching four-field computational derivative arrays required')
        return tuple(partials)

    @staticmethod
    def _merge_jets(scalar, vector):
        return {key: np.concatenate((scalar[key], vector[key]), axis=1)
                for key in scalar}

    def coefficient_partials(self, coefficients):
        """Preserve the six-array cache protocol; s/z derivatives are shared."""
        c, _ = self._checked(coefficients)
        return self.vector.coefficient_partials(c)

    _partials = coefficient_partials

    def field_jets(self, coefficients):
        c, _ = self._checked(coefficients)
        return self._merge_jets(self.scalar.field_jets(c[..., :1]),
                                self.vector.field_jets(c[..., 1:]))

    def evaluate(self, coefficients):
        c, _ = self._checked(coefficients)
        return np.concatenate((self.scalar.evaluate(c[..., :1]),
                               self.vector.evaluate(c[..., 1:])), axis=1)

    def project(self, values):
        """Factor-free physical Fourier residual projection, shared by fields."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.npoints, 4):
            raise ValueError('physical values must have shape (npoints,4)')
        return self.vector.project(values)

    def inverse_project(self, coefficients):
        c, _ = self._checked(coefficients)
        return self.vector.inverse_project(c)

    def fit_values(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (self.npoints, 4):
            raise ValueError('physical values must have shape (npoints,4)')
        return np.concatenate((self.scalar.fit_values(values[:, :1]),
                               self.vector.fit_values(values[:, 1:])), axis=-1)

    def outer_values(self, coefficients):
        c, _ = self._checked(coefficients)
        return np.concatenate((self.scalar.outer_values(c[..., :1]),
                               self.vector.outer_values(c[..., 1:])), axis=1)

    def replace_outer_rows(self, residual, coefficients, outer_values):
        c, _ = self._checked(coefficients)
        r = np.array(residual, dtype=float, copy=True)
        target = np.asarray(outer_values, dtype=float)
        if r.shape != (self.npoints, 4) or target.shape != (len(self.outer_xyz), 4):
            raise ValueError('physical residual or outer target shape mismatch')
        r.reshape(self.point_shape+(4,))[-1] = (self.outer_values(c)-target).reshape(len(self.eta), self.nphi, 4)
        return r

    def apply_focus_rows(self, residual_coefficients, coefficients):
        r, _ = self._checked(residual_coefficients)
        c, _ = self._checked(coefficients)
        out = r.copy()
        out[..., 1:] = self.vector.apply_focus_rows(r[..., 1:], c[..., 1:])
        return out

    def focus_constraint_values(self, coefficients, scaled=True):
        c, _ = self._checked(coefficients)
        return self.vector.focus_constraint_values(c[..., 1:], scaled=scaled)

    def laplacian_preconditioner(self, residual_coefficients):
        r, _ = self._checked(residual_coefficients)
        return np.concatenate((self.scalar.laplacian_preconditioner(r[..., :1]),
                               self.vector.laplacian_preconditioner(r[..., 1:])), axis=-1)

    def plan(self, points):
        return ComponentwiseProlateSamplingPlan(self, points)

    def sample(self, coefficients, points, chunk_size=1024, partials=None, derivative_order=2):
        c, _ = self._checked(coefficients)
        x = np.asarray(points, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
            raise ValueError('finite sample points of shape (n,3) required')
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
            raise ValueError('positive integer chunk_size required')
        if derivative_order not in (1,2): raise ValueError('derivative order must be 1 or 2')
        partials = self.coefficient_partials(c) if partials is None else self._checked_partials(partials)
        result = dict(values=np.empty((len(x),4)),gradient=np.empty((len(x),4,3)),
                      hessian=np.empty((len(x),4,3,3)))
        if derivative_order == 1: del result['hessian']
        for start in range(0, len(x), chunk_size):
            rows = slice(start, start+chunk_size)
            part = self.plan(x[rows]).from_partials(partials, derivative_order=derivative_order)
            for key in result: result[key][rows] = part[key]
        return result


class ComponentwiseProlateSamplingPlan:
    """Reusable component-aware physical interpolation with no field filter."""
    def __init__(self, grid, points):
        self.grid = grid
        self.vector = grid.vector.plan(points)
        from hyperboloidal_prolate import ProlateSamplingPlan
        self.scalar = ProlateSamplingPlan(grid.scalar, points, shared=self.vector)
        self.xyz = self.vector.xyz

    def values(self, coefficients, partials=None):
        c, _ = self.grid._checked(coefficients)
        if partials is None:
            scalar, vector = None, None
        else:
            p = self.grid._checked_partials(partials)
            scalar, vector = tuple(a[..., :1] for a in p), tuple(a[..., 1:] for a in p)
        return np.concatenate((self.scalar.values(c[..., :1], partials=scalar),
                               self.vector.values(c[..., 1:], partials=vector)), axis=1)

    def from_partials(self, partials, trailing=(4,), derivative_order=2):
        if tuple(trailing) != (4,):
            raise ValueError('component-wise plans require four state fields')
        p = self.grid._checked_partials(partials)
        if derivative_order not in (1,2): raise ValueError('derivative order must be 1 or 2')
        selected = p if derivative_order == 2 else p[:3]
        evaluated = [self.vector._interpolate(a, anchored=(k == 0)) for k,a in enumerate(selected)]
        if derivative_order == 1: evaluated += [evaluated[0]]*3
        scalar, vector = [a[..., :1] for a in evaluated], [a[..., 1:] for a in evaluated]
        return self.grid._merge_jets(
            self.grid.scalar._assemble(scalar,self.scalar.coordinate,self.scalar.basis,(1,),derivative_order),
            self.grid.vector._assemble(vector,self.vector.coordinate,self.vector.basis,(3,),derivative_order))

    def field_jets(self, coefficients, partials=None):
        c, _ = self.grid._checked(coefficients)
        if partials is None:
            partials = self.grid.coefficient_partials(c)
        return self.from_partials(partials)

    sample = field_jets
    __call__ = field_jets
