"""Off-grid curved CTT fields from the finite-prolate/spherical solution.

This reconstructs the solved coefficients and fixed analytic fields.  It
does not call a constraint residual, smooth an overlap, repair constraints,
or replace angular data by spherical averages.
"""
from collections import OrderedDict
from hashlib import blake2b
from pathlib import Path
import json

import numpy as np

from hyperboloidal_binary_solver import add_fixed_fields, outer_chart_jets


class BinaryCTTSampler:
    """Sample a BinaryHyperboloidalCTT state with explicit patch selection.

    Auto selection uses the core below switch_radius and the shell beyond.
    patch='core'/'shell' exposes each independent overlap representation.
    Derivative indices are last and Ahat is contravariant.
    """

    def __init__(self, problem, state, switch_radius=.46, chunk_size=2048,
                 cache_entries=4):
        self.problem = problem
        self.core, self.shell, self.free_data = problem.core, problem.shell, problem.free_data
        self.core_free_data = getattr(problem, 'core_free_data', problem.free_data)
        self.exterior = problem.exterior
        self.reference = getattr(self.free_data, 'reference', None)
        self.core_coefficients, self.shell_coefficients = (np.array(a, copy=True) for a in problem.unpack(state))
        self._core_partials = self.core.coefficient_partials(self.core_coefficients)
        self.switch_radius = float(switch_radius)
        if not self.exterior.r[0] < self.switch_radius < self.core.transverse_radius:
            raise ValueError('switch radius must lie strictly within the overlap')
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
            raise ValueError('positive integer chunk_size required')
        self.chunk_size, self.cache_entries = int(chunk_size), int(cache_entries)
        self._free_cache = OrderedDict()
        self._plan_cache = OrderedDict()

    @classmethod
    def from_archive(cls, archive, config=None, **kwargs):
        """Reconstruct grids/free data from an explicit saved configuration.

        config is an optional JSON path or mapping; otherwise the archive's
        configuration scalar supplies it.  Reuse the run's authoritative
        builder so normalization/seed choices cannot silently diverge.
        No nonlinear solve is run.
        """
        from hyperboloidal_binary_solver import build_binary_problem
        with np.load(archive, allow_pickle=False) as data:
            c, s = np.array(data['core_coefficients']), np.array(data['shell_coefficients'])
            if config is None:
                config = json.loads(str(data['configuration'].item()))
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text())
        config = dict(config)
        problem = build_binary_problem(config)
        if c.shape != problem.core_shape or s.shape != problem.shell_shape:
            raise ValueError('archive coefficient shapes do not match declared grids')
        out = cls(problem, problem.pack(c, s), **kwargs)
        out.archive_path, out.archive_config = str(Path(archive).resolve()), config
        return out

    @staticmethod
    def _key(points):
        return (points.shape, blake2b(np.ascontiguousarray(points).view(np.uint8), digest_size=16).digest())

    def _free(self, points, patch='shell'):
        key = (patch, self._key(points))
        if key in self._free_cache:
            self._free_cache.move_to_end(key)
            return self._free_cache[key]
        provider = self.core_free_data if patch == 'core' else self.free_data
        out = provider.sample(points)
        if self.cache_entries > 0 and len(points) <= self.chunk_size:
            self._free_cache[key] = out
            while len(self._free_cache) > self.cache_entries:
                self._free_cache.popitem(last=False)
        return out

    def _raw(self, points, patch):
        if patch == 'core':
            return self.core.sample(self.core_coefficients, points, partials=self._core_partials)
        key = self._key(points)
        if key in self._plan_cache:
            self._plan_cache.move_to_end(key)
            plan = self._plan_cache[key]
        else:
            plan = self.shell.plan(points)
            if self.cache_entries > 0 and len(points) <= self.chunk_size:
                self._plan_cache[key] = plan
                while len(self._plan_cache) > self.cache_entries:
                    self._plan_cache.popitem(last=False)
        result = plan.field_jets(self.shell_coefficients)
        # Select the scalar chart using the SAME domain selection as the
        # radial interpolation. An independent tolerance comparison at .97
        # can accidentally interpret the left-domain u as right-domain w.
        result['_outer_chart_mask'] = plan.blocks == len(self.exterior.domains)-1
        return result

    def _conformal_chunk(self, points, patch):
        free = self._free(points, patch)
        raw = self._raw(points, patch)
        if patch == 'core':
            values, gradient, hessian = add_fixed_fields(raw, free)
        else:
            values, gradient, hessian = outer_chart_jets(raw, free, raw['_outer_chart_mask'])
        h, dh, inverse = free['h'], free['dh'], free['hinv']
        W, dW = values[:, 1:], gradient[:, 1:, :]
        dlogdet = np.einsum('...ij,...jik->...k', inverse, dh)
        divW = np.trace(dW, axis1=-2, axis2=-1)+.5*np.sum(dlogdet*W, axis=-1)
        # Lie derivative of h, then raise both indices.  No residual/operator
        # is used in this reconstruction of the sampled physical fields.
        Lcov = np.einsum('...k,...ijk->...ij', W, dh)
        Lcov += np.einsum('...ik,...kj->...ij', h, dW)+np.einsum('...jk,...ki->...ij', h, dW)
        Lcov -= (2/3)*h*divW[:, None, None]
        Ahat = free['M_up']+np.einsum('...ia,...jb,...ab->...ij', inverse, inverse, Lcov)
        if np.any(values[:, 0] <= 0) or np.any(~np.isfinite(values)):
            raise ValueError('sampled conformal factor is nonpositive/nonfinite')
        return dict(h=h, dh=dh, ddh=free['ddh'], phi=values[:, 0], grad_phi=gradient[:, 0, :],
                    hess_phi=hessian[:, 0, :, :], W=W, grad_W=dW, hess_W=hessian[:, 1:, :, :],
                    Ahat=Ahat, K=free['K'], grad_K=free['dK'], omega=free['omega'],
                    domega=free['domega'], grad_omega=free['domega'], hess_omega=free['ddomega'],
                    raw_scalar=raw['values'][:, 0], raw_scalar_gradient=raw['gradient'][:, 0, :],
                    raw_scalar_hessian=raw['hessian'][:, 0, :, :],
                    u=values[:, 0]-free['phi0'], grad_u=gradient[:, 0, :]-free['dphi0'],
                    W_correction=raw['values'][:, 1:], grad_W_correction=raw['gradient'][:, 1:, :])

    def conformal(self, points, patch=None):
        """Return regular CTT fields, including the exact r=1 surface."""
        x = np.asarray(points, dtype=float)
        if x.shape[-1:] != (3,) or np.any(~np.isfinite(x)) or patch not in (None, 'core', 'shell'):
            raise ValueError('finite Cartesian points and patch None/core/shell required')
        shape = x.shape[:-1]
        x = x.reshape(-1, 3)
        if not len(x):
            raise ValueError('empty sample requested')
        choose_core = np.linalg.norm(x, axis=-1) < self.switch_radius if patch is None else np.full(len(x), patch == 'core')
        output = None
        for name, selected in (('core', np.flatnonzero(choose_core)), ('shell', np.flatnonzero(~choose_core))):
            for start in range(0, len(selected), self.chunk_size):
                indices = selected[start:start+self.chunk_size]
                part = self._conformal_chunk(x[indices], name)
                if output is None:
                    output = {k: np.empty((len(x),)+v.shape[1:], dtype=v.dtype) for k, v in part.items()}
                for key, value in part.items():
                    output[key][indices] = value
        return {k: v.reshape(shape+v.shape[1:]) for k, v in output.items()}

    sample = conformal

    def physical(self, points, patch=None):
        """Physical covariant gamma/K; undefined at Omega=0 and rejected there."""
        data = self.conformal(points, patch=patch)
        if np.any(data['omega'] <= 0):
            raise ValueError('physical metric is undefined at scri or beyond it')
        psi = data['phi']/np.sqrt(data['omega'])
        gamma = psi[..., None, None]**4*data['h']
        A_cov = np.einsum('...ia,...jb,...ab->...ij', data['h'], data['h'], data['Ahat'])
        K_cov = psi[..., None, None]**-2*A_cov+gamma*data['K'][..., None, None]/3
        dlogpsi = data['grad_phi']/data['phi'][..., None]-data['domega']/(2*data['omega'][..., None])
        dgamma = psi[..., None, None, None]**4*(data['dh']+4*data['h'][..., None]*dlogpsi[..., None, None, :])
        return dict(gamma=gamma, K_cov=K_cov, dgamma=dgamma, psi=psi)
