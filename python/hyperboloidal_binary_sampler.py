"""Off-grid curved CTT fields from the finite-prolate/spherical solution.

This reconstructs the solved coefficients and fixed analytic fields.  It
does not call a constraint residual or replace angular data by spherical
averages. An explicitly requested C6 total-field overlap blend changes the
represented export; its constraints require independent validation.
"""
from collections import OrderedDict
from hashlib import blake2b
from pathlib import Path
import json

import numpy as np
from scipy.special import betainc

from hyperboloidal_binary_solver import add_fixed_fields, outer_chart_jets


class BinaryCTTSampler:
    """Sample a BinaryHyperboloidalCTT state with explicit patch selection.

    Auto selection defaults to the core below switch_radius and shell beyond.
    Optional blend_radii=(lo,hi) uses a C6 total-field blend in that overlap.
    patch='core'/'shell' exposes each independent overlap representation.
    Derivative indices are last and Ahat is contravariant.
    """

    def __init__(self, problem, state, switch_radius=.46, chunk_size=2048,
                 cache_entries=4, blend_radii=None):
        self.problem = problem
        self.core, self.shell, self.free_data = problem.core, problem.shell, problem.free_data
        self.core_free_data = getattr(problem, 'core_free_data', problem.free_data)
        self.exterior = problem.exterior
        self.reference = getattr(self.free_data, 'reference', None)
        self.core_coefficients, self.shell_coefficients = (np.array(a, copy=True) for a in problem.unpack(state))
        self._core_partials = self.core.coefficient_partials(self.core_coefficients)
        self.switch_radius = float(switch_radius)
        safe_r = getattr(self.core, 'inner_safe_radius', self.core.transverse_radius)
        if not self.exterior.r[0] < self.switch_radius < safe_r:
            raise ValueError('switch radius must lie strictly within the overlap')
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
            raise ValueError('positive integer chunk_size required')
        self.chunk_size, self.cache_entries = int(chunk_size), int(cache_entries)
        self.blend_radii = None
        if blend_radii is not None:
            bounds = np.asarray(blend_radii, dtype=float)
            if (bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or
                    not self.exterior.r[0] < bounds[0] < bounds[1] < safe_r):
                raise ValueError('blend_radii must increase strictly inside the overlap')
            if bounds[1] >= self.exterior.radial_bounds[-2]:
                raise ValueError('blend must lie inside the regular scalar chart')
            self.blend_radii = tuple(float(v) for v in bounds)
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
        sampling = config.get('sampling', {})
        if not isinstance(sampling, dict):
            raise ValueError('sampling configuration must be a mapping')
        if 'blend_radii' not in kwargs and 'blend_radii' in sampling:
            kwargs['blend_radii'] = sampling['blend_radii']
        problem = build_binary_problem(config, sampling_only=True)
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
            L = float(getattr(self.reference, 'L', 3.0))
            values, gradient, hessian = outer_chart_jets(raw, free, raw['_outer_chart_mask'], L=L)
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

    @staticmethod
    def _blend_jets(core, shell, w, dw, ddw):
        """Cartesian product rule for scalar or trailing-component fields."""
        v, g, h = core
        sv, sg, sh = shell
        nc = v.ndim-1
        shape = (len(w),)+(1,)*nc
        delta, dg = sv-v, sg-g
        value = v+w.reshape(shape)*delta
        gradient = g+w.reshape(shape+(1,))*dg+delta[..., None]*dw.reshape(shape+(3,))
        hessian = None
        if h is not None:
            hessian = h+w.reshape(shape+(1,1))*(sh-h)+delta[...,None,None]*ddw.reshape(shape+(3,3))
            hessian += dg[..., :, None]*dw.reshape(shape+(1,3))+dg[..., None, :]*dw.reshape(shape+(3,1))
        return value, gradient, hessian

    def _blend_chunk(self, points):
        """Blend TOTAL phi/W; reconstruct Ahat from the resulting total W.

        Raw diagnostics subtract the same blended analytic baseline: they
        are the product-rule blend of each patch's raw fields. Consequently
        raw_scalar/u/W_correction match the explicit patch at each endpoint.
        Shared h, K and Omega are taken unchanged from the shell provider.
        This is a different represented field, not a constraint projection.
        """
        core, shell = (self._conformal_chunk(points, patch) for patch in ('core', 'shell'))
        lo, hi = self.blend_radii
        radius = np.linalg.norm(points, axis=-1)
        normal = points/radius[:,None]
        z = (radius-lo)/(hi-lo)
        w = betainc(7,7,z)
        wr = 12012*z**6*(1-z)**6/(hi-lo)
        wrr = 72072*z**5*(1-z)**5*(1-2*z)/(hi-lo)**2
        dw = wr[:,None]*normal
        nn = normal[:,:,None]*normal[:,None,:]
        ddw = wrr[:,None,None]*nn+(wr/radius)[:,None,None]*(np.eye(3)-nn)
        out = {key: value.copy() for key,value in shell.items()}
        fields = (('phi','grad_phi','hess_phi'), ('W','grad_W','hess_W'),
                  ('raw_scalar','raw_scalar_gradient','raw_scalar_hessian'),
                  ('u','grad_u',None), ('W_correction','grad_W_correction',None))
        for keys in fields:
            c = tuple(core[k] if k else None for k in keys)
            s = tuple(shell[k] if k else None for k in keys)
            for key,value in zip(keys,self._blend_jets(c,s,w,dw,ddw)):
                if key: out[key] = value
        free = self._free(points, 'shell')
        h, dh, inverse = free['h'], free['dh'], free['hinv']
        W, dW = out['W'], out['grad_W']
        dlogdet = np.einsum('...ij,...jik->...k', inverse, dh)
        divW = np.trace(dW, axis1=-2, axis2=-1)+.5*np.sum(dlogdet*W, axis=-1)
        Lcov = np.einsum('...k,...ijk->...ij', W, dh)
        Lcov += np.einsum('...ik,...kj->...ij',h,dW)+np.einsum('...jk,...ki->...ij',h,dW)
        Lcov -= (2/3)*h*divW[:,None,None]
        out['Ahat'] = free['M_up']+np.einsum('...ia,...jb,...ab->...ij',inverse,inverse,Lcov)
        return out

    def conformal(self, points, patch=None):
        """Return regular CTT fields, including the exact r=1 surface.

        Explicit patch selection always bypasses the optional auto blend.
        """
        x = np.asarray(points, dtype=float)
        if x.shape[-1:] != (3,) or np.any(~np.isfinite(x)) or patch not in (None, 'core', 'shell'):
            raise ValueError('finite Cartesian points and patch None/core/shell required')
        shape = x.shape[:-1]
        x = x.reshape(-1, 3)
        if not len(x):
            raise ValueError('empty sample requested')
        if patch is None and self.blend_radii is not None:
            radius = np.linalg.norm(x,axis=-1)
            lo,hi = self.blend_radii
            groups = (('core',np.flatnonzero(radius<=lo)),
                      ('shell',np.flatnonzero(radius>=hi)),
                      ('blend',np.flatnonzero((radius>lo)&(radius<hi))))
        else:
            choose_core = np.linalg.norm(x, axis=-1) < self.switch_radius if patch is None else np.full(len(x), patch == 'core')
            groups = (('core',np.flatnonzero(choose_core)),('shell',np.flatnonzero(~choose_core)))
        output = None
        for name, selected in groups:
            for start in range(0, len(selected), self.chunk_size):
                indices = selected[start:start+self.chunk_size]
                part = self._blend_chunk(x[indices]) if name == 'blend' else self._conformal_chunk(x[indices], name)
                if output is None:
                    output = {k: np.empty((len(x),)+v.shape[1:], dtype=v.dtype) for k, v in part.items()}
                for key, value in part.items():
                    output[key][indices] = value
        return {k: v.reshape(shape+v.shape[1:]) for k, v in output.items()}

    sample = conformal

    def physical(self, points, patch=None, first_derivatives=True):
        """Physical covariant gamma/K; undefined at Omega=0 and rejected there."""
        x = np.asarray(points, dtype=float)
        core_limit = self.blend_radii[0] if self.blend_radii is not None else self.switch_radius
        use_core = (x.shape[-1:] == (3,) and x.size > 0 and np.all(np.isfinite(x))
                    and (patch == 'core' or (patch is None and np.all(np.linalg.norm(x,axis=-1) < core_limit))))
        if first_derivatives and use_core:
            # FastFlow needs only phi/W values and first derivatives. Keep the
            # full conformal path for curvature diagnostics and shell/blend points.
            shape = x.shape[:-1]; x = x.reshape(-1,3)
            result = []
            for start in range(0,len(x),self.chunk_size):
                part = x[start:start+self.chunk_size]
                free = self._free(part, 'core')
                raw = self.core.sample(self.core_coefficients, part,
                                      partials=self._core_partials, derivative_order=1)
                value, grad = raw['values'].copy(), raw['gradient'].copy()
                value[:,0] += free['phi0']; value[:,1:] += free['W0']
                grad[:,0] += free['dphi0']; grad[:,1:] += free['dW0']
                if np.any(value[:,0] <= 0) or np.any(~np.isfinite(value)):
                    raise ValueError('sampled conformal factor is nonpositive/nonfinite')
                h, dh, inv = free['h'], free['dh'], free['hinv']
                W, dW = value[:,1:], grad[:,1:]
                dlogdet = np.einsum('...ij,...jik->...k',inv,dh)
                div = np.trace(dW,axis1=-2,axis2=-1)+.5*np.sum(dlogdet*W,axis=-1)
                L = np.einsum('...k,...ijk->...ij',W,dh)
                L += np.einsum('...ik,...kj->...ij',h,dW)+np.einsum('...jk,...ki->...ij',h,dW)
                L -= (2/3)*h*div[:,None,None]
                A = free['M_up']+np.einsum('...ia,...jb,...ab->...ij',inv,inv,L)
                result.append(self._physical_fields(dict(h=h,dh=dh,Ahat=A,
                    phi=value[:,0],grad_phi=grad[:,0],omega=free['omega'],
                    domega=free['domega'],K=free['K'])))
            return {k:np.concatenate([v[k] for v in result]).reshape(shape+result[0][k].shape[1:])
                    for k in result[0]}
        return self._physical_fields(self.conformal(points, patch=patch))

    @staticmethod
    def _physical_fields(data):
        if np.any(data['omega'] <= 0):
            raise ValueError('physical metric is undefined at scri or beyond it')
        psi = data['phi']/np.sqrt(data['omega'])
        gamma = psi[..., None, None]**4*data['h']
        A_cov = np.einsum('...ia,...jb,...ab->...ij', data['h'], data['h'], data['Ahat'])
        K_cov = psi[..., None, None]**-2*A_cov+gamma*data['K'][..., None, None]/3
        dlogpsi = data['grad_phi']/data['phi'][..., None]-data['domega']/(2*data['omega'][..., None])
        dgamma = psi[..., None, None, None]**4*(data['dh']+4*data['h'][..., None]*dlogpsi[..., None, None, :])
        return dict(gamma=gamma, K_cov=K_cov, dgamma=dgamma, psi=psi)
