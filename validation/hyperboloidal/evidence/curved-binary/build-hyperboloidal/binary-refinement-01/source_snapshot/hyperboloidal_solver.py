"""Four-field, all-m CTT solve on a finite hyperboloidal puncture domain.

The initial backend uses a flat conformal metric. Angular modes are never
projected onto spherical symmetry. Analytic puncture factors are differentiated
analytically; the regular scalar and three Cartesian vector components are the
Newton unknowns. The existing asymptotically-flat HiSpID backend is untouched.
"""
from dataclasses import dataclass
import ctypes
from pathlib import Path
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres


@dataclass
class Puncture:
    coefficient: float
    center: tuple = (0., 0., 0.)


class SolveFailure(RuntimeError):
    def __init__(self,message,state,history):
        super().__init__(message)
        self.state=np.array(state,copy=True)
        self.history=history


class FlatHyperboloidalCTT:
    """Vacuum CTT with prescribed Omega,K and optional tracefree seed tensor.

    ``free_data`` contains radial omega,domega,ddomega,K,dK. A nonzero seed
    tensor must be accompanied by its Cartesian divergence, including any
    derivatives of attenuation functions. Neither exact phi nor exact W is
    accepted by this interface.
    """
    def __init__(self, grid, free_data, punctures, seed=None, seed_divergence=None, outer_chart=False):
        self.grid = grid
        self.outer_chart=bool(outer_chart)
        self.outer_rows=grid.domains[-1]
        if self.outer_chart and len(grid.domains)<2:
            raise ValueError('outer regularity chart needs a separate outer domain')
        self.punctures = tuple(punctures)
        if grid.r[0]!=0 or grid.r[-1]!=1:
            raise ValueError('puncture backend requires the full compact domain [0,1]')
        if any(p.coefficient<=0 or not np.isfinite(p.coefficient) or
               np.shape(p.center)!=(3,) or not np.all(np.isfinite(p.center)) or
               np.linalg.norm(p.center)>=1 for p in self.punctures):
            raise ValueError('invalid positive puncture coefficient or center')
        if self.outer_chart and any(np.linalg.norm(p.center)>=grid.radial_bounds[-2]
                                    for p in self.punctures):
            raise ValueError('punctures must lie inside the inner charts')
        self.shape = (len(grid.r), len(grid.modes), 4)
        self.size = int(np.prod(self.shape))
        r = grid.r[:, None]
        self.active = (grid.r > 0) & (grid.r < 1)
        self.o, self.op, self.opp, self.K, self.Kp = [
            np.asarray(free_data[key])[:, None] for key in
            ('omega', 'domega', 'ddomega', 'K', 'dK')]
        if any(v.shape!=(len(grid.r),1) or not np.all(np.isfinite(v))
               for v in (self.o,self.op,self.opp,self.K,self.Kp)):
            raise ValueError('free-data arrays require finite radial samples')
        if np.any(self.o[:-1]<=0) or self.o[-1,0]!=0 or self.op[-1,0]>=0 or self.K[-1,0]>=0:
            raise ValueError('invalid future-scri conformal frame')
        for puncture in self.punctures:
            radius=np.linalg.norm(puncture.center)
            if abs(np.interp(radius,grid.r,self.op[:,0]))>1e-12 or abs(np.interp(radius,grid.r,self.K[:,0]))>1e-12:
                raise ValueError('puncture split requires constant Omega and K=0 at each puncture')
        n = grid.directions
        x = r[..., None]*n[None, :, :]
        self.singular = np.zeros(x.shape[:-1])
        self.singular_gradient = np.zeros_like(x)
        for p in self.punctures:
            dx = x - np.asarray(p.center)
            distance = np.linalg.norm(dx, axis=-1)
            # Center is a regularity row, not an evaluation of the puncture.
            bad = (distance == 0) & self.active[:, None]
            if np.any(bad):
                raise ValueError('collocation point coincides with a puncture')
            safe = np.where(distance > 0, distance, 1.)
            self.singular += p.coefficient/safe
            self.singular_gradient -= p.coefficient*dx/safe[..., None]**3
        self.seed = np.zeros(x.shape[:-1]+(3,3)) if seed is None else np.asarray(seed)
        self.seed_div = np.zeros_like(x) if seed_divergence is None else np.asarray(seed_divergence)
        if seed is not None and seed_divergence is None:
            raise ValueError('seed tensor requires its divergence explicitly')
        if self.seed.shape!=x.shape[:-1]+(3,3) or self.seed_div.shape!=x.shape or not (
                np.all(np.isfinite(self.seed)) and np.all(np.isfinite(self.seed_div))):
            raise ValueError('seed arrays have invalid shape or nonfinite entries')
        if not np.allclose(self.seed,np.swapaxes(self.seed,-1,-2),rtol=0,atol=1e-12):
            raise ValueError('seed tensor is not symmetric')
        if not np.allclose(np.trace(self.seed, axis1=-2, axis2=-1), 0, atol=1e-12):
            raise ValueError('seed tensor is not tracefree')
        self.grad_o = self.op[..., None]*n[None, :, :]
        self.grad_K = self.Kp[..., None]*n[None, :, :]
        safe_r = np.where(r > 0, r, 1.)
        self.C = .75*self.op**2-.5*self.o*(self.opp+2*self.op/safe_r)
        self.safe_o = np.where(self.o > 0, self.o, 1.)
        # K is constant on the scri collar. No 0/0 endpoint is evaluated.
        if np.any(self.Kp[self.o[:, 0] == 0] != 0):
            raise ValueError('this regular vector backend requires dK=0 at scri')
        self.outer = np.zeros((len(grid.modes), 4))
        phi_scri=(9*self.op[-1,0]**2/self.K[-1,0]**2)**.25
        self.outer[:, 0] = grid.project_angular(phi_scri-self.singular[-1])
        # Fixed positive row scaling, determined by prescribed data only.
        # These approach physical H and covariant momentum scaling. They avoid
        # demanding sub-roundoff absolute cancellation of large CTT vector
        # terms. Unscaled equations remain available for validation.
        nominal=1+sum(p.coefficient for p in self.punctures)/safe_r[:,0]
        self.row_weights=np.empty((len(grid.r),1,4))
        self.row_weights[:,0,0]=nominal**-5
        self.row_weights[:,0,1:]=(self.safe_o[:,0]**3*nominal**-6)[:,None]
        self.row_weights[list(grid.boundary_row_indices)]=1
        if self.outer_chart:
            t=self.outer_rows
            if not (np.allclose(self.o[t,0],(1-grid.r[t]**2)/2,rtol=0,atol=2e-14)
                    and np.allclose(self.op[t,0],-grid.r[t],rtol=0,atol=2e-14)
                    and np.allclose(self.opp[t,0],-1,rtol=0,atol=2e-14)
                    and np.all(self.K[t,0]==-3) and np.all(self.Kp[t,0]==0)):
                raise ValueError('outer chart requires native Omega and K=-3 throughout outer domain')
            self.row_weights[t,0,0]=1
            self.puncture_coefficients=grid.project(self.singular)
            self.puncture_radial=grid.project(np.einsum('rai,ai->ra',self.singular_gradient,grid.directions))

    def encode_regular_fields(self, values):
        """Project physical regular u,W samples into the selected unknown chart.

        Endpoint w is extrapolated from interior data, never imported from an
        analytic solution. This helper is for an initial guess only.
        """
        values=np.array(values,copy=True,dtype=float)
        if self.outer_chart:
            t=self.outer_rows
            phi=values[t,:,0]+self.singular[t]
            values[t,:,0]=(phi-1)/self.safe_o[t]**3
            # A bounded extrapolation is merely a starting guess. The nonlinear
            # Robin equation determines the solved endpoint value.
            values[-1,:,0]=values[-2,:,0]
        return self.grid.project(values)

    def unpack(self, vector):
        values=np.asarray(vector,dtype=float).reshape(self.shape)
        if not np.all(np.isfinite(values)):
            raise ValueError('nonfinite unknown or direction')
        return values

    def fields(self, vector):
        z = self.unpack(vector)
        phi = self.singular+self.grid.evaluate(z[..., 0])
        grad_phi = self.singular_gradient+self.grid.gradient(z[..., 0])
        lap_phi = self.grid.laplacian(z[..., 0])
        if self.outer_chart:
            t=self.outer_rows;o=self.o[t]
            w=self.grid.evaluate(z[...,0])[t]
            gw=self.grid.gradient(z[...,0])[t]
            lw=self.grid.laplacian(z[...,0])[t]
            go=self.grad_o[t]
            phi[t]=1+o**3*w
            grad_phi[t]=o[...,None]**3*gw+3*(o**2*w)[...,None]*go
            lap_phi[t]=o**3*lw+6*o**2*np.sum(go*gw,axis=-1)+(6*o*self.op[t]**2-9*o**2)*w
        # gradient(vector component)[..., derivative index]
        dW = np.stack([self.grid.gradient(z[..., j+1]) for j in range(3)], axis=-2)
        ddW = np.stack([self.grid.hessian(z[..., j+1]) for j in range(3)], axis=-3)
        divW = np.trace(dW, axis1=-2, axis2=-1)
        A = self.seed+dW+np.swapaxes(dW, -1, -2)-2./3*divW[..., None, None]*np.eye(3)
        lapW = np.trace(ddW, axis1=-2, axis2=-1)
        grad_div = np.einsum('...jij->...i', ddW)
        div_A = self.seed_div+lapW+grad_div/3
        out=dict(phi=phi, grad_phi=grad_phi, lap_phi=lap_phi, A=A, div_A=div_A)
        if self.outer_chart:out.update(outer_w=w,outer_grad_w=gw,outer_lap_w=lw)
        return out

    def boundary_rows(self, result, z, homogeneous=False):
        out=self.grid.boundary_rows(result,z,outer_value=np.zeros_like(self.outer) if homogeneous else self.outer)
        if self.outer_chart:
            left,right=self.grid.interfaces[-1]
            o,op=self.o[right,0],self.op[right,0]
            d=self.grid.radial_derivative(z,1)
            out[left,:,0]=z[left,:,0]-o**3*z[right,:,0]
            out[right,:,0]=d[left,:,0]-o**3*d[right,:,0]-3*o**2*op*z[right,:,0]
            if not homogeneous:
                out[left,:,0]+=self.puncture_coefficients[left]
                out[left,0,0]-=np.sqrt(4*np.pi)
                out[right,:,0]+=self.puncture_radial[left]
            out[-1,:,0]=d[-1,:,0]+3*z[-1,:,0]
        return out

    def residual(self, vector, return_fields=False, scaled=True):
        z = self.unpack(vector)
        f = self.fields(vector)
        phi, A = f['phi'], f['A']
        if np.any(phi[self.active] <= 0) or not np.all(np.isfinite(phi)):
            raise ValueError('nonpositive or nonfinite physical conformal factor')
        a2 = np.sum(A*A, axis=(-2, -1))
        H = self.o**2*f['lap_phi']-np.sum(self.grad_o*f['grad_phi'], axis=-1)*self.o
        H += self.C*phi-self.K**2*phi**5/12+self.o**6*a2/(8*phi**7)
        if self.outer_chart:
            t=self.outer_rows;o=self.o[t];w=f['outer_w']
            H[t]=o*f['outer_lap_w']+5*np.sum(self.grad_o[t]*f['outer_grad_w'],axis=-1)-15*w
            H[t]+=o**2*(a2[t]/(8*phi[t]**7)-7.5*w*w-7.5*o**3*w**3-3.75*o**6*w**4-.75*o**9*w**5)
        M = f['div_A']-2./3*(phi**6/self.safe_o**3)[..., None]*self.grad_K
        values = np.concatenate((H[..., None], M), axis=-1)
        values[~self.active] = 0
        f['native_equations']=values
        out = self.grid.project(values)
        out = self.boundary_rows(out, z)
        if scaled:out=out*self.row_weights
        return (out.ravel(), f) if return_fields else out.ravel()

    def physical_residual_norms(self,vector,fields=None):
        """Vacuum ADM equations on PDE rows, and unscaled matching/BC rows.

        These are stopping diagnostics of the discrete solve, not the separate
        off-grid Cartesian finite-difference verification. No phi-dependent
        weights are introduced into Newton's equations or Jacobian.
        """
        if fields is None or 'native_equations' not in fields:
            _,fields=self.residual(vector,return_fields=True)
        values=fields['native_equations']
        Hreg=values[...,0].copy()
        if self.outer_chart:Hreg[self.outer_rows]*=self.o[self.outer_rows]**4
        phi=fields['phi']
        H=-8*Hreg/phi**5
        M=self.o[...,None]**3/phi[...,None]**6*values[...,1:]
        mask=np.ones(self.grid.nr,dtype=bool)
        mask[list(self.grid.boundary_row_indices)]=False
        boundary=self.boundary_rows(np.zeros(self.shape),self.unpack(vector))
        return {'physical_H_linf':float(np.max(np.abs(H[mask]))),
                'physical_M_covector_linf':float(np.max(np.abs(M[mask]))),
                'boundary_linf':float(np.max(np.abs(boundary)))}

    def jvp(self, vector, direction, fields=None):
        f = self.fields(vector) if fields is None else fields
        d = self.unpack(direction)
        dp = self.grid.evaluate(d[..., 0])
        gp, lp = self.grid.gradient(d[..., 0]), self.grid.laplacian(d[..., 0])
        if self.outer_chart:
            t=self.outer_rows;o=self.o[t]
            dw=dp[t].copy();dgw=gp[t].copy();dlw=lp[t].copy()
            dp[t]=o**3*dw
            gp[t]=o[...,None]**3*dgw+3*(o**2*dw)[...,None]*self.grad_o[t]
            lp[t]=o**3*dlw+6*o**2*np.sum(self.grad_o[t]*dgw,axis=-1)+(6*o*self.op[t]**2-9*o**2)*dw
        dW = np.stack([self.grid.gradient(d[..., j+1]) for j in range(3)], axis=-2)
        ddW = np.stack([self.grid.hessian(d[..., j+1]) for j in range(3)], axis=-3)
        divW = np.trace(dW, axis1=-2, axis2=-1)
        dA = dW+np.swapaxes(dW, -1, -2)-2./3*divW[..., None, None]*np.eye(3)
        phi, A = f['phi'], f['A']
        a2 = np.sum(A*A, axis=(-2, -1))
        pot = self.C-5*self.K**2*phi**4/12-7*self.o**6*a2/(8*phi**8)
        H = self.o**2*lp-self.o*np.sum(self.grad_o*gp, axis=-1)+pot*dp
        H += self.o**6*np.sum(A*dA, axis=(-2, -1))/(4*phi**7)
        if self.outer_chart:
            w=f['outer_w']
            potential=-15-15*o**2*w-22.5*o**5*w*w-15*o**8*w**3-3.75*o**11*w**4
            potential-=7*o**5*a2[t]/(8*phi[t]**8)
            H[t]=o*dlw+5*np.sum(self.grad_o[t]*dgw,axis=-1)+potential*dw
            H[t]+=o**2*np.sum(A[t]*dA[t],axis=(-2,-1))/(4*phi[t]**7)
        M = np.trace(ddW, axis1=-2, axis2=-1)+np.einsum('...jij->...i', ddW)/3
        M -= 4*(phi**5*dp/self.safe_o**3)[..., None]*self.grad_K
        values = np.concatenate((H[..., None], M), axis=-1)
        values[~self.active] = 0
        out = self.boundary_rows(self.grid.project(values), d, homogeneous=True)
        return (out*self.row_weights).ravel()

    def project_source(self,pointvalues):
        """Manufactured-source test helper; zero sources on all boundary rows."""
        source=self.grid.project(pointvalues)*self.row_weights
        source[list(self.grid.boundary_row_indices)]=0
        return source.ravel()

    def radial_preconditioner(self, vector):
        """Mode-separated inverse only; the residual retains all couplings."""
        g = self.grid
        f = self.fields(vector)
        phi, A = f['phi'], f['A']
        a2 = np.sum(A*A, axis=(-2,-1))
        pot = self.C-5*self.K**2*phi**4/12-7*self.o**6*a2/(8*phi**8)
        # Quadrature average is used solely to build an approximate inverse.
        pot = np.average(pot, axis=1, weights=g.weights)
        safe_r = np.where(g.r > 0, g.r, 1.)
        inverse = {}
        for ell, _ in g.modes:
            if ell in inverse:
                continue
            L = g.Drr+(2/safe_r)[:,None]*g.Dr-np.diag(ell*(ell+1)/safe_r**2)
            H = self.o**2*L-(self.o*self.op)*g.Dr+np.diag(pot)
            if self.outer_chart:
                t=self.outer_rows;o=self.o[t];w=f['outer_w']
                potential=-15-15*o**2*w-22.5*o**5*w*w-15*o**8*w**3-3.75*o**11*w**4
                potential-=7*o**5*a2[t]/(8*phi[t]**8)
                potential=np.average(potential,axis=1,weights=g.weights)
                H[t]=o*L[t]+5*self.op[t]*g.Dr[t]
                H[np.arange(g.nr)[t],np.arange(g.nr)[t]]+=potential
            blocks=[]
            for index,mat in enumerate((H, L)):
                mat=mat.copy()
                g.radial_boundary_matrix(mat, ell)
                if self.outer_chart and index==0:
                    left,right=g.interfaces[-1];o,op=self.o[right,0],self.op[right,0]
                    mat[left]=0;mat[left,left]=1;mat[left,right]=-o**3
                    mat[right]=g.Dr[left]-o**3*g.Dr[right]
                    mat[right,right]-=3*o**2*op
                    mat[-1]=g.Dr[-1];mat[-1,-1]+=3
                blocks.append(lu_factor(mat))
            inverse[ell]=blocks
        def apply(rhs):
            q=self.unpack(rhs)/self.row_weights
            out=np.empty_like(q)
            for j,(ell,_) in enumerate(g.modes):
                out[:,j,0]=lu_solve(inverse[ell][0],q[:,j,0])
                out[:,j,1:]=lu_solve(inverse[ell][1],q[:,j,1:])
            return out.ravel()
        return LinearOperator((self.size,self.size),matvec=apply,dtype=float)

    def solve(self, initial, tolerance=1e-9, max_newton=15, max_krylov=300,
              restart=60, monitor=None, linear_backend=None, source=None,stopping='native'):
        z=np.asarray(initial,dtype=float).reshape(-1).copy()
        if stopping not in ('native','physical') or (stopping=='physical' and source is not None):
            raise ValueError('physical stopping is defined only for unforced vacuum equations')
        source=np.zeros_like(z) if source is None else np.asarray(source).reshape(z.shape)
        history=[]
        for iteration in range(max_newton+1):
            residual, fields=self.residual(z,return_fields=True)
            residual=residual-source
            norm=float(np.max(np.abs(residual)))
            norm2=float(np.linalg.norm(residual))
            record={'iteration':iteration,'residual_linf':norm,'residual_l2':norm2}
            accepted=norm<tolerance
            if stopping=='physical':
                physical=self.physical_residual_norms(z,fields)
                record.update(physical)
                accepted=max(physical.values())<tolerance
            record['stopping_criterion']=stopping
            history.append(record)
            if monitor:
                monitor(record.copy())
            if accepted:
                return z,history
            if iteration==max_newton:
                break
            action=lambda d:self.jvp(z,d,fields)
            J=LinearOperator((self.size,self.size),matvec=action,dtype=float)
            inverse=self.radial_preconditioner(z)
            forcing=min(.05,max(1e-9,.01*np.sqrt(norm)))
            if linear_backend is None:
                count=[0]
                def callback(_):count[0]+=1
                step,status=gmres(J,-residual,M=inverse,rtol=forcing,atol=0,
                    restart=restart,maxiter=max_krylov,callback=callback,callback_type='legacy')
                record['krylov_iterations']=count[0]
            else:
                step,info=linear_backend.solve(action,inverse.matvec,-residual,
                    forcing*np.linalg.norm(residual),max_krylov,restart)
                status=info['status'];record.update(info)
            relative=float(np.linalg.norm(action(step)+residual)/np.linalg.norm(residual))
            record['true_linear_relative_residual']=relative
            if status or relative>max(1.01*forcing,1e-8):
                raise SolveFailure(f'linear solve failed: {record}',z,history)
            accepted=False
            for backtrack in range(16):
                factor=2.**(-backtrack)
                trial=z+factor*step
                try:
                    trial_norm=np.linalg.norm(self.residual(trial)-source)
                except ValueError:
                    continue
                if trial_norm < (1-1e-4*factor)*norm2:
                    z=trial;record['step_length']=factor;accepted=True;break
            if not accepted:
                raise SolveFailure(f'Newton line search failed: {record}',z,history)
        raise SolveFailure(f'Newton limit: {history[-1]}',z,history)


class PunctureKrylov:
    """Use the repository's equation-independent native Krylov implementation."""
    class Options(ctypes.Structure):
        _fields_=[(k,ctypes.c_int) for k in ('method','max_iterations','restart',
            'verify_true_residual','legacy_bicgstab','eager_gmres_basis')]+[
            ('absolute_tolerance',ctypes.c_double),('dot',ctypes.c_void_p),('norm',ctypes.c_void_p)]
    class Result(ctypes.Structure):
        _fields_=[(k,ctypes.c_int) for k in ('status','iterations','operator_calls','preconditioner_calls')]+[
            (k,ctypes.c_double) for k in ('recurrence_residual','true_residual','relative_residual')]
    def __init__(self,library):
        self.library=ctypes.CDLL(str(Path(library).resolve()))
        self.callback=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double))
        self.library.PK_solve.restype=ctypes.c_int
        self.library.PK_solve.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),ctypes.POINTER(self.Options),self.callback,
            self.callback,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.POINTER(self.Result)]
    def solve(self,action,inverse,rhs,atol,max_iterations,restart):
        rhs=np.ascontiguousarray(rhs,dtype=np.float64);n=len(rhs);x=np.zeros_like(rhs)
        errors=[]
        def wrap(fn):
            def call(_,a,b):
                try:
                    np.ctypeslib.as_array(b,shape=(n,))[:]=fn(np.ctypeslib.as_array(a,shape=(n,)))
                    return 0
                except Exception as exc:
                    errors.append(exc);return 1
            return self.callback(call)
        A,M=wrap(action),wrap(inverse)
        options=self.Options(2,max_iterations,restart,1,0,0,atol,None,None)
        result=self.Result()
        self.library.PK_solve(n,rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),ctypes.byref(options),
            A,M,None,None,None,ctypes.byref(result))
        if errors:raise errors[0]
        return x,{key:getattr(result,key) for key,_ in result._fields_}
