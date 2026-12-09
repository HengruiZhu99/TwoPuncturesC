"""General curved CTT data -> the production 31-field Cartesian state.

No spherical projection, metric flattening, scri endpoint replacement, or
constraint repair is performed. Scalar/tensor data are sampled as supplied.
The production boundary operator remains responsible for its dependent
normal-shift and D closure when an RHS is evaluated.
"""
import numpy as np
from scipy.special import betainc

from hyperboloidal_reference import SchwarzschildReference


def conformal_evolution_fields(data):
    """Return determinant-normalized Z4c geometry from Cartesian CTT fields.

    Required: phi, h, dh[...,i,j,k], Ahat[...,i,j] (contravariant), K, omega.
    Z_i=Theta=0 initializes Lambda to the contracted connection of gt.
    """
    h = np.asarray(data['h'])
    dh = np.asarray(data['dh'])
    phi, omega = np.asarray(data['phi']), np.asarray(data['omega'])
    determinant = np.linalg.det(h)
    if np.any(determinant <= 0) or np.any(phi <= 0):
        raise ValueError('CTT metric and scalar must be positive')
    inverse = np.linalg.inv(h)
    rootdet = determinant**(1/3)
    metric = h/rootdet[..., None, None]
    dlogdet = np.einsum('...ij,...jik->...k', inverse, dh)
    dmetric = (dh-h[..., :, :, None]*dlogdet[..., None, None, :]/3)/rootdet[..., None, None, None]
    # det(gt)=1, so contracted Christoffel is -partial_j gt^{ij}.
    contracted = rootdet[..., None]*(
        np.einsum('...ia,...jb,...abj->...i', inverse, inverse, dh)
        -np.einsum('...ij,...j->...i', inverse, dlogdet)/3)
    A_cov = np.einsum('...ik,...jl,...kl->...ij', h, h, data['Ahat'])
    chi = phi**-4/rootdet
    curvature = omega[..., None, None]**2*phi[..., None, None]**-6/rootdet[..., None, None]*A_cov
    return dict(bar_chi=chi, metric=metric, dmetric=dmetric, bar_A=curvature,
                Lambda=contracted, K=np.asarray(data['K']), determinant_h=determinant)


class CurvedEvolutionExporter:
    """Wrap any composite CTT sampler exposing .conformal(points).

    The default native gauge preserves supplied production lapse and shift
    values. With no native field table, the current independent reference
    supplies those gauge values. The optional ``precollapsed-core`` choice
    uses alpha_bar=Omega**2/(k*phi**2), matching the current Schwarzschild
    inner prescription, with a C6 blend back to native gauge on .45<r<.60.
    Beta remains the native Cartesian shift. B=J=0 are free gauge initial
    data; D=Lambda chooses a zero initial auxiliary difference. D=Lambda is
    not imposed during evolution, which includes its damping/memory term.
    """
    def __init__(self, sampler, reference=None, gauge='native', gauge_window=(.45,.60)):
        self.sampler = sampler
        self.reference = reference or SchwarzschildReference()
        if gauge not in ('native','precollapsed-core'):
            raise ValueError('unknown initial gauge')
        self.gauge = gauge
        self.gauge_window = tuple(map(float, gauge_window))
        if not 0 < self.gauge_window[0] < self.gauge_window[1] < self.reference.r0:
            raise ValueError('initial gauge blend must remain inside the flat Omega core')
        self.export_metadata = dict(
            geometry_fields='chi, determinant-normalized gt, Abar, K+3, contracted Lambda from full curved Cartesian CTT data',
            gauge=f'{gauge}; native shift; B=0, D=Lambda initially, J=0; no angular projection',
            qualification='initial-state export only; discrete surface/adjacent-row compatibility requires actual production RHS audit')
        free_data=getattr(sampler,'free_data',None)
        if hasattr(free_data,'vector_background_metadata'):
            self.export_metadata['vector_boundary_free_data']=dict(free_data.vector_background_metadata)
        if hasattr(free_data,'scalar_seed_metadata'):
            self.export_metadata['scalar_seed_split']=dict(free_data.scalar_seed_metadata)

    def conformal(self, points):
        return self.sampler.conformal(points)

    def evolution_fields(self, points, native_fields=None):
        points = np.asarray(points, dtype=float)
        if points.shape[-1:] != (3,):
            raise ValueError('Cartesian points must have final extent3')
        data = self.sampler.conformal(points)
        geometry = conformal_evolution_fields(data)
        shape = points.shape[:-1]
        r = np.linalg.norm(points, axis=-1)
        if np.any(~np.isfinite(r)) or np.any(r > 1+2e-14):
            raise ValueError('points lie outside the compact unit ball')
        L = self.reference.L
        if native_fields is None:
            out = np.zeros(shape+(31,))
            # Preserve points; round only a nominal endpoint profile argument.
            gauge = self.reference.sample(np.minimum(r,1.), include_vector=False)
            alpha = gauge['lapse']
            direction = np.divide(points, r[...,None], out=np.zeros_like(points), where=r[...,None]!=0)
            beta = gauge['shift'][...,None]*direction
        else:
            out = np.array(native_fields, dtype=float, copy=True)
            if out.shape != shape+(31,):
                raise ValueError('native fields must have shape (...,31)')
            alpha = out[...,18]+(1+r*r)/(2*L)
            beta = out[...,22:25]-points/L
        if self.gauge == 'precollapsed-core':
            lo, hi = self.gauge_window
            F = 1-betainc(7,7,np.clip((r-lo)/(hi-lo),0,1))
            central = np.asarray(data['omega'])**2/(self.reference.k*np.asarray(data['phi'])**2)
            alpha = alpha+F*(central-alpha)
        ti,tj = np.triu_indices(3)
        out[...,0] = geometry['bar_chi']
        out[...,1:7] = (geometry['metric']-np.eye(3))[...,ti,tj]
        out[...,7:13] = geometry['bar_A'][...,ti,tj]
        out[...,13] = geometry['K']+3.0/L
        out[...,14] = 0
        out[...,15:18] = geometry['Lambda']
        # Preserve native gauge reference-subtracted bytes where unchanged;
        # an add/subtract round trip would introduce needless scri roundoff.
        if native_fields is None:
            out[...,18] = alpha-(1+r*r)/(2*L)
        elif self.gauge == 'precollapsed-core':
            mask=F!=0
            out[...,18][mask]=alpha[mask]-(1+r[mask]*r[mask])/(2*L)
        out[...,19:22] = 0
        if native_fields is None:
            out[...,22:25] = beta+points/L
        out[...,25:28] = geometry['Lambda']
        out[...,28:31] = 0
        if not np.all(np.isfinite(out)) or np.any(out[...,0]<=0) or np.any(alpha<=0):
            raise ValueError('nonfinite or nonpositive exported evolution geometry/lapse')
        return out


def physical_horizon_jet(data):
    """Physical ADM first jet for the built-in FastFlow callback.

    Requires grad_phi and grad_omega in addition to the CTT export fields.
    Output dgamma keeps the Python derivative-last convention; the C++
    HorizonGeometry callback must assign derivative[k][i][j]=dgamma[i,j,k].
    This physical conversion is undefined at scri and rejects Omega<=0.
    """
    phi, omega = np.asarray(data['phi']), np.asarray(data['omega'])
    if np.any(omega<=0):
        raise ValueError('physical horizon geometry is undefined at scri')
    h = np.asarray(data['h'])
    psi = phi/np.sqrt(omega)
    gamma = psi[...,None,None]**4*h
    grad_o = data['grad_omega'] if 'grad_omega' in data else data['domega']
    dlogpsi = np.asarray(data['grad_phi'])/phi[...,None]-np.asarray(grad_o)/(2*omega[...,None])
    dgamma = psi[...,None,None,None]**4*(data['dh']+4*h[..., :, :, None]*dlogpsi[...,None,None,:])
    A_cov = np.einsum('...ik,...jl,...kl->...ij',h,h,data['Ahat'])
    K_cov = psi[...,None,None]**-2*A_cov+gamma*np.asarray(data['K'])[...,None,None]/3
    return dict(gamma=gamma,K_cov=K_cov,dgamma=dgamma)


def binary_archive_exporter(solution_path):
    """Audit factory: lapse collapses at the solved binary's own punctures."""
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    sampler=BinaryCTTSampler.from_archive(solution_path)
    return CurvedEvolutionExporter(sampler,reference=sampler.reference,gauge='precollapsed-core')
