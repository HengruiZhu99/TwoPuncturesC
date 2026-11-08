"""Local vector parametrix for unboosted Liu/QI punctures with orbital BY data.

The BY seed is specified contravariantly in the flat metric and then made
tracefree using h.  For h_ij=delta_ij+a*r*n_i*n_j+O(r**2), its divergence is
a*(-P+5*n*(P.n))/(4*r**2)+O(1/r).  The fixed field below cancels that leading
source.  It is NOT an exact momentum solution: the remainder may have r log r
regularity.  All derivatives are Cartesian, with derivative indices last.
"""
import numpy as np
from scipy.special import betainc


def puncture_log_jets(points, punctures, window=(.005, .012), log_scale=None, global_window=None):
    """Return W0,dW0,ddW0 for a sum of compactly supported local parametrices.

    Punctures contain center, liu_metric_linear, orbital_momentum_compact;
    velocity, if present, must vanish.  The default support lies strictly
    inside the native isolated-metric ball of radius .015.  log_scale changes
    the bounded part only and defaults to the inner cutoff radius.  Exact
    punctures are excluded: this is an explicit logarithm, never a floor.
    With global_window=(lo,hi), no local cutoffs are applied: the sum of raw
    parametrices is multiplied once by a C6 spherical cutoff about the
    origin. Its transition must begin beyond the original puncture windows.
    This changes only the analytic vector split, not the physical free data.
    """
    x = np.asarray(points, dtype=float)
    if x.shape[-1:] != (3,) or not np.all(np.isfinite(x)):
        raise ValueError('points must be finite Cartesian (...,3) arrays')
    inner, outer = map(float, window)
    scale = inner if log_scale is None else float(log_scale)
    if not 0 < inner < outer or not np.isfinite(scale) or scale <= 0:
        raise ValueError('require 0 < inner < outer and positive log_scale')
    if global_window is not None:
        glo, ghi = map(float, global_window)
        if not np.isfinite(glo+ghi) or not 0 < glo < ghi <= 1:
            raise ValueError('global_window must satisfy 0 < lo < hi <= 1')
        if any(np.linalg.norm(p['center'])+outer >= glo for p in punctures):
            raise ValueError('global transition must begin outside every local puncture window')
        global_radius = np.linalg.norm(x, axis=-1)
    shape = x.shape[:-1]
    W = np.zeros(shape+(3,))
    dW = np.zeros(shape+(3, 3))
    ddW = np.zeros(shape+(3, 3, 3))
    eye = np.eye(3)
    for puncture in punctures:
        if np.any(np.asarray(puncture.get('velocity', (0, 0, 0))) != 0):
            raise ValueError('Liu/QI vector parametrix requires unboosted seeds')
        P = np.asarray(puncture['orbital_momentum_compact'], dtype=float)
        a = float(puncture['liu_metric_linear'])
        if P.shape != (3,) or not np.all(np.isfinite(P)) or not np.isfinite(a):
            raise ValueError('invalid puncture asymptotic coefficients')
        if a == 0 or not np.any(P):
            continue
        dx = x-np.asarray(puncture['center'], dtype=float)
        radius = np.linalg.norm(dx, axis=-1)
        active = radius < outer if global_window is None else global_radius < ghi
        if np.any(radius[active] == 0):
            raise ValueError('logarithmic puncture is not a collocation point')
        if not np.any(active):
            continue
        y, r = dx[active], radius[active]
        s = np.einsum('ni,i->n', y, P)
        r2, r4, r6 = r*r, r**4, r**6
        raw = y*s[:, None]/r2[:, None]-P*np.log(r/scale)[:, None]
        draw = np.empty((len(r), 3, 3))
        ddraw = np.empty((len(r), 3, 3, 3))
        for i in range(3):
            for j in range(3):
                draw[:, i, j] = ((eye[i, j]*s+y[:, i]*P[j]-P[i]*y[:, j])/r2
                                 -2*y[:, i]*s*y[:, j]/r4)
                for k in range(3):
                    ddraw[:, i, j, k] = (eye[i, j]*P[k]+eye[i, k]*P[j]-P[i]*eye[j, k])/r2
                    ddraw[:, i, j, k] -= 2*(eye[i, j]*s*y[:, k]+eye[i, k]*s*y[:, j]
                        +y[:, i]*P[j]*y[:, k]+y[:, i]*P[k]*y[:, j]
                        +y[:, i]*s*eye[j, k]-P[i]*y[:, j]*y[:, k])/r4
                    ddraw[:, i, j, k] += 8*y[:, i]*s*y[:, j]*y[:, k]/r6
        if global_window is None:
            z = np.clip((r-inner)/(outer-inner), 0., 1.)
            eta = 1-betainc(7, 7, z)
            ep = -12012*z**6*(1-z)**6/(outer-inner)
            epp = -72072*z**5*(1-z)**5*(1-2*z)/(outer-inner)**2
            n = y/r[:, None]
            eg = ep[:, None]*n
            eh = epp[:, None, None]*n[:, :, None]*n[:, None, :]
            eh += (ep/r)[:, None, None]*(eye-n[:, :, None]*n[:, None, :])
        else:
            eta, eg, eh = np.ones(len(r)), np.zeros((len(r),3)), np.zeros((len(r),3,3))
        coefficient = 3*a/16
        W[active] += coefficient*eta[:, None]*raw
        dW[active] += coefficient*(eta[:, None, None]*draw+raw[:, :, None]*eg[:, None, :])
        ddW[active] += coefficient*(eta[:, None, None, None]*ddraw
            +draw[:, :, :, None]*eg[:, None, None, :]
            +draw[:, :, None, :]*eg[:, None, :, None]
            +raw[:, :, None, None]*eh[:, None, :, :])
    if global_window is not None:
        z = np.clip((global_radius-glo)/(ghi-glo), 0., 1.)
        eta = 1-betainc(7,7,z)
        ep = -12012*z**6*(1-z)**6/(ghi-glo)
        epp = -72072*z**5*(1-z)**5*(1-2*z)/(ghi-glo)**2
        normal = np.divide(x,global_radius[...,None],out=np.zeros_like(x),where=global_radius[...,None]>0)
        eg = ep[...,None]*normal
        transverse = np.divide(ep,global_radius,out=np.zeros_like(ep),where=global_radius>0)
        eh = epp[...,None,None]*normal[..., :,None]*normal[...,None,:]
        eh += transverse[...,None,None]*(eye-normal[..., :,None]*normal[...,None,:])
        ddW = (eta[...,None,None,None]*ddW+W[..., :,None,None]*eh[...,None,:,:]
            +dW[..., :, :,None]*eg[...,None,None,:]+dW[..., :,None,:]*eg[...,None,:,None])
        dW = eta[...,None,None]*dW+W[..., :,None]*eg[...,None,:]
        W = eta[...,None]*W
    return dict(W0=W, dW0=dW, ddW0=ddW)
