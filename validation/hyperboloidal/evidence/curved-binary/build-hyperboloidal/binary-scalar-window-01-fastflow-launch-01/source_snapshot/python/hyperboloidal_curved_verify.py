"""Independent physical ADM observer for general Cartesian metric samples.

No elliptic residual, CTT differential operator, or conformal-flatness
assumption enters cartesian_adm_constraints.  Its input contains only the
physical covariant gamma_ij and K_ij at arbitrary Cartesian points.
"""
import numpy as np


def metric_geometry_from_jets(metric, first, second):
    """Compute the Levi-Civita connection/Ricci tensor, derivative indices last."""
    g, dg, ddg = (np.asarray(v, dtype=float) for v in (metric, first, second))
    shape = g.shape[:-2]
    if g.shape[-2:] != (3, 3) or dg.shape != shape+(3, 3, 3) or ddg.shape != shape+(3, 3, 3, 3):
        raise ValueError('incompatible metric jets')
    np.linalg.cholesky(g)
    gi = np.linalg.inv(g)
    dgi = -np.einsum('...ia,...abk,...bj->...ijk', gi, dg, gi)
    # First-kind connection C_aij, assembled independently of the solver.
    # Explicit permutations avoid any derivative/component-axis ambiguity.
    C = np.empty(shape+(3, 3, 3))
    dC = np.empty(shape+(3, 3, 3, 3))
    for a in range(3):
        for i in range(3):
            for j in range(3):
                C[..., a, i, j] = .5*(dg[..., a, j, i]+dg[..., a, i, j]-dg[..., i, j, a])
                dC[..., a, i, j, :] = .5*(ddg[..., a, j, i, :]+ddg[..., a, i, j, :]-ddg[..., i, j, a, :])
    G = np.einsum('...ka,...aij->...kij', gi, C)
    dG = np.einsum('...kam,...aij->...kijm', dgi, C)+np.einsum('...ka,...aijm->...kijm', gi, dC)
    Ricci = np.einsum('...kijk->...ij', dG)-np.einsum('...kikj->...ij', dG)
    Ricci += np.einsum('...kkl,...lij->...ij', G, G)-np.einsum('...kjl,...lik->...ij', G, G)
    return dict(inverse=gi, dinverse=dgi, Gamma=G, dGamma=dG, Ricci=Ricci,
                R=np.einsum('...ij,...ij->...', gi, Ricci))


def longitudinal_from_jets(metric, first, second, W, dW, ddW):
    """Independent L_h W/divergence using the Lie derivative of the LOWER metric.

    This auxiliary function checks puncture asymptotics.  The physical ADM
    observer below does not use it.
    """
    g, dg, ddg = map(np.asarray, (metric, first, second))
    W, dW, ddW = map(np.asarray, (W, dW, ddW))
    geo = metric_geometry_from_jets(g, dg, ddg)
    gi, dgi, G, dG = (geo[k] for k in ('inverse', 'dinverse', 'Gamma', 'dGamma'))
    div = np.einsum('...ii->...', dW)+np.einsum('...iik,...k->...', G, W)
    ddiv = np.einsum('...iim->...m', ddW)+np.einsum('...iikm,...k->...m', dG, W)+np.einsum('...iik,...km->...m', G, dW)
    cov = np.einsum('...k,...ijk->...ij', W, dg)
    cov += np.einsum('...ik,...kj->...ij', g, dW)+np.einsum('...jk,...ki->...ij', g, dW)
    cov -= (2/3)*g*div[..., None, None]
    dcov = np.einsum('...km,...ijk->...ijm', dW, dg)+np.einsum('...k,...ijkm->...ijm', W, ddg)
    dcov += np.einsum('...ikm,...kj->...ijm', dg, dW)+np.einsum('...ik,...kjm->...ijm', g, ddW)
    dcov += np.einsum('...jkm,...ki->...ijm', dg, dW)+np.einsum('...jk,...kim->...ijm', g, ddW)
    dcov -= (2/3)*(dg*div[..., None, None, None]+g[..., None]*ddiv[..., None, None, :])
    up = np.einsum('...ia,...jb,...ab->...ij', gi, gi, cov)
    dup = np.einsum('...iam,...jb,...ab->...ijm', dgi, gi, cov)
    dup += np.einsum('...ia,...jbm,...ab->...ijm', gi, dgi, cov)
    dup += np.einsum('...ia,...jb,...abm->...ijm', gi, gi, dcov)
    divergence = np.einsum('...ijj->...i', dup)+np.einsum('...ijk,...kj->...i', G, up)+np.einsum('...jjk,...ik->...i', G, up)
    return dict(L_cov=cov, L_up=up, div_L=divergence)


def cartesian_adm_constraints(sample, points, step):
    """FD4 physical H=R+K^2-K_ij K^ij and M_i=D_j K^j_i-D_i K.

    sample is a callable (or object.physical) returning gamma and K_cov.
    step is a positive Cartesian coordinate spacing, or an array broadcast
    to the point shape for locally scaled observation.  Only off-puncture,
    strictly interior points are admissible; the sampler enforces its domain.
    """
    x = np.asarray(points, dtype=float)
    step = np.asarray(step, dtype=float)
    if x.shape[-1:] != (3,) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(step)) or np.any(step <= 0):
        raise ValueError('finite Cartesian points and positive finite step required')
    shape = x.shape[:-1]
    spacing = np.broadcast_to(step, shape).reshape(-1)
    x = x.reshape(-1, 3)
    call = sample if callable(sample) else sample.physical
    offsets = [np.zeros(3)]
    axes, planes = {}, {}
    nodes = (-2, -1, 1, 2)
    for a in range(3):
        axes[a] = []
        for n in nodes:
            d = np.zeros(3); d[a] = n
            axes[a].append(len(offsets)); offsets.append(d)
    for a in range(3):
        for b in range(a+1, 3):
            planes[a, b] = []
            for n in nodes:
                row = []
                for m in nodes:
                    d = np.zeros(3); d[a], d[b] = n, m
                    row.append(len(offsets)); offsets.append(d)
                planes[a, b].append(row)
    stencil = x[:, None, :]+spacing[:, None, None]*np.asarray(offsets)[None, :, :]
    data = call(stencil.reshape(-1, 3))
    gs = np.asarray(data['gamma']).reshape(len(x), len(offsets), 3, 3)
    ks = np.asarray(data['K_cov']).reshape(gs.shape)
    if np.any(~np.isfinite(gs)) or np.any(~np.isfinite(ks)):
        raise ValueError('sampler returned nonfinite physical tensors')
    g, kc = gs[:, 0], ks[:, 0]
    dg, dk = np.empty((len(x), 3, 3, 3)), np.empty((len(x), 3, 3, 3))
    ddg = np.empty((len(x), 3, 3, 3, 3))
    first = np.array([1., -8., 8., -1.])/12
    second = np.array([-1., 16., 16., -1.])/12
    for a, indices in axes.items():
        dg[..., a] = np.einsum('n,qnij->qij', first, gs[:, indices]-g[:, None])/spacing[:, None, None]
        dk[..., a] = np.einsum('n,qnij->qij', first, ks[:, indices]-kc[:, None])/spacing[:, None, None]
        ddg[..., a, a] = np.einsum('n,qnij->qij', second, gs[:, indices]-g[:, None])/spacing[:, None, None]**2
    for (a, b), indices in planes.items():
        centered = gs[:, np.asarray(indices)]-gs[:, axes[a]][:, :, None]-gs[:, axes[b]][:, None, :]+g[:, None, None]
        mixed = np.einsum('n,m,qnmij->qij', first, first, centered)/spacing[:, None, None]**2
        ddg[..., a, b] = ddg[..., b, a] = mixed
    geo = metric_geometry_from_jets(g, dg, ddg)
    gi, dgi, G = (geo[k] for k in ('inverse', 'dinverse', 'Gamma'))
    mixed = np.einsum('...ja,...ai->...ji', gi, kc)
    dmixed = np.einsum('...jam,...ai->...jim', dgi, kc)+np.einsum('...ja,...aim->...jim', gi, dk)
    trace = np.einsum('...ii->...', mixed)
    square = np.einsum('...ij,...ji->...', mixed, mixed)
    dtrace = np.einsum('...iim->...m', dmixed)
    M = np.einsum('...jij->...i', dmixed)+np.einsum('...jjk,...ki->...i', G, mixed)-np.einsum('...kji,...jk->...i', G, mixed)-dtrace
    out = dict(H=geo['R']+trace**2-square, M=M,
               M_norm=np.sqrt(np.maximum(0., np.einsum('...ij,...i,...j->...', gi, M, M))),
               R=geo['R'], Ricci=geo['Ricci'], gamma=g, K_cov=kc, Ktrace=trace, Ksquare=square)
    out = {k: v.reshape(shape+v.shape[1:]) for k, v in out.items()}
    out.update(points=np.asarray(points), step=float(step) if step.ndim == 0 else np.broadcast_to(step, shape).copy())
    return out
