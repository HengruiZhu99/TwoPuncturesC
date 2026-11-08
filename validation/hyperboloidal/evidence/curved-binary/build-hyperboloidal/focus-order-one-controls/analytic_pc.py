"""Candidate preconditioner only; the active prolate module is unchanged.

Use exact product-rule coefficients for the known D**(-p) focus factor.
Finite differences act only on P, rather than on the singular product f*P.
This changes neither the spectral differential operator nor its boundary rows.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from hyperboloidal_prolate import _finite_difference


def product_coefficients(grid, order):
    """Return physical (t,eta) coefficients of Delta(q^m D^-p P)."""
    mode = grid.modes.index(order)
    m, p = grid.exponents[mode], grid.focus_powers[mode]
    t, eta = grid.t[:, None], grid.eta[None, :]
    xi = (1+t)/(1-t)
    D = (xi-eta)*(xi+eta)
    Dt = 4*xi/(1-t)**2
    Dtt = 8/(1-t)**4+8*xi/(1-t)**3
    De, Dee = -2*eta, -2.
    ft = -p*Dt/D
    fe = -p*De/D
    ftt = p*(p+1)*(Dt/D)**2-p*Dtt/D
    fee = p*(p+1)*(De/D)**2-p*Dee/D
    At, Ae = t*(1-t)**2, 1-eta**2
    Bt, Be = (m+1)*(1-t)**2, -2*(m+1)*eta
    potential = (-m*(m+1)+At*ftt+Bt*ft+Ae*fee+Be*fe
                 +(m*m-order*order)*((1-t)**2/(4*t)+1/(1-eta**2)))
    return dict(radial_second=np.broadcast_to(At,D.shape),radial_first=Bt+2*At*ft,
                polar_second=np.broadcast_to(Ae,D.shape),polar_first=Be+2*Ae*fe,
                potential=potential,scale=(t*(1-eta**2))**(.5*m)*D**(-p)/(grid.b**2*D))


def analytic_product_fd_matrix(grid, order):
    nt, ne, _ = grid.coefficient_shape
    dt,dtt = _finite_difference(grid.t)
    de,dee = _finite_difference(grid.eta)
    derivatives = dict(radial_first=sparse.kron(dt,sparse.eye(ne)),
                       radial_second=sparse.kron(dtt,sparse.eye(ne)),
                       polar_first=sparse.kron(sparse.eye(nt),de),
                       polar_second=sparse.kron(sparse.eye(nt),dee))
    coefficients = product_coefficients(grid,order)
    operator = sparse.diags(coefficients['potential'].reshape(-1))
    for name,matrix in derivatives.items():
        operator += sparse.diags(coefficients[name].reshape(-1))@matrix
    operator = (sparse.diags(coefficients['scale'].reshape(-1))@operator).tolil()
    k = grid.modes.index(order)
    q = np.sqrt(grid.tmax*(1-grid.eta**2))
    xi = (1+grid.tmax)/(1-grid.tmax)
    factor = q**grid.exponents[k]/((xi-grid.eta)*(xi+grid.eta))**grid.focus_powers[k]
    for j in range(ne):
        row = (nt-1)*ne+j
        operator.rows[row] = list(np.arange(nt)*ne+j)
        operator.data[row] = list(factor[j]*grid.outer_weights)
    return operator.tocsc()


def analytic_product_preconditioner(grid, order):
    return splu(analytic_product_fd_matrix(grid,order))
