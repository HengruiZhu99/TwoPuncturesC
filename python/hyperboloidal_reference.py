"""Independent Schwarzschild oracle for the current compact hyperboloidal slice.

This is validation data, not an elliptic equation implementation. SciPy DOP853
and incomplete beta functions independently reproduce NativeWormhole's map.
The elliptic solver may consume ``free_data`` (Omega and K jets) only. Exact
phi/q/v from ``sample`` belong exclusively to initial guesses and error checks.

Conventions: gamma_ij=psi**4 delta_ij, phi=sqrt(Omega)*psi,
Ahat_ij=(3/2)*q*(n_i*n_j-delta_ij/3), W^i=v*x^i,
q=(4/3)*r*v'. Thus q is the radial CTT eigenvalue, not the evolution Ar.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import betainc, betaln

NATIVE_ROOT = Path('/Users/hz0693/.codex/worktrees/scri-ko01/hyperboloidal')
SOURCE_SHA256 = {
    'src/z4c/hyperboloidal/native_wormhole.hpp': '6588c562661bb7ba8d701dd8e9e42e22708e864b5d55e4ab3966dca357ab7e72',
    'src/z4c/hyperboloidal/conformal_profile.hpp': '1bd083493adceb30c1541d20d948ae2f17ee6fd4dc9a1c788067dcd684cbfb30',
    'src/z4c/hyperboloidal/central_z4c_configuration.hpp': '47411b63291116de91c5e070acd8bacdc67170f659eb3e4d84be7923e595f0a0',
    'tst/spherical_optimization/api.cpp': 'acf3cd6e5292740f9574a3192b3c63e272d321ed2510f329b5d6b4be1a54d823',
}


def source_provenance(root=NATIVE_ROOT):
    """Read-only source identities; a mismatch is evidence, never silently fixed."""
    root = Path(root)
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in SOURCE_SHA256}


def _sqrt_series(a):
    out = np.zeros_like(a)
    out[0] = np.sqrt(a[0])
    for n in range(1, len(a)):
        out[n] = (a[n]-sum(out[j]*out[n-j] for j in range(1, n)))/(2*out[0])
    return out


def _inverse_series(a):
    out = np.zeros_like(a)
    out[0] = 1/a[0]
    for n in range(1, len(a)):
        out[n] = -sum(a[j]*out[n-j] for j in range(1, n+1))/a[0]
    return out


class SchwarzschildReference:
    """Native M0=1, L=3 (K_scri=-1), 20M--40M anchor, compact b=.97 Schwarzschild slice.

    r0 is the fixed inner compact join, k the isotropic-coordinate scale,
    and c is the puncture coefficient in phi=c/r+u. The 20--40M anchor
    fixes r0 and k; the final b=.97 transition ends at approximately 98.48M.
    """
    def __init__(self, mass=1.0, compact_end=.97, tolerance=2e-13,
                 curvature_radius=3.0, gauge_begin_fraction=0.25):
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError('positive finite mass required')
        if not np.isfinite(curvature_radius) or curvature_radius <= 0:
            raise ValueError('positive finite curvature_radius required')
        if not 0 < gauge_begin_fraction < 1:
            raise ValueError('gauge_begin_fraction must lie in (0, 1)')
        if not 0 < tolerance <= 1e-8:
            raise ValueError('invalid integration tolerance')
        self.mass = float(mass)
        self.L = float(curvature_radius)
        self.curvature_radius = self.L
        self.K_scri = -3.0 / self.L
        self.gauge_begin_fraction = float(gauge_begin_fraction)
        self.tolerance = tolerance
        self.compact_end = float(compact_end)
        self.omega_plateau = .42 / self.L
        self.R0, self.R1 = 20*self.mass, 40*self.mass
        def native_s(y):
            return float(betainc(7, 7, np.clip((1/y-self.R0)/(self.R1-self.R0), 0, 1))) if y else 1.
        def integrand(y):
            s_phys = native_s(y) / self.L
            return 1/np.sqrt(y*y-2*self.mass*y**3+s_phys*s_phys)
        j0 = quad(integrand, 0, 1/self.R0, points=[1/self.R1],
                  epsabs=tolerance, epsrel=tolerance, limit=150)[0]
        self.r0 = np.exp(-j0)
        self.k = self.r0/((self.R0-self.mass+np.sqrt(self.R0*(self.R0-2*self.mass)))/2)
        native_outer = np.exp(-quad(integrand, 0, 1/self.R1,
                                   epsabs=tolerance, epsrel=tolerance)[0])
        if not native_outer < self.compact_end < 1:
            raise ValueError('compact endpoint must extend the anchor transition')
        self.r_omega = self.r0+.25*(1-self.r0)
        self.gauge_begin = self.r0+self.gauge_begin_fraction*(1-self.r0)
        self.u0 = np.sqrt(self.omega_plateau/self.k)
        self.puncture_radius = self.mass*self.k/2
        self.c = self.u0*self.puncture_radius
        self._outer = solve_ivp(self._outer_rhs, (1., self.compact_end), [0.],
            method='DOP853', rtol=tolerance, atol=tolerance/100, max_step=.001,
            dense_output=True)
        if not self._outer.success:
            raise RuntimeError(self._outer.message)
        self.y_end = float(self._outer.y[0, -1])
        def solve(p, tol):
            def rhs(r, y):
                s_phys = betainc(p, 7, np.clip((r-self.r0)/(self.compact_end-self.r0), 0, 1)) / self.L
                return [-np.sqrt(y[0]**2-2*self.mass*y[0]**3+s_phys*s_phys)/r]
            sol = solve_ivp(rhs, (self.compact_end, self.r0), [self.y_end],
                method='DOP853', rtol=tol, atol=tol/100, max_step=.001,
                dense_output=True)
            if not sol.success:
                raise RuntimeError(sol.message)
            return sol
        self.shape = brentq(lambda p: solve(p, tolerance).y[0, -1]-1/self.R0,
                            7., 150., xtol=2e-12, rtol=2e-14)
        self._transition = solve(self.shape, tolerance)
        self.join_residual = self._transition.y[0, -1]*self.R0-1
        self._build_outer_series()
        # Optional vector oracle: integrated independently of the elliptic solve.
        def vector_rhs(r, unused):
            return [3*self._geometry(np.asarray([r]))['q'][0]/(4*r)]
        self._vector = solve_ivp(vector_rhs, (self.compact_end, self.r0), [0.],
            method='DOP853', rtol=tolerance, atol=tolerance/100, max_step=.001,
            dense_output=True)
        if not self._vector.success:
            raise RuntimeError(self._vector.message)

    def _outer_rhs(self, r, y):
        return [-np.sqrt(1.0/(self.L*self.L)+y[0]**2-2*self.mass*y[0]**3)/r]

    def _build_outer_series(self):
        # Taylor series in epsilon=1-r avoids cancellation in phi'' near scri.
        # Solved in dimensionless tilde_y = L * y, then rescaled back to y = tilde_y / L.
        n = 12
        m_over_L = self.mass / self.L
        y = np.zeros(n+2)
        for j in range(n+1):
            y2 = np.convolve(y, y)[:j+1]
            y3 = np.convolve(y2, y)[:j+1]
            arg = y2-2*m_over_L*y3
            arg[0] += 1
            f = _sqrt_series(arg)
            y[j+1] = np.sum(f)/(j+1)
        self._y_series = y / self.L
        den = np.convolve([1., -1.], y[1:])[:n+1]
        phi2 = np.convolve([1., -.5], _inverse_series(den))[:n+1]
        self._phi_series = _sqrt_series(phi2)
        y2 = np.convolve(y, y)[:n+1]
        y3 = np.convolve(y2, y)[:n+1]
        arg = y2-2*m_over_L*y3
        arg[0] += 1
        self._alpha_series = np.convolve(np.convolve([1., -1.], phi2),
                                         _sqrt_series(arg))[:n+1] / self.L

    def _radii(self, r):
        r = np.asarray(r, dtype=float)
        if np.any(~np.isfinite(r)) or np.any(r < 0) or np.any(r > 1):
            raise ValueError('r must lie in the closed compact ball [0,1]')
        return r

    def omega_jets(self, r):
        r = self._radii(r)
        o = np.full_like(r, self.omega_plateau)
        op, opp = np.zeros_like(r), np.zeros_like(r)
        mask = (r > self.r0) & (r < self.r_omega)
        z = (r[mask]-self.r0)/(self.r_omega-self.r0)
        width = self.r_omega-self.r0
        s = betainc(7, 7, z)
        sp = 12012*(z*(1-z))**6/width
        spp = 72072*(z*(1-z))**5*(1-2*z)/width**2
        delta = (1-r[mask]**2)/(2*self.L)-self.omega_plateau
        o[mask] += s*delta
        op[mask] = sp*delta-s*r[mask]/self.L
        opp[mask] = spp*delta-2*sp*r[mask]/self.L-s/self.L
        outer = r >= self.r_omega
        o[outer] = (1-r[outer])*(1+r[outer])/(2*self.L)
        op[outer], opp[outer] = -r[outer]/self.L, -1.0/self.L
        return o, op, opp

    def _switch(self, r):
        s = np.where(r >= self.compact_end, 1., 0.)
        sp, spp = np.zeros_like(r), np.zeros_like(r)
        mask = (r > self.r0) & (r < self.compact_end)
        z = (r[mask]-self.r0)/(self.compact_end-self.r0)
        s[mask] = betainc(self.shape, 7, z)
        sp[mask] = np.exp((self.shape-1)*np.log(z)+6*np.log1p(-z)
                          -betaln(self.shape, 7))/(self.compact_end-self.r0)
        spp[mask] = sp[mask]*((self.shape-1)/(r[mask]-self.r0)
                             -6/(self.compact_end-r[mask]))
        return s, sp, spp

    def _geometry(self, r):
        s, sp, spp = self._switch(r)
        y = np.zeros_like(r)
        core = r <= self.r0
        y[core] = self.k*r[core]/(r[core]+self.puncture_radius)**2
        transition = (r > self.r0) & (r < self.compact_end)
        if np.any(transition):
            y[transition] = self._transition.sol(r[transition])[0]
        outer = r >= self.compact_end
        if np.any(outer):
            y[outer] = self._outer.sol(r[outer])[0]
        close = r > 1-1e-4
        y[close] = np.polynomial.polynomial.polyval(1-r[close], self._y_series)
        w = r*y
        yp, ypp = np.zeros_like(r), np.zeros_like(r)
        # Inner analytic wormhole map includes both sides of the throat.
        d = self.puncture_radius
        yp[core] = self.k*(d-r[core])/(r[core]+d)**3
        ypp[core] = 2*self.k*(r[core]-2*d)/(r[core]+d)**4
        outer_core = ~core
        s_phys, sp_phys, spp_phys = s / self.L, sp / self.L, spp / self.L
        F = np.sqrt(y*y-2*self.mass*y**3+s_phys*s_phys)
        yp[outer_core] = -F[outer_core]/r[outer_core]
        ypp[outer_core] = ((F+y-3*self.mass*y*y)/np.where(r != 0, r*r, 1)
                            -s_phys*sp_phys/np.where(r*F != 0, r*F, 1))[outer_core]
        wp, wpp = y+r*yp, 2*yp+r*ypp
        delta, dp = np.zeros_like(r), np.zeros_like(r)
        if np.any(transition):
            t = transition
            a = F[t]/y[t]
            Fp = ((y[t]-3*self.mass*y[t]**2)*yp[t]+s_phys[t]*sp_phys[t])/F[t]
            log_ap = Fp/F[t]-yp[t]/y[t]
            delta[t] = -r[t]*sp_phys[t]/a
            dp[t] = -(sp_phys[t]+r[t]*spp_phys[t]-r[t]*sp_phys[t]*log_ap)/a
        K, dK = -3*s_phys+delta, -3*sp_phys+dp
        q, dq = np.zeros_like(r), np.zeros_like(r)
        q[transition] = (2/3)*delta[transition]/w[transition]**3
        dq[transition] = (2/3)*(dp[transition]-3*delta[transition]*wp[transition]/w[transition])/w[transition]**3
        return dict(y=y, w=w, dw=wp, ddw=wpp, S=s, dS=sp, ddS=spp,
                    K=K, dK=dK, q=q, dq=dq, lambda_r=-s_phys+delta, lambda_t=-s_phys)

    def free_data(self, r):
        """Only prescribed Omega and K jets; no exact scalar/vector solution."""
        r = self._radii(r)
        shape = r.shape
        rr = r.reshape(-1)
        o, op, opp = self.omega_jets(rr)
        g = self._geometry(rr)
        return {name: value.reshape(shape) for name, value in
                dict(omega=o, domega=op, ddomega=opp, K=g['K'], dK=g['dK']).items()}

    def sample(self, r, include_vector=True):
        """Exact solution for verification only; scalar input preserves shape."""
        r = self._radii(r)
        shape = r.shape
        r = r.reshape(-1)
        g = self._geometry(r)
        o, op, opp = self.omega_jets(r)
        phi = np.full_like(r, np.inf)
        phip = np.full_like(r, -np.inf)
        phipp = np.full_like(r, np.inf)
        core = (r > 0) & (r <= self.r0)
        phi[core] = self.u0+self.c/r[core]
        phip[core] = -self.c/r[core]**2
        phipp[core] = 2*self.c/r[core]**3
        middle = (r > self.r0) & (r <= 1-1e-4)
        w, wp, wpp = g['w'], g['dw'], g['ddw']
        phi[middle] = np.sqrt(o[middle]/w[middle])
        logp = .5*(op[middle]/o[middle]-wp[middle]/w[middle])
        logpp = .5*(opp[middle]/o[middle]-(op[middle]/o[middle])**2
                     -wpp[middle]/w[middle]+(wp[middle]/w[middle])**2)
        phip[middle] = phi[middle]*logp
        phipp[middle] = phi[middle]*(logp*logp+logpp)
        close = r > 1-1e-4
        eps = 1-r[close]
        p = np.polynomial.polynomial
        phi[close] = p.polyval(eps, self._phi_series)
        phip[close] = -p.polyval(eps, p.polyder(self._phi_series))
        phipp[close] = p.polyval(eps, p.polyder(self._phi_series, 2))
        u = np.full_like(r, self.u0)
        not_core = r > self.r0
        u[not_core] = phi[not_core]-self.c/r[not_core]
        chi = phi**-4
        Abar = np.zeros_like(r)
        finite = (r > 0) & (r < 1)
        Abar[finite] = g['q'][finite]*o[finite]**2*chi[finite]**1.5
        lapse, shift = np.zeros_like(r), np.zeros_like(r)
        lapse[core] = o[core]/(1+self.puncture_radius/r[core])**2
        outside = (r > self.r0) & (r < 1)
        if np.any(outside):
            R = 1/g['y'][outside]
            s = g['S'][outside]
            s_phys = s / self.L
            rho = (R-self.mass+np.sqrt(R*(R-2*self.mass)))/2
            free = o[outside]*((1-s)/(1+self.mass/(2*rho))**2
                              +s*np.sqrt(1-2*self.mass/R+(R/self.L)**2))
            stationary = o[outside]*np.sqrt(1-2*self.mass/R+(R*s_phys)**2)
            z = np.clip((r[outside]-self.r0)/(self.gauge_begin-self.r0), 0, 1)
            blend = z**5*(126+z*(-420+z*(540+z*(-315+70*z))))
            lapse[outside] = (1-blend)*free+blend*stationary
            shift[outside] = -s_phys*r[outside]
        lapse[close] = p.polyval(eps, self._alpha_series)
        shift[r == 1] = -1.0 / self.L
        R = np.full_like(r, np.inf)
        np.divide(1., g['y'], out=R, where=g['y'] != 0)
        psi = np.full_like(r, np.inf)
        np.divide(1., np.sqrt(w), out=psi, where=w > 0)
        out = dict(g, omega=o, domega=op, ddomega=opp, phi=phi, dphi=phip,
                   ddphi=phipp, u=u, chi=chi, Abar_rr=Abar, lapse=lapse,
                   shift=shift, psi=psi, R=R, tensor_amplitude=1.5*g['q'])
        if include_vector:
            v = np.zeros_like(r)
            inside = r < self.compact_end
            if np.any(inside):
                v[inside] = self._vector.sol(np.maximum(r[inside], self.r0))[0]
            out['v'] = v
        return {name: value.reshape(shape) for name, value in out.items()}
