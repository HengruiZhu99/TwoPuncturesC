"""Independent angular normalization/sign controls for fixed-cut charges.

Analytic tensors below test charge functionals, not complete vacuum binaries.
The finite-radius Schwarzschild control separately uses physical geometry.
"""
import unittest
import numpy as np

from hyperboloidal_bondi import scri_bondi_charges
from hyperboloidal_hawking import coordinate_sphere_hawking_mass
from hyperboloidal_reference import SchwarzschildReference


def collar_sample(mass=1.0, momentum=(0., 0., 0.), spin=(0., 0., 0.),
                  C=0., boost=(0., 0., 0.), center=(0., 0., 0.), L=3.0):
    p, S, B, center = map(np.asarray, (momentum, spin, boost, center))
    def sample(x):
        r = np.linalg.norm(x, axis=-1); n = x/r[:, None]
        nn = n[:, :, None]*n[:, None, :]
        dot = np.sum(x*p,axis=-1)
        # w = a*r^-3 + (3/(8*L))*(p.x)*r^-4 has independent monopole/dipole for aspect = 8*L*w + q/(2*L).
        a = (mass-C/L)/(8*L)
        w = a/r**3+3*dot/(8*L*r**4)
        dw = -3*a*x/r[:, None]**5
        dw += 3/(8*L)*(p/r[:, None]**4-4*dot[:, None]*x/r[:, None]**6)
        ddw = a/r[:, None, None]**5*(15*nn-3*np.eye(3))
        ddw += 3/(8*L)*(-4/r[:, None, None]**6*(p[None, :, None]*x[:, None, :]+x[:, :, None]*p[None, None, :]+dot[:, None, None]*np.eye(3))
                     +24*dot[:, None, None]*x[:, :, None]*x[:, None, :]/r[:, None, None]**8)
        ot = (1-r*r)/2; got = -x
        o = ot/L; go = got/L
        phi = 1+ot**3*w
        dphi = ot[:, None]**3*dw+3*(ot*ot*w)[:, None]*got
        ddphi = ot[:, None, None]**3*ddw
        ddphi += 3*ot[:, None, None]**2*(got[:, :, None]*dw[:, None, :]+dw[:, :, None]*got[:, None, :])
        ddphi += 6*(ot*w)[:, None, None]*got[:, :, None]*got[:, None, :]-3*(ot*ot*w)[:, None, None]*np.eye(3)
        y = x-center; rho = np.linalg.norm(y, axis=-1); ny = y/rho[:, None]
        nyny = ny[:, :, None]*ny[:, None, :]
        sxn = np.cross(S, ny)
        A = 3/rho[:, None, None]**3*(sxn[:, :, None]*ny[:, None, :]+ny[:, :, None]*sxn[:, None, :])
        A += 1.5/rho[:, None, None]**2*(B[None, :, None]*ny[:, None, :]+ny[:, :, None]*B[None, None, :]
                                     -np.sum(ny*B,axis=-1)[:, None, None]*(np.eye(3)-nyny))
        A += C/r[:, None, None]**3*(3*nn-np.eye(3))
        return dict(h=np.broadcast_to(np.eye(3), (len(x),3,3)),
                    dh=np.zeros((len(x),3,3,3)), ddh=np.zeros((len(x),3,3,3,3)),
                    phi=phi, grad_phi=dphi, hess_phi=ddphi,
                    omega=o, grad_omega=go, hess_omega=np.broadcast_to(-np.eye(3)/L, (len(x),3,3)),
                    K=np.full(len(x), -3.0/L), grad_K=np.zeros_like(x), Ahat=A,
                    raw_scalar=w, raw_scalar_gradient=dw, raw_scalar_hessian=ddw)
    return sample


class BondiChargesTests(unittest.TestCase):
    def test_monopole_dipole_spin_and_nonzero_cmc_constant(self):
        mass, p, S = 1.41, np.array([.09, -.06, .21]), np.array([.162, -.243, .36])
        for C in (0., -64.):
            got = scri_bondi_charges(collar_sample(mass, p, S, C), 12)
            self.assertAlmostEqual(got['energy'], mass, places=12)
            np.testing.assert_allclose(got['momentum'], p, atol=3e-14)
            np.testing.assert_allclose(got['angular_momentum'], S, atol=3e-14)
            self.assertAlmostEqual(got['rest_mass'], np.sqrt(mass*mass-p@p), places=12)
            self.assertLess(got['regularity']['robin_linf'], 2e-13)

    def test_bowen_york_momentum_coefficient_is_not_physical_momentum(self):
        B = np.array([.021, -.035, .017])
        got = scri_bondi_charges(collar_sample(boost=B), 10)
        # A_nn=3 B.n at r=1, so its aspect contribution (0.5/L)*3*B.n gives B/(2*L).
        np.testing.assert_allclose(got['momentum'], B/6.0, atol=2e-15)
        np.testing.assert_allclose(got['angular_momentum'], 0., atol=2e-15)

    def test_displaced_spin_and_orbital_rotation_charge(self):
        D, B, S = np.array([.21, -.09, .13]), np.array([.03, .08, -.04]), np.array([.01, -.02, .035])
        result = [scri_bondi_charges(collar_sample(spin=S, boost=B, center=D), n)
                  for n in (12, 20, 28)]
        np.testing.assert_allclose(result[-1]['angular_momentum'], S+np.cross(D,B), atol=2e-14)
        np.testing.assert_allclose(result[-2]['angular_momentum'], result[-1]['angular_momentum'], atol=2e-14)

    def test_reference_energy_matches_independent_physical_hawking_mass(self):
        ref = SchwarzschildReference()
        energy = scri_bondi_charges(collar_sample(mass=ref.mass), 10)['energy']
        def physical(x):
            r = np.linalg.norm(x, axis=-1); n = x/r[:, None]; f = ref.sample(r)
            psi = f['phi']/np.sqrt(f['omega'])
            g = psi[:, None, None]**4*np.eye(3)
            A = 1.5*f['q'][:, None, None]*(n[:, :, None]*n[:, None, :]-np.eye(3)/3)
            K = psi[:, None, None]**-2*A+g*f['K'][:, None, None]/3
            dlog = (f['dphi']/f['phi']-.5*f['domega']/f['omega'])[:, None]*n
            return dict(gamma=g, K_cov=K, dgamma=4*g[...,None]*dlog[:,None,None,:])
        for r in (.94, .98, .99):
            self.assertLess(abs(coordinate_sphere_hawking_mass(physical,r,12)['hawking_mass']-energy), 3e-8)

    def test_prerequisites_rejected_without_repairing_data(self):
        base = collar_sample()
        for key in ('h','K','omega','phi','grad_phi','hess_phi'):
            def bad(x, key=key):
                data=base(x);data[key]=np.array(data[key],copy=True)+1e-5
                return data
            with self.assertRaisesRegex(ValueError, 'prerequisites failed'):
                scri_bondi_charges(bad, 4)
        with self.assertRaises(ValueError):scri_bondi_charges(base, 4, frame='unknown')

    def test_nonvacuum_regularity_defect_remains_visible(self):
        base=collar_sample()
        def bad_trace(x):
            data=base(x);data['Ahat']+=.001*np.eye(3)
            return data
        got=scri_bondi_charges(bad_trace, 6)
        self.assertAlmostEqual(got['regularity']['Ahat_trace_linf'], .003, places=14)
        self.assertEqual(got['status'],'conditional-fixed-cut-charge-diagnostic')


if __name__ == '__main__':
    unittest.main()
