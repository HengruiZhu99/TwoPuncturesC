"""Hawking mass sign, coordinate covariance and nonzero CMC integration C."""
import unittest
import numpy as np

from hyperboloidal_hawking import coordinate_sphere_hawking_mass
from hyperboloidal_reference import SchwarzschildReference


class HawkingMassTests(unittest.TestCase):
    def test_flat_spheres(self):
        def sample(x):
            return dict(gamma=np.broadcast_to(np.eye(3), (len(x), 3, 3)),
                        K_cov=np.zeros((len(x), 3, 3)), dgamma=np.zeros((len(x), 3, 3, 3)))
        for radius in (.1, 1., 20.):
            got = coordinate_sphere_hawking_mass(sample, radius, 8)
            self.assertLess(abs(got['hawking_mass']), 2e-14)
            self.assertAlmostEqual(got['area']/(4*np.pi*radius**2), 1., places=14)

    def test_nonzero_cmc_constant_preserves_schwarzschild_mass(self):
        mass, C = 1/3, -64.
        def sample(x):
            R = np.linalg.norm(x, axis=-1)
            n = x/R[:, None]
            F = 1+R**2+2*(C-mass)/R+C*C/R**4
            dF = 2*R-2*(C-mass)/R**2-4*C*C/R**5
            alpha, dalpha = 1/F-1, -dF/F**2
            nn = n[:, :, None]*n[:, None, :]
            tangent = np.eye(3)-nn
            gamma = np.eye(3)+alpha[:, None, None]*nn
            dgamma = dalpha[:, None, None, None]*nn[..., None]*n[:, None, None, :]
            dgamma += (alpha/R)[:, None, None, None]*(tangent[:, :, None, :]*n[:, None, :, None]+n[:, :, None, None]*tangent[:, None, :, :])
            Kr, Kt = -1+2*C/R**3, -1-C/R**3
            Kcov = Kt[:, None, None]*tangent+(Kr/F)[:, None, None]*nn
            return dict(gamma=gamma, K_cov=Kcov, dgamma=dgamma)
        # Areal Cartesian metric condition number grows as R^2; keep this
        # tensor-identity check below that cancellation regime. The separate
        # conformally flat production-coordinate test reaches r=.99 (R~100).
        for radius in (10., 20., 30.):
            got = coordinate_sphere_hawking_mass(sample, radius, 12)
            self.assertLess(abs(got['hawking_mass']-mass), 3e-8, got)

    def test_current_hyperboloidal_reference_across_core_transition_cmc(self):
        ref = SchwarzschildReference()
        def sample(x):
            r = np.linalg.norm(x, axis=-1)
            n = x/r[:, None]
            f = ref.sample(r)
            psi = f['phi']/np.sqrt(f['omega'])
            gamma = psi[:, None, None]**4*np.eye(3)
            Ahat = 1.5*f['q'][:, None, None]*(n[:, :, None]*n[:, None, :]-np.eye(3)/3)
            Kcov = psi[:, None, None]**-2*Ahat+gamma*f['K'][:, None, None]/3
            dlogpsi = (f['dphi']/f['phi']-.5*f['domega']/f['omega'])[:, None]*n
            dgamma = 4*gamma[..., None]*dlogpsi[:, None, None, :]
            return dict(gamma=gamma, K_cov=Kcov, dgamma=dgamma)
        for radius in (.3, .7, .9, .94, .97, .99):
            got = coordinate_sphere_hawking_mass(sample, radius, 12)
            self.assertLess(abs(got['hawking_mass']-ref.mass), 3e-8, got)

    def test_nonspherical_surface_in_flat_space_is_not_assumed_round(self):
        # Linear coordinate stretching turns a coordinate sphere into a
        # physical ellipsoid; its time-symmetric Hawking mass is negative.
        metric = np.diag([1., 1.44, .81])
        def sample(x):
            return dict(gamma=np.broadcast_to(metric, (len(x), 3, 3)),
                        K_cov=np.zeros((len(x), 3, 3)), dgamma=np.zeros((len(x), 3, 3, 3)))
        values = [coordinate_sphere_hawking_mass(sample, .8, order) for order in (12, 24, 36)]
        self.assertLess(values[-1]['hawking_mass'], -.005)
        self.assertLess(abs(values[1]['hawking_mass']-values[2]['hawking_mass']), 1e-11)
        self.assertGreater(values[-1]['theta_out_max']-values[-1]['theta_out_min'], .1)


if __name__ == '__main__':
    unittest.main()
