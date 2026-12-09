"""Native curved seed, cutoff, and Cartesian-jet tests; no binary evolution."""
import unittest
import numpy as np

from hyperboloidal_hispid import (HiSpIDHyperboloidalFreeData, KerrHole,
                                  equal_aligned_quasicircular)


class HiSpIDBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = HiSpIDHyperboloidalFreeData(orbital_source='native-boost')

    def test_pn_parameters_and_affine_punctures(self):
        holes, orbit = equal_aligned_quasicircular()
        self.assertAlmostEqual(orbit['tangential_momentum'], 3.0*.027298887251169655, places=15)
        self.assertAlmostEqual(orbit['radial_momentum'], -3.0*.000154320987654321, places=15)
        self.assertIsNone(orbit['eccentricity'])
        for hole in holes:
            v = np.array(hole.velocity)
            p = hole.mass*v/np.sqrt(1-v@v)
            self.assertAlmostEqual(abs(p[1]), orbit['tangential_momentum'], places=15)
        puncture = self.data.punctures[0]
        n = np.array([.3, .4, .5]); n /= np.linalg.norm(n)
        radii = np.array([1e-5, 1e-6, 1e-7])
        x = puncture['center']+radii[:, None]*n
        psi = self.data.isolated(x)['psi_seed']
        leading = puncture['psi_coefficient']/(radii*np.linalg.norm(puncture['boost_matrix']@n))
        error = abs(psi/leading-1)
        self.assertLess(error[-1], 3e-5)
        self.assertLess(error[-1], error[0]/90)

    def test_exact_inner_seed_and_flat_outer_collar(self):
        center = self.data.punctures[0]['center']
        x = center+np.array([[.008, .003, .001], [.002, -.004, .006]])
        fields, seed = self.data.sample(x), self.data.isolated(x)
        for key in ('h', 'dh', 'ddh', 'M_cov', 'dM_cov', 'K_seed', 'dK_seed'):
            np.testing.assert_allclose(fields[key], seed[key], rtol=2e-14, atol=2e-12)
        np.testing.assert_allclose(fields['phi0'], np.sqrt(.14)*seed['psi_seed'], rtol=2e-15)
        exterior = self.data.sample(np.array([[.6, 0, 0], [.8, 0, 0], [0, 0, 1.]]))
        np.testing.assert_array_equal(exterior['h'], np.broadcast_to(np.eye(3), (3, 3, 3)))
        for key in ('dh', 'ddh', 'Gamma', 'dGamma', 'R', 'M_cov', 'dM_cov',
                    'M_up', 'divM', 'dphi0', 'ddphi0'):
            self.assertEqual(np.max(abs(exterior[key])), 0., key)
        np.testing.assert_array_equal(exterior['phi0'], np.ones(3))
        self.assertEqual(exterior['K'][-1], -1.)
        self.assertEqual(exterior['omega'][-1], 0.)

    def test_cartesian_derivative_parity(self):
        center = self.data.punctures[0]['center']
        # Inner-companion and exterior window transitions must participate in
        # all derivatives; neither transition is a vacuum seed by itself.
        points = np.array([center+[.02,.012,.004], [.51,.02,.01], [.12,.15,.08]])
        data = self.data.sample(points)
        eps = 2e-6
        for axis in range(3):
            direction = np.eye(3)[axis]*eps
            a,b,c,d = [self.data.sample(points+j*direction) for j in (-2,-1,1,2)]
            for name, derivative in [('h', 'dh'), ('K', 'dK'), ('M_cov', 'dM_cov'),
                                     ('M_up', 'dM_up'), ('phi0', 'dphi0')]:
                finite = (a[name]-8*b[name]+8*c[name]-d[name])/(12*eps)
                exact = data[derivative][...,axis]
                error = np.max(abs(finite-exact)/(1+abs(exact)))
                self.assertLess(error, 2e-7, (name, axis, error))
            for name, derivative in [('dh', 'ddh'), ('dphi0', 'ddphi0')]:
                finite = (a[name]-8*b[name]+8*c[name]-d[name])/(12*eps)
                exact = data[derivative][...,axis]
                self.assertLess(np.max(abs(finite-exact)/(1+abs(exact))), 2e-7, (name, axis))
        np.testing.assert_allclose(np.einsum('...ij,...ij->...', data['hinv'], data['M_cov']),
                                   0., atol=3e-10)
        reconstructed_div = np.einsum('...ijj->...i', data['dM_up'])
        reconstructed_div += np.einsum('...ijk,...kj->...i', data['Gamma'], data['M_up'])
        reconstructed_div += np.einsum('...jjk,...ik->...i', data['Gamma'], data['M_up'])
        np.testing.assert_allclose(data['divM'], reconstructed_div, rtol=2e-12, atol=1e-8)

    def test_boosted_rotated_seed_vacuum_constraints(self):
        mass = 1/6
        spin = np.array([.2, -.3, .6]); spin *= .7*mass**2/np.linalg.norm(spin)
        hole = KerrHole(mass, (1., -.2, .3), tuple(spin), (.13, -.08, .05))
        geometry = HiSpIDHyperboloidalFreeData((hole,), reference=self.data.reference,
                                             library=self.data.library_path)
        center = self.data.k*np.array(hole.center)
        points = center+np.array([[.009,.004,-.003], [.02,.03,.04], [.08,.02,-.06]])
        f = geometry.isolated(points)
        psi = f['psi_seed']
        cov_hessian = f['ddpsi_seed']-np.einsum('...kij,...k->...ij', f['Gamma'], f['dpsi_seed'])
        lap = np.einsum('...ij,...ij->...', f['hinv'], cov_hessian)
        A2 = np.einsum('...ij,...ij->...', f['M_cov'], f['M_up'])
        H = (f['R']-8*lap/psi)/psi**4+2*f['K_seed']**2/3-A2/psi**12
        M = f['divM']-(2/3)*psi[:,None]**6*np.einsum('...ij,...j->...i', f['hinv'], f['dK_seed'])
        physical_M_norm = np.sqrt(np.einsum('...ij,...i,...j->...', f['h'], M, M))/psi**8
        self.assertLess(np.max(abs(H)), 2e-10)
        self.assertLess(np.max(physical_M_norm), 2e-11)
        # No unphysical inner source suppression or flattened metric.
        self.assertGreater(np.max(abs(f['h']-np.eye(3))), .05)
        self.assertGreater(np.max(abs(f['K_seed'])), 1e-4)

    def test_default_binary_by_and_log_extraction(self):
        binary=HiSpIDHyperboloidalFreeData(reference=self.data.reference,
                                         library=self.data.library_path)
        self.assertEqual(binary.orbital_source,'by-curved')
        self.assertTrue(all(np.linalg.norm(h.velocity)==0 for h in binary.holes))
        center=binary.punctures[0]['center']
        points=np.array([center+[.006,.002,.001],center+[.025,.01,.003],[.51,.02,.01]])
        f=binary.sample(points)
        np.testing.assert_array_equal(f['K'],0.)
        self.assertGreater(np.linalg.norm(f['W0'][0]),.1)
        np.testing.assert_array_equal(f['W0'][1:],0.)
        np.testing.assert_allclose(np.einsum('...ij,...ij->...',f['h'],f['M_up']),0.,atol=5e-9)
        eps=2e-7
        for axis in range(3):
            direction=np.eye(3)[axis]*eps
            a,b,c,d=[binary.sample(points+j*direction) for j in (-2,-1,1,2)]
            for key,derivative in [('M_up','dM_up'),('W0','dW0'),('dW0','ddW0')]:
                fd=(a[key]-8*b[key]+8*c[key]-d[key])/(12*eps)
                exact=f[derivative][...,axis]
                self.assertLess(np.max(abs(fd-exact)/(1+abs(exact))),2e-6,(key,axis))

    def test_unit_surface_radius_roundoff_only(self):
        point=np.array([[1+5e-15,0.,0.]])
        saved=point.copy()
        f=self.data.sample(point)
        np.testing.assert_array_equal(point,saved)
        self.assertEqual(f['omega'][0],0.)
        self.assertEqual(f['K'][0],-1.)
        self.assertEqual(f['phi0'][0],1.)
        with self.assertRaisesRegex(ValueError,'outside'):
            self.data.sample(np.array([[1+3e-14,0.,0.]]))

    def test_explicit_core_zero_vector_boundary_choice(self):
        free=HiSpIDHyperboloidalFreeData(reference=self.data.reference,
            library=self.data.library_path,background_vector='core-zero')
        points=np.array([[.21,.006,.008],[.6,0.,0.],[.85,0.,0.],[0.,0.,1.]])
        fields=free.sample(points)
        for key in ('Wbg','dWbg','ddWbg'):
            np.testing.assert_array_equal(fields[key][:2],0.)
        for total,bg,log in [('W0','Wbg','Wlog'),('dW0','dWbg','dWlog'),('ddW0','ddWbg','ddWlog')]:
            np.testing.assert_array_equal(fields[total],fields[bg]+fields[log])
        C=free.vector_background_metadata['core_dilation']
        np.testing.assert_array_equal(fields['W0'][-1],-C*points[-1])
        np.testing.assert_array_equal(fields['dW0'][-1],-C*np.eye(3))
        np.testing.assert_array_equal(fields['ddW0'][-1],0.)
        # The boundary CKV does not introduce a physical tracefree tensor.
        dW=fields['dW0'][-1]
        L=dW+dW.T-(2/3)*np.trace(dW)*np.eye(3)
        np.testing.assert_allclose(L,0.,atol=1e-12)
        self.assertEqual(free.vector_background_metadata['total_outer_boundary'],'W=-v_core*x')
        self.assertEqual(self.data.background_vector,'none')


if __name__ == '__main__':
    unittest.main(verbosity=2)
