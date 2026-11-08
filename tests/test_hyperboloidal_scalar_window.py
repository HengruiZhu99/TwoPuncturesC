"""Scalar-only cutoff relocation preserves physical free data and equations."""
import unittest
import numpy as np

from hyperboloidal_binary_solver import add_fixed_fields, operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_evolution_export import conformal_evolution_fields
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData


class ScalarWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = HiSpIDHyperboloidalFreeData(scalar_seed='sum', background_vector='core-zero')
        cls.new = HiSpIDHyperboloidalFreeData(reference=cls.old.reference, library=cls.old.library_path,
            scalar_seed='sum', background_vector='core-zero', scalar_outer_window=(.6, cls.old.reference.r0))
        n = np.array([[.3, .4, .5], [-.4, .3, .2], [.2, -.1, .6]])
        n /= np.linalg.norm(n, axis=-1)[:, None]
        cls.points = np.concatenate((np.array([[0., .03, .01], [.2, .01, .02]]),
            np.array([.44, .51, .59])[:, None]*n, np.array([.603, .617, .635])[:, None]*n,
            np.array([[.7, 0., 0.], [0., 0., 1.]])))

    def test_default_is_exact_legacy_window_and_geometry_is_unchanged(self):
        same = HiSpIDHyperboloidalFreeData(reference=self.old.reference, library=self.old.library_path,
            scalar_seed='sum', background_vector='core-zero', scalar_outer_window=self.old.outer_window)
        old, explicit, new = self.old.sample(self.points), same.sample(self.points), self.new.sample(self.points)
        for key in old:
            np.testing.assert_array_equal(old[key], explicit[key], err_msg=key)
        changed = {'scalar_weight', 'dscalar_weight', 'ddscalar_weight', 'phi0', 'dphi0', 'ddphi0',
                   'psi_seed', 'dpsi_seed', 'ddpsi_seed'}
        for key in old.keys()-changed:
            np.testing.assert_array_equal(old[key], new[key], err_msg=key)
        for a, b in (('scalar_weight', 'outer_weight'), ('dscalar_weight', 'douter_weight'), ('ddscalar_weight', 'ddouter_weight')):
            np.testing.assert_array_equal(old[a], old[b])
        self.assertEqual(self.new.scalar_outer_window, (.6, self.old.reference.r0))

    def test_native_scalar_sum_extended_beyond_metric_support(self):
        points = self.points[:8]
        fields = self.new.sample(points)
        seeds = [self.new.isolated(points, index) for index in range(len(self.new.holes))]
        psi = sum(s['psi_seed'] for s in seeds)-(len(seeds)-1)/np.sqrt(self.new.k)
        dpsi = sum(s['dpsi_seed'] for s in seeds)
        ddpsi = sum(s['ddpsi_seed'] for s in seeds)
        np.testing.assert_allclose(fields['psi_seed'], psi, rtol=3e-15)
        np.testing.assert_allclose(fields['dpsi_seed'], dpsi, rtol=3e-15, atol=2e-13)
        np.testing.assert_allclose(fields['ddpsi_seed'], ddpsi, rtol=3e-15, atol=2e-12)
        inner = np.linalg.norm(points, axis=-1) < .6
        np.testing.assert_array_equal(fields['scalar_weight'][inner], 1.)
        np.testing.assert_array_equal(fields['dscalar_weight'][inner], 0.)
        np.testing.assert_allclose(fields['phi0'][inner], np.sqrt(.42)*psi[inner], rtol=3e-15)
        np.testing.assert_allclose(fields['dphi0'][inner], np.sqrt(.42)*dpsi[inner], rtol=3e-15, atol=2e-13)
        # The new phi baseline is active where h is already exactly flat.
        np.testing.assert_array_equal(fields['outer_weight'][5:8], 0.)
        self.assertTrue(np.all(fields['scalar_weight'][5:8] > 0))
        single = self.new.sample(points[6])
        for key in fields:
            np.testing.assert_array_equal(single[key], fields[key][6], err_msg=key)
        endpoints = self.new.sample(np.array([[self.new.reference.r0, 0., 0.], [0., 0., 1.]]))
        np.testing.assert_array_equal(endpoints['phi0'], 1.)
        np.testing.assert_array_equal(endpoints['dphi0'], 0.)
        np.testing.assert_array_equal(endpoints['ddphi0'], 0.)

    def test_scalar_weight_and_phi_jets_by_cartesian_fd4(self):
        points = self.points[[3, 5, 6, 7]]
        exact = self.new.sample(points)
        errors = []
        for step in (8e-6, 4e-6):
            maximum = 0.
            for axis in range(3):
                d = np.eye(3)[axis]*step
                s = [self.new.sample(points+j*d) for j in (-2, -1, 1, 2)]
                for value, derivative in (('scalar_weight', 'dscalar_weight'), ('dscalar_weight', 'ddscalar_weight'),
                                          ('phi0', 'dphi0'), ('dphi0', 'ddphi0')):
                    finite = (s[0][value]-8*s[1][value]+8*s[2][value]-s[3][value])/(12*step)
                    maximum = max(maximum, np.max(abs(finite-exact[derivative][..., axis])/(1+abs(exact[derivative][..., axis]))))
            errors.append(maximum)
        self.assertLess(errors[-1], 2e-8, errors)

    def test_exact_scalar_correction_shift_preserves_constraints_and_export(self):
        points = self.points[:-1]
        old, new = self.old.sample(points), self.new.sample(points)
        raw = dict(values=np.zeros((len(points), 4)), gradient=np.zeros((len(points), 4, 3)),
                   hessian=np.zeros((len(points), 4, 3, 3)))
        raw['values'][:, 0] = .03
        raw['values'][:, 1:] = .02*points
        raw['gradient'][:, 1:] = .02*np.eye(3)
        shifted = {key: value.copy() for key, value in raw.items()}
        for key, field in (('values', 'phi0'), ('gradient', 'dphi0'), ('hessian', 'ddphi0')):
            shifted[key][:, 0] += old[field]-new[field]
        before, after = add_fixed_fields(raw, old), add_fixed_fields(shifted, new)
        op = CurvedCTTOperator(operator_data(old))
        rold, f_old = op.residual(*before, return_fields=True)
        rnew, f_new = op.residual(*after, return_fields=True)
        np.testing.assert_allclose(rnew, rold, rtol=3e-12, atol=3e-9)
        Hold, Mold = op.physical_constraints(rold, before[0][:, 0])
        Hnew, Mnew = op.physical_constraints(rnew, after[0][:, 0])
        np.testing.assert_allclose(Hnew, Hold, rtol=3e-12, atol=3e-12)
        np.testing.assert_allclose(Mnew, Mold, rtol=3e-12, atol=3e-12)
        exports = []
        for state, fields, free in ((before, f_old, old), (after, f_new, new)):
            exports.append(conformal_evolution_fields(dict(h=free['h'], dh=free['dh'], phi=state[0][:, 0],
                omega=free['omega'], K=free['K'], Ahat=fields['A'])))
        for key in exports[0]:
            np.testing.assert_allclose(exports[0][key], exports[1][key], rtol=3e-13, atol=3e-13, err_msg=key)

    def test_window_must_remain_inside_constant_omega(self):
        for window in ((.6, .7), (.64, .6), (0., .6), (.6, np.nan), (.1, .6)):
            with self.assertRaises(ValueError):
                HiSpIDHyperboloidalFreeData(reference=self.old.reference, library=self.old.library_path, scalar_outer_window=window)


if __name__ == '__main__':
    unittest.main()
