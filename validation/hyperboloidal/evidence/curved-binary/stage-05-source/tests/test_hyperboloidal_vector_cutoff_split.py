"""Optional log-window split preserves free data and total fields exactly."""
import unittest
import numpy as np

from hyperboloidal_binary_solver import add_fixed_fields, operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData
from hyperboloidal_puncture_log import puncture_log_jets


class VectorCutoffSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = HiSpIDHyperboloidalFreeData(background_vector='core-zero', scalar_seed='sum')
        cls.wide = HiSpIDHyperboloidalFreeData(reference=cls.old.reference, library=cls.old.library_path,
            background_vector='core-zero', scalar_seed='sum', log_window=(.04, .12), log_scale=.005)
        n = np.array([.3, .4, .5]); n /= np.linalg.norm(n)
        cls.points = np.concatenate([p['center']+np.array([.003, .009, .02, .075, .13])[:, None]*n
                                     for p in cls.old.punctures]+[np.array([[.85, 0., 0.], [0., 0., 1.]])])

    def test_legacy_defaults_and_all_other_free_fields_bitwise_unchanged(self):
        old, wide = self.old.sample(self.points), self.wide.sample(self.points)
        legacy = puncture_log_jets(self.points, self.old.punctures)
        for oldkey, key in (('Wlog', 'W0'), ('dWlog', 'dW0'), ('ddWlog', 'ddW0')):
            np.testing.assert_array_equal(old[oldkey], legacy[key])
        changed = {'W0', 'dW0', 'ddW0', 'Wlog', 'dWlog', 'ddWlog'}
        for key in old.keys()-changed:
            np.testing.assert_array_equal(old[key], wide[key], err_msg=key)
        for key in changed:
            np.testing.assert_array_equal(old[key][[0, 5, 10, 11]], wide[key][[0, 5, 10, 11]], err_msg=key)
        self.assertEqual(self.wide.vector_log_metadata['log_scale'], .005)

    def test_exact_correction_shift_preserves_total_ctt_equations(self):
        points = self.points[:-2]
        old, wide = self.old.sample(points), self.wide.sample(points)
        raw = dict(values=np.zeros((len(points), 4)), gradient=np.zeros((len(points), 4, 3)),
                   hessian=np.zeros((len(points), 4, 3, 3)))
        raw['values'][:, 0] = .03
        raw['values'][:, 1:] = .02*points
        raw['gradient'][:, 1:] = .02*np.eye(3)
        shifted = {key: np.array(value, copy=True) for key, value in raw.items()}
        for key, field in (('values', 'W0'), ('gradient', 'dW0'), ('hessian', 'ddW0')):
            shifted[key][:, 1:] += old[field]-wide[field]
        before, after = add_fixed_fields(raw, old), add_fixed_fields(shifted, wide)
        op = CurvedCTTOperator(operator_data(old))
        Rold, Rnew = op.residual(*before), op.residual(*after)
        np.testing.assert_allclose(Rnew, Rold, rtol=2e-12, atol=2e-8)
        Hold, Mold = op.physical_constraints(Rold, before[0][:, 0])
        Hnew, Mnew = op.physical_constraints(Rnew, after[0][:, 0])
        np.testing.assert_allclose(Hnew, Hold, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(Mnew, Mold, rtol=2e-12, atol=2e-12)

    def test_wide_cutoff_keeps_analytic_jets(self):
        x = self.points[[3, 8]]
        fields = self.wide.sample(x)
        step = 2e-6
        for axis in range(3):
            direction = np.eye(3)[axis]*step
            samples = [self.wide.sample(x+j*direction) for j in (-2, -1, 1, 2)]
            for key, derivative in (('Wlog', 'dWlog'), ('dWlog', 'ddWlog')):
                finite = (samples[0][key]-8*samples[1][key]+8*samples[2][key]-samples[3][key])/(12*step)
                np.testing.assert_allclose(finite, fields[derivative][..., axis], rtol=2e-8, atol=2e-7)

    def test_invalid_or_boundary_touching_support_rejected(self):
        for kwargs in (dict(log_window=(.1, .9)), dict(log_window=(.04, .02)),
                       dict(log_window=(0., .12)), dict(log_window=(.04, np.nan)), dict(log_scale=0.)):
            with self.assertRaises(ValueError):
                HiSpIDHyperboloidalFreeData(reference=self.old.reference, library=self.old.library_path, **kwargs)


if __name__ == '__main__':
    unittest.main()
