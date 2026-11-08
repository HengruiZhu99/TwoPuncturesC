"""Continuation must account for basis and analytic-split changes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from hyperboloidal_binary_solver import build_binary_problem, outer_chart_jets
from run_binary import transfer_guess


class BinaryTransferTests(unittest.TestCase):
    def test_focus_factor_and_analytic_splits_preserve_nodal_total_fields(self):
        configuration = dict(core=dict(radial_points=10, polar_points=12, mmax=2,
            transverse_radius=.5, radial_stretch=.2, polar_stretch=2.),
            shell=dict(radial_points=6, lmax=2),
            free_data=dict(background_vector='core-zero'))
        old = build_binary_problem(configuration)
        rng = np.random.default_rng(142)
        c, s = old.unpack(old.initial_guess())
        c += .001*rng.normal(size=c.shape)
        new_configuration = copy.deepcopy(configuration)
        new_configuration['core']['focus_order'] = 1
        new_configuration['core']['constrained_low_modes'] = True
        new_configuration['free_data']['scalar_seed'] = 'sum'
        new_configuration['free_data']['scalar_outer_window'] = [.60, .6402906611935943]
        new_configuration['free_data']['log_window'] = [.04, .12]
        new_configuration['free_data']['log_scale'] = .005
        new = build_binary_problem(new_configuration)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'old.npz'
            np.savez(archive, core_coefficients=c, shell_coefficients=s,
                     configuration=json.dumps(configuration))
            nc, ns = new.unpack(transfer_guess(new, archive))
        old_values, new_values = old.core.evaluate(c), new.core.evaluate(nc)
        old_values[:, 0] += old.cf['phi0']
        new_values[:, 0] += new.cf['phi0']
        old_values[:, 1:] += old.cf['W0']
        new_values[:, 1:] += new.cf['W0']
        np.testing.assert_allclose(new_values, old_values, rtol=2e-13, atol=2e-11)
        old_shell = outer_chart_jets(old.shell.field_jets(s), old.sf, old.outer_mask)[0]
        new_shell = outer_chart_jets(new.shell.field_jets(ns), new.sf, new.outer_mask)[0]
        project = lambda v: new.exterior.project(v.reshape(new.exterior.nr, new.exterior.na, 4))
        np.testing.assert_allclose(project(new_shell), project(old_shell), rtol=0, atol=2e-13)
        # The test exercised an actual nonzero scalar-split correction.
        self.assertGreater(np.max(abs(new.cf['phi0']-old.cf['phi0'])), .01)
        self.assertGreater(np.max(abs(new.cf['W0']-old.cf['W0'])), 1.)


if __name__ == '__main__':
    unittest.main()
