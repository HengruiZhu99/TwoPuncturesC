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
    def test_componentwise_basis_transfer_preserves_each_nodal_field(self):
        config = dict(core=dict(radial_points=10, polar_points=12, mmax=2,
            focus_order=1), shell=dict(radial_points=6, lmax=2))
        vector_config = copy.deepcopy(config)
        vector_config['core'].update(constrained_low_modes=True, low_mode_fields='vector')
        target = build_binary_problem(vector_config)
        for all_fields in (False, True):
            previous_config = copy.deepcopy(config)
            previous_config['core']['constrained_low_modes'] = all_fields
            previous = build_binary_problem(previous_config)
            rng = np.random.default_rng(993)
            c = .001*rng.normal(size=previous.core_shape)
            s = .001*rng.normal(size=previous.shell_shape)
            with tempfile.TemporaryDirectory() as directory:
                archive = Path(directory)/'previous.npz'
                np.savez(archive, core_coefficients=c, shell_coefficients=s,
                         configuration=json.dumps(previous_config))
                nc, ns = target.unpack(transfer_guess(target, archive))
                np.testing.assert_allclose(target.core.evaluate(nc), previous.core.evaluate(c),
                                           rtol=2e-13, atol=2e-13)
                if not all_fields:
                    np.testing.assert_allclose(nc[...,0], c[...,0], rtol=2e-13, atol=2e-15)
                np.savez(archive, core_coefficients=nc, shell_coefficients=ns,
                         configuration=json.dumps(vector_config))
                rc, rs = previous.unpack(transfer_guess(previous, archive))
            np.testing.assert_allclose(rc, c, rtol=3e-13, atol=3e-15)
            np.testing.assert_allclose(rs, s, rtol=3e-13, atol=3e-15)

    def test_changed_companion_free_metric_rejects_split_continuation(self):
        configuration = dict(core=dict(radial_points=6, polar_points=8, mmax=1),
            shell=dict(radial_points=6, lmax=1),
            free_data=dict(background_vector='core-zero', scalar_seed='sum'))
        old = build_binary_problem(configuration)
        c, s = old.unpack(old.initial_guess())
        changed = copy.deepcopy(configuration)
        changed['free_data']['companion_profile'] = 'rational4'
        new = build_binary_problem(changed)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'old.npz'
            np.savez(archive, core_coefficients=c, shell_coefficients=s,
                     configuration=json.dumps(configuration))
            with self.assertRaisesRegex(ValueError, 'physical binary free data'):
                transfer_guess(new, archive)

    def test_core_only_global_split_preserves_shell_and_core_total_fields(self):
        configuration = dict(core=dict(radial_points=10, polar_points=12, mmax=2,
            transverse_radius=.5, radial_stretch=.2, polar_stretch=2., focus_order=1),
            shell=dict(radial_points=6, lmax=2),
            free_data=dict(background_vector='core-zero', scalar_seed='sum',
                           scalar_outer_window=[.60, .6402906611935943]))
        old = build_binary_problem(configuration)
        c, s = old.unpack(old.initial_guess())
        new_configuration = copy.deepcopy(configuration)
        new_configuration['core_log_profile'] = 'global'
        new = build_binary_problem(new_configuration)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'old.npz'
            np.savez(archive, core_coefficients=c, shell_coefficients=s,
                     configuration=json.dumps(configuration))
            nc, ns = new.unpack(transfer_guess(new, archive))
        np.testing.assert_allclose(ns, s, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(new.sf['W0'], old.sf['W0'])
        self.assertGreater(np.max(abs(new.cf['W0']-old.cf['W0'])), 1.)
        for array in (new._core_split_offset, new._shell_split_offset):
            self.assertGreater(np.max(abs(array)), .1)
        before = old.core.evaluate(c)[:, 1:]+old.cf['W0']
        after = new.core.evaluate(nc)[:, 1:]+new.cf['W0']
        np.testing.assert_allclose(new.core.project(after), new.core.project(before),
                                   rtol=2e-13, atol=2e-12)

    def test_global_log_profile_change_alone_preserves_total_nodal_vector(self):
        configuration = dict(core=dict(radial_points=10, polar_points=12, mmax=2,
            transverse_radius=.5, radial_stretch=.2, polar_stretch=2., focus_order=1),
            shell=dict(radial_points=6, lmax=2),
            free_data=dict(background_vector='core-zero', scalar_seed='sum',
                           scalar_outer_window=[.60, .6402906611935943]))
        old = build_binary_problem(configuration)
        c, s = old.unpack(old.initial_guess())
        new_configuration = copy.deepcopy(configuration)
        new_configuration['free_data']['log_profile'] = 'global'
        new = build_binary_problem(new_configuration)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'old.npz'
            np.savez(archive, core_coefficients=c, shell_coefficients=s,
                     configuration=json.dumps(configuration))
            nc, ns = new.unpack(transfer_guess(new, archive))
        self.assertGreater(np.max(abs(new.cf['W0']-old.cf['W0'])), 1.)
        # The analytic split need not fit the retained angular subspace;
        # compare the same retained physical Fourier rows, not a pointwise
        # equality that would hide truncation of newly prescribed modes.
        old_total = old.core.evaluate(c)[:, 1:]+old.cf['W0']
        new_total = new.core.evaluate(nc)[:, 1:]+new.cf['W0']
        np.testing.assert_allclose(new.core.project(new_total), new.core.project(old_total),
                                   rtol=2e-13, atol=2e-12)
        old_shell = old.shell.field_jets(s)['values'][:, 1:]+old.sf['W0']
        new_shell = new.shell.field_jets(ns)['values'][:, 1:]+new.sf['W0']
        project = lambda v: new.exterior.project(v.reshape(new.exterior.nr, new.exterior.na, 3))
        np.testing.assert_allclose(project(new_shell), project(old_shell), rtol=0, atol=2e-12)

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
