"""Composite sampler regression checks, without accepting a nonlinear solve."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import build_binary_problem
from hyperboloidal_curved_verify import cartesian_adm_constraints


class BinarySamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(core=dict(radial_points=6, polar_points=8, mmax=2),
                          shell=dict(radial_points=8, lmax=3))
        cls.problem = build_binary_problem(cls.config)

    def test_explicit_patch_keeps_overlap_mismatch_visible(self):
        p = self.problem
        c, s = np.zeros(p.core_shape), np.zeros(p.shell_shape)
        c[:, :, 0, 0] = .02
        sampler = BinaryCTTSampler(p, p.pack(c, s))
        points = np.array([[.44, .02, .01], [.43, -.03, .02]])
        core, shell = (sampler.conformal(points, patch=patch) for patch in ('core', 'shell'))
        np.testing.assert_allclose(core['phi']-shell['phi'], .02, atol=3e-15)
        np.testing.assert_allclose(core['grad_phi'], shell['grad_phi'], atol=4e-13)
        np.testing.assert_allclose(sampler.conformal(points)['phi'], core['phi'], atol=1e-15)
        self.assertTrue(np.all(np.linalg.eigvalsh(sampler.physical(points)['gamma']) > 0))

    def test_exact_scri_and_nonspherical_outer_chart(self):
        p = self.problem
        c = np.zeros(p.core_shape)
        xyz = p.exterior.xyz
        values = np.zeros(xyz.shape[:-1]+(4,))
        values[..., 0] = .2+.03*xyz[..., 0]-.02*xyz[..., 1]*xyz[..., 2]
        sampler = BinaryCTTSampler(p, p.pack(c, p.exterior.project(values)))
        points = np.array([[.3, -.4, np.sqrt(.985**2-.25)], [0., 0., 1.]])
        data = sampler.conformal(points)
        o = (1-np.sum(points*points, axis=-1))/2
        w = .2+.03*points[:, 0]-.02*points[:, 1]*points[:, 2]
        dw = np.stack((np.full(len(points), .03), -.02*points[:, 2], -.02*points[:, 1]), axis=-1)
        np.testing.assert_allclose(data['phi'], 1+o**3*w, atol=2e-15)
        np.testing.assert_allclose(data['grad_phi'], o[:, None]**3*dw-3*(o**2*w)[:, None]*points, atol=3e-13)
        self.assertTrue(all(np.all(np.isfinite(v)) for v in data.values()))
        with self.assertRaises(ValueError):
            sampler.physical(points)

    def test_archive_reconstruction_preserves_fields(self):
        p = self.problem
        initial = p.initial_guess()
        c, s = p.unpack(initial)
        points = np.array([[.11, .03, .02], [.51, .02, -.03], [.97, 0., 0.], [0., 1., 0.]])
        original = BinaryCTTSampler(p, initial).conformal(points)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'state.npz'
            np.savez_compressed(path, core_coefficients=c, shell_coefficients=s,
                                configuration=json.dumps(self.config))
            restored = BinaryCTTSampler.from_archive(path).conformal(points)
        for name in original:
            np.testing.assert_allclose(restored[name], original[name], atol=0., rtol=0., err_msg=name)

    def test_chart_selection_tracks_interpolation_side_at_join(self):
        p = self.problem
        c, s = np.zeros(p.core_shape), np.zeros(p.shell_shape)
        # Use intentionally unequal chart coordinates to expose any mistaken
        # interpretation of a left-domain u as an outer-domain w.
        s[:, 0, 0] = .02*np.sqrt(4*np.pi)
        s[p.exterior.domains[-1], 0, 0] = .3*np.sqrt(4*np.pi)
        sampler = BinaryCTTSampler(p, p.pack(c, s))
        join = p.exterior.radial_bounds[-2]
        radii = np.array([np.nextafter(join, 0.), join, np.nextafter(join, 1.)])
        points = np.zeros((3, 3)); points[:, 0] = radii
        values = sampler.conformal(points)['phi']
        expected = 1+((1-radii*radii)/2)**3*.3
        expected[0] = 1.02
        np.testing.assert_allclose(values, expected, atol=3e-15)

    def test_locally_scaled_observer_agrees_with_separate_calls(self):
        points = np.array([[.21, -.31, .27], [-.14, .23, .42]])
        def sample(x):
            g = np.exp(.4*np.sum(x*x, axis=-1))[..., None, None]*np.eye(3)
            return dict(gamma=g, K_cov=.1*g)
        steps = np.array([.002, .003])
        batch = cartesian_adm_constraints(sample, points, steps)
        for index, point in enumerate(points):
            single = cartesian_adm_constraints(sample, point, steps[index])
            np.testing.assert_allclose(batch['H'][index], single['H'], atol=0., rtol=0.)
            np.testing.assert_allclose(batch['M'][index], single['M'], atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
