"""Parameter controls preserve slicing and use the general damped secant."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from hyperboloidal_parameter_control import (binary_seed_data, aligned_parameters,
    aligned_configuration, SafeguardedBroyden, horizon_control_residual)
from hyperboloidal_hispid import equal_aligned_quasicircular
from hyperboloidal_binary_solver import build_binary_problem
from run_binary import parameter_guess, transfer_guess


class ParameterControlTests(unittest.TestCase):
    def test_legacy_seed_configuration_is_exact(self):
        config = dict(binary=dict(total_mass=1/3, separation_over_mass=12., chi=.7))
        old_holes, old_orbit = equal_aligned_quasicircular(**config['binary'])
        holes, momenta, orbit = binary_seed_data(config)
        self.assertEqual(holes, old_holes)
        self.assertEqual(orbit, old_orbit)
        np.testing.assert_array_equal(momenta[0], [orbit['radial_momentum'],orbit['tangential_momentum'],0])
        np.testing.assert_array_equal(momenta[1], -momenta[0])

    def test_seed_control_preserves_positions_momenta_and_layer(self):
        config = dict(core=dict(radial_points=6,polar_points=8,mmax=1),
                      shell=dict(radial_points=6,lmax=1),
                      free_data=dict(companion_profile='rational4'))
        p = build_binary_problem(config)
        controlled = aligned_configuration(config, [1.04,.97,.67,.73])
        q = build_binary_problem(controlled)
        self.assertNotEqual(p.free_data.holes,q.free_data.holes)
        np.testing.assert_array_equal(p.core.xyz,q.core.xyz)
        np.testing.assert_array_equal(p.exterior.xyz,q.exterior.xyz)
        np.testing.assert_array_equal(p.free_data.orbital_momenta,q.free_data.orbital_momenta)
        np.testing.assert_array_equal([h.center for h in p.free_data.holes],
                                      [h.center for h in q.free_data.holes])
        for key in ('omega','domega','ddomega','K','dK'):
            np.testing.assert_array_equal(p.cf[key],q.cf[key])
            np.testing.assert_array_equal(p.sf[key],q.sf[key])
        np.testing.assert_allclose(aligned_parameters(controlled),[1.04,.97,.67,.73],atol=1e-15)

    def test_non_aligned_and_invalid_inputs_are_not_silently_projected(self):
        with self.assertRaisesRegex(ValueError,'subextremal'):
            aligned_configuration({}, [1,1,1.01,.7])
        with self.assertRaisesRegex(ValueError,'unknown'):
            binary_seed_data(dict(seed_parameters=dict(center=[1,0,0])))
        cfg=dict(seed_parameters=dict(dimensionless_spins=[[.1,0,.7],[0,0,.7]]))
        with self.assertRaisesRegex(ValueError,'aligned'):
            aligned_parameters(cfg)

    def test_new_free_data_requires_explicit_parameter_warm_start(self):
        cfg=dict(core=dict(radial_points=6,polar_points=8,mmax=1),
                 shell=dict(radial_points=6,lmax=1))
        old=build_binary_problem(cfg)
        cfg['shell']['radial_bounds']=old.exterior.radial_bounds.tolist()
        changed=aligned_configuration(cfg,[1.02,.99,.69,.71])
        new=build_binary_problem(changed)
        c,s=old.unpack(old.initial_guess())
        with tempfile.TemporaryDirectory() as d:
            archive=Path(d)/'guess.npz'
            np.savez(archive,core_coefficients=c,shell_coefficients=s,configuration=json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'physical binary free data'):
                transfer_guess(new,archive)
            nc,ns=new.unpack(parameter_guess(new,archive,changed))
            np.testing.assert_array_equal(c,nc);np.testing.assert_array_equal(s,ns)
            forbidden=copy.deepcopy(changed);forbidden['free_data']=dict(companion_profile='rational4')
            with self.assertRaisesRegex(ValueError,'only seed_parameters'):
                parameter_guess(new,archive,forbidden)

    def test_damped_broyden_satisfies_full_secant_and_keeps_cross_terms(self):
        matrix=np.array([[2.,.7],[-.3,1.5]])
        fun=lambda x:matrix@x+np.array([.04*x[1]**2,.03*x[0]**2])
        x=np.array([.8,-.6]);control=SafeguardedBroyden(x,fun(x),np.eye(2),[-2,-2],[2,2],trust_radius=.08)
        proposal=control.propose()
        self.assertLess(proposal['fraction'],1)
        np.testing.assert_allclose(control.propose(.5)['step'],.5*proposal['step'],atol=1e-16)
        old_f=control.f.copy();old_J=control.J.copy()
        new_x=proposal['parameters'];new_f=fun(new_x);step=new_x-x
        self.assertTrue(control.accept(new_x,new_f))
        np.testing.assert_allclose(control.J@step,new_f-old_f,atol=2e-16)
        simplified=old_J+np.outer(new_f,step)/(step@step)
        self.assertGreater(np.linalg.norm(simplified@step-(new_f-old_f)),.1)
        self.assertGreater(abs(control.J[0,1]),.01)
        for _ in range(60):
            if np.max(abs(control.f))<1e-10:break
            proposal=control.propose()
            self.assertTrue(control.accept(proposal['parameters'],fun(proposal['parameters'])))
        self.assertLess(np.max(abs(control.f)),1e-10)

    def test_invalid_or_worse_measurement_cannot_update_controller(self):
        c=SafeguardedBroyden([.5,.5],[1,1],np.eye(2),[0,0],[1,1])
        before=c.record()
        self.assertFalse(c.accept([.4,.4],[2,2]))
        self.assertEqual(before,c.record())
        with self.assertRaisesRegex(ValueError,'finite'):
            c.accept([.4,.4],[np.nan,0])
        self.assertEqual(before,c.record())
        p=c.propose()
        self.assertTrue(np.all(p['parameters']>0))

    def test_rank_deficiency_is_not_hidden_by_pseudoinverse(self):
        c=SafeguardedBroyden([.5,.5],[1,1],[[1,1],[2,2]],[0,0],[1,1])
        with self.assertRaisesRegex(ValueError,'rank deficient'):
            c.propose()

    def test_two_horizon_gate_retains_independent_errors_and_spin_sign(self):
        report=dict(horizons=[dict(hole_index=i,found=True,complete_surface=True,status='found',
            mass=m,spin=[0,0,s*m*m],expansion_rms=1e-10)
            for i,m,s in [(0,1/6*1.01,.71),(1,1/6*.99,.69)]])
        f,measurements=horizon_control_residual(report)
        np.testing.assert_allclose(f,[.01,-.01,.01,-.01],atol=2e-16)
        bad=copy.deepcopy(report);bad['horizons']=bad['horizons'][:1]
        with self.assertRaisesRegex(ValueError,'two independently'):
            horizon_control_residual(bad)
        bad=copy.deepcopy(report);bad['horizons'][1]['found']=False
        with self.assertRaisesRegex(ValueError,'unconverged'):
            horizon_control_residual(bad)
        bad=copy.deepcopy(report);bad['horizons'][1]['spin'][0]=.01
        with self.assertRaisesRegex(ValueError,'transverse'):
            horizon_control_residual(bad)


if __name__=='__main__':unittest.main(verbosity=2)
