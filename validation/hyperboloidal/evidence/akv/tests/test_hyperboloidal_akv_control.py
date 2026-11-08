"""AKV scalar, mass, orientation and fixed-unit control contracts."""
import copy
import unittest
import numpy as np

from hyperboloidal_parameter_control import (
    akv_horizon_control_residual, fixed_reporting_units)


def measured_report(masses=(1/6,1/6), spins=(.7,.7), tilt=0.):
    holes=[]
    for i,(mass,chi) in enumerate(zip(masses,spins)):
        area=8*np.pi*mass**2*(1+np.sqrt(1-chi**2));spin=chi*mass**2
        akv=dict(qualified=True,area=area,signed_spin=spin,christodoulou_mass=mass,
                 pole_axis=[np.sin(tilt),0.,np.cos(tilt)])
        holes.append(dict(hole_index=i,found=True,complete_surface=True,status='found',
                          expansion_rms=1e-9,area=area,mass=mass,signed_spin=spin,akv=akv))
    return dict(spin_definition='cook-whiting-akv',units=fixed_reporting_units(),horizons=holes)


class AKVControlTests(unittest.TestCase):
    def test_fixed_units_preserve_mass_error_and_dimensionless_spin(self):
        report=measured_report((1.02/6,.99/6),(.71,.69))
        residual,obs=akv_horizon_control_residual(report)
        np.testing.assert_allclose(residual,[.02,-.01,.01,-.01],atol=5e-16)
        np.testing.assert_allclose(obs['reported_masses'],[.51,.495],atol=1e-15)
        self.assertAlmostEqual(obs['reported_total_horizon_mass'],1.005)
        np.testing.assert_allclose(obs['reported_signed_spins'],
            np.array(obs['signed_spins'])*9,atol=1e-16)
        np.testing.assert_allclose(np.array(obs['reported_signed_spins'])/
            np.array(obs['reported_masses'])**2,obs['dimensionless_spins'],atol=3e-16)

    def test_scalar_spin_is_not_projected_onto_reference_axis(self):
        residual,obs=akv_horizon_control_residual(measured_report(tilt=5e-4))
        np.testing.assert_allclose(residual,0,atol=2e-16)
        self.assertAlmostEqual(obs['axis_tilt_radians'][0],5e-4,places=9)
        signed,_=akv_horizon_control_residual(measured_report(spins=(-.7,.7)))
        self.assertAlmostEqual(signed[2],-1.4)

    def test_coordinate_or_unqualified_spins_cannot_enter_akv_control(self):
        report=measured_report();report['spin_definition']='coordinate-rotation'
        with self.assertRaisesRegex(ValueError,'AKV measurements required'):
            akv_horizon_control_residual(report)
        report=measured_report();report['horizons'][0]['akv']['qualified']=False
        with self.assertRaisesRegex(ValueError,'unqualified or degenerate'):
            akv_horizon_control_residual(report)
        with self.assertRaisesRegex(ValueError,'axis tilt'):
            akv_horizon_control_residual(measured_report(tilt=.02))

    def test_inconsistent_mass_or_units_are_rejected(self):
        report=measured_report();report['horizons'][1]['mass']*=1.001
        with self.assertRaisesRegex(ValueError,'consistently determine'):
            akv_horizon_control_residual(report)
        report=measured_report();report['units']=fixed_reporting_units(.334)
        with self.assertRaisesRegex(ValueError,'same fixed reporting units'):
            akv_horizon_control_residual(report)
        for unit in (0.,-1.,np.nan,np.inf):
            with self.subTest(unit=unit),self.assertRaisesRegex(ValueError,'finite fixed mass unit'):
                fixed_reporting_units(unit)


if __name__=='__main__':unittest.main(verbosity=2)
