"""Invalid qualification receipts must fail before any expensive solve."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np


class ControlReceiptTests(unittest.TestCase):
    def test_akv_functional_identity_binds_settings_units_and_sources(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('akv_control_driver',
            root/'validation/hyperboloidal/control_binary_parameters.py')
        driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
        settings=dict(lmax=16,ntheta=48,nphi=96,orientation=[0.,0.,1.])
        units=driver.fixed_reporting_units()
        report=dict(spin_definition='cook-whiting-akv',akv_settings=settings,units=units,
            akv_source_sha256={'/repo/validation/hyperboloidal/measure_binary_akv.py':'a'*64,
                '/repo/python/hyperboloidal_akv.py':'b'*64,
                '/repo/python/hyperboloidal_parameter_control.py':'c'*64},
            horizons=[dict(akv=dict(settings=copy.deepcopy(settings))) for _ in range(2)])
        expected=driver.akv_identity(report,settings,units)
        for path in report['akv_source_sha256']:
            changed=copy.deepcopy(report);changed['akv_source_sha256'][path]='d'*64
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,'identity changed'):
                driver.akv_identity(changed,settings,units,expected)
        changed=copy.deepcopy(report);changed['horizons'][1]['akv']['settings']['lmax']=24
        with self.assertRaisesRegex(ValueError,'per-hole AKV settings'):
            driver.akv_identity(changed,settings,units,expected)
        changed=copy.deepcopy(report);changed['units']=driver.fixed_reporting_units(1.)
        with self.assertRaisesRegex(ValueError,'fixed units differ'):
            driver.akv_identity(changed,settings,units,expected)

    def test_native_identity_drift_cannot_enter_control_secants(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('control_driver',
            root/'validation/hyperboloidal/control_binary_parameters.py')
        driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
        identity=dict(library_sha256='a'*64,dependencies={'fastflow.cpp':'b'*64})
        baseline=dict(finder_provenance=copy.deepcopy(identity),
                      source_sha256={'/repo/python/hyperboloidal_fastflow.py':'e'*64,
                          '/repo/validation/hyperboloidal/measure_binary_horizons.py':'f'*64},
                      horizons=[dict(provenance=copy.deepcopy(identity)) for _ in range(2)])
        expected=driver.finder_identity(baseline)
        unrelated=copy.deepcopy(baseline)
        unrelated['finder_provenance']['native_git_head']='unrelated documentation commit'
        self.assertEqual(driver.finder_identity(unrelated,expected),expected)
        for scope in ('report','hole'):
            for key in identity:
                with self.subTest(scope=scope,key=key):
                    changed=copy.deepcopy(baseline)
                    record=(changed['finder_provenance'] if scope=='report' else
                            changed['horizons'][1]['provenance'])
                    record[key]=('c'*64 if key=='library_sha256' else {'fastflow.cpp':'d'*64})
                    with self.assertRaisesRegex(ValueError,'identity'):
                        driver.finder_identity(changed,expected)
        missing=copy.deepcopy(baseline);missing['finder_provenance'].pop('dependencies')
        with self.assertRaisesRegex(ValueError,'identity required'):
            driver.finder_identity(missing,expected)
        for path in baseline['source_sha256']:
            with self.subTest(adapter_source=path):
                changed=copy.deepcopy(baseline);changed['source_sha256'][path]='0'*64
                with self.assertRaisesRegex(ValueError,'identity changed'):
                    driver.finder_identity(changed,expected)

    def test_mismatched_or_underresolved_measurements_never_dispatch_solve(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);archive=d/'synthetic.npz'
            np.savez(archive,configuration=json.dumps(dict(sampling=dict(blend_radii=[.41,.49]))))
            sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            settings=dict(lmax=32,ntheta=40,iterations=240,seconds=180,maximum_samples=900000,
                flow_alpha=.02,expansion_tolerance=1e-8,mass_tolerance=1e-10,radius_factor=1.)
            horizons=d/'horizons.json'
            horizons.write_text(json.dumps(dict(archive_sha256=sha(archive),options=settings,horizons=[])))
            qualifier=dict(qualified=True,initial_archive_sha256=sha(archive),
                initial_horizons_sha256=sha(horizons),finder_settings=settings,
                mass_normalization=1/6,spin_normalization='S/M_H^2',
                angular_mass_relative_linf=1e-9,angular_spin_vector_linf=1e-9,
                grid_mass_relative_linf=1e-8,grid_spin_vector_linf=1e-8)
            cases=[]
            partial=copy.deepcopy(settings);partial.pop('ntheta')
            cases.append((partial,qualifier,'every supported setting'))
            wrong=copy.deepcopy(qualifier);wrong['initial_archive_sha256']='not-the-archive'
            cases.append((settings,wrong,'not bound'))
            wrong=copy.deepcopy(qualifier);wrong['finder_settings']['ntheta']=48
            cases.append((settings,wrong,'not bound'))
            noisy=copy.deepcopy(qualifier);noisy['grid_mass_relative_linf']=1e-3
            cases.append((settings,noisy,'below operational sensitivity floor'))
            changed_flow=dict(settings,flow='shear')
            changed_qualification=copy.deepcopy(qualifier)
            changed_qualification['finder_settings']=changed_flow
            cases.append((changed_flow,changed_qualification,'initial and subsequent finder settings'))
            for i,(finder,qualification,message) in enumerate(cases):
                with self.subTest(case=i):
                    sf=d/f'settings-{i}.json';qf=d/f'qualification-{i}.json';out=d/f'output-{i}'
                    sf.write_text(json.dumps(finder));qf.write_text(json.dumps(qualification))
                    env=dict(os.environ,PYTHONPATH=str(root/'python'))
                    result=subprocess.run([sys.executable,str(root/'validation/hyperboloidal/control_binary_parameters.py'),
                        '--spin-definition','coordinate-rotation',
                        '--initial-archive',str(archive),'--initial-horizons',str(horizons),
                        '--finder-settings',str(sf),'--measurement-qualification',str(qf),
                        '--library',str(d/'must-not-be-opened'),'--output',str(out)],
                        env=env,text=True,capture_output=True,timeout=20)
                    self.assertNotEqual(result.returncode,0)
                    self.assertIn(message,result.stderr)
                    self.assertFalse(out.exists(),'invalid receipt dispatched output/solve')


if __name__=='__main__':unittest.main(verbosity=2)
