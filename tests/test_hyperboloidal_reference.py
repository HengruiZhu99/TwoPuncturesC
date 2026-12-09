"""Bounded independent/native parity and derivative tests; no evolution."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
from hyperboloidal_reference import SchwarzschildReference, NATIVE_ROOT, SOURCE_SHA256, source_provenance


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = SchwarzschildReference()

    def test_metadata_and_endpoint(self):
        ref = self.ref
        self.assertLess(abs(ref.r0-.6402906611935943), 2e-12)
        self.assertLess(abs(ref.k-.10116863541976967/ref.L), 2e-12)
        self.assertLess(abs(ref.shape-23.06882490361945), 3e-8)
        self.assertLess(abs(ref.join_residual), 2e-12)
        f = ref.sample(np.array([0., ref.r0, .97, 1.]))
        self.assertTrue(np.isinf(f['phi'][0]))
        self.assertEqual(f['u'][0], ref.u0)
        for key, value in [('phi',1),('dphi',0),('ddphi',0),('K',-3/ref.L),('dK',0),
                           ('q',0),('v',0),('chi',1),('lapse',1/ref.L),('shift',-1/ref.L)]:
            self.assertAlmostEqual(float(f[key][-1]), value, delta=2e-14)
        self.assertEqual(set(ref.free_data(np.array([.5,.9]))),
                         {'omega','domega','ddomega','K','dK'})
        self.assertAlmostEqual(float(ref.sample(.3)['u']), ref.u0)

    def test_analytic_jets_and_constraints(self):
        ref = self.ref
        r = np.array([.008,.019,.12,.4,.66,.7,.76,.82,.9,.94,.965,.98,.995])
        f = ref.sample(r)
        # Compare analytic derivatives with two independent FD4 steps.
        errors = []
        for h in (2e-5, 1e-5):
            a,b,c,d = [ref.sample(r+j*h, include_vector=False) for j in (-2,-1,1,2)]
            errors.append({name: np.max(abs((a[field]-8*b[field]+8*c[field]-d[field])/(12*h)-f[name])/(1+abs(f[name])))
                           for name,field in [('dphi','phi'),('dK','K'),('dq','q')]})
        for name in ('dphi','dK','dq'):
            self.assertLess(errors[-1][name], 2e-7, (name,errors))
        # Independent physical spherical constraints, retaining K radial/tangent.
        w,wp,wpp = f['w'],f['dw'],f['ddw']
        H = 4*w*(wpp+2*wp/r)-6*wp**2+f['K']**2-f['lambda_r']**2-2*f['lambda_t']**2
        momentum = f['dq']+3*f['q']/r-(2/3)*f['psi']**6*f['dK']
        self.assertLess(np.max(abs(H)), 2e-10)
        self.assertLess(np.max(abs(momentum)/(1+abs(f['dq'])+abs(f['psi']**6*f['dK']))), 2e-12)
        h=1e-5
        va,vb,vc,vd=[ref.sample(r+j*h)['v'] for j in (-2,-1,1,2)]
        vp=(va-8*vb+8*vc-vd)/(12*h)
        self.assertLess(np.max(abs((4/3)*r*vp-f['q'])/(1+abs(f['q']))), 2e-7)
        h=1e-4
        pa,pb,pc,pd=[ref.sample(r+j*h)['phi']-f['phi'] for j in (-2,-1,1,2)]
        phipp=(-pa+16*pb+16*pc-pd)/(12*h*h)
        self.assertLess(np.max(abs(phipp-f['ddphi'])/(1+abs(f['ddphi']))), 1e-6)
        # phi'' has cancellation-free outer endpoint asymptotics.
        tail=ref.sample(1-np.array([1e-5,1e-7,1e-9]))
        self.assertTrue(np.all(np.isfinite(tail['ddphi'])))
        self.assertLess(abs(tail['ddphi'][-1]), 1e-8)

    def test_native_parity_and_provenance(self):
        root = Path(os.environ.get('HYPERBOLOIDAL_NATIVE_ROOT', str(NATIVE_ROOT)))
        if not (root/'src/z4c/hyperboloidal/native_wormhole.hpp').exists():
            self.skipTest('native reference checkout unavailable; independent tests still run')
        self.assertEqual(source_provenance(root), SOURCE_SHA256)
        r=np.array([.004,.012,.0168614392366,.03,.15,.5,.64,.6405,.66,.7,.73,.79,.87,.93,.966,.97,.982,.996,1.])
        with tempfile.TemporaryDirectory(prefix='hyperboloidal-native-oracle-') as temp:
            binary=Path(temp)/'export_native'
            subprocess.run(['c++','-std=c++17','-O2','-ffp-contract=off','-I'+str(root/'src'),
                            str(Path(__file__).with_name('export_native_reference.cpp')),'-o',str(binary)],check=True)
            text=subprocess.check_output([str(binary)],input='\n'.join(map(str,r)),text=True)
        rows=np.genfromtxt(io.StringIO('\n'.join(text.splitlines()[2:])),delimiter=',',names=True)
        f=self.ref.sample(r)
        for name in ('omega','domega','ddomega','phi','chi','Abar_rr','K','q','lapse','shift'):
            error=np.max(abs(rows[name]-f[name])/(1+abs(f[name])))
            self.assertLess(error,3e-9,(name,error))
        self.assertLess(np.max(abs(rows['R'][:-1]-f['R'][:-1])/(1+abs(f['R'][:-1]))),3e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
