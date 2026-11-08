"""C6 total-field overlap export tests; no nonlinear-data qualification."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import build_binary_problem
from hyperboloidal_evolution_export import conformal_evolution_fields, CurvedEvolutionExporter


class BinaryBlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(core=dict(radial_points=8,polar_points=10,mmax=2),
                          shell=dict(radial_points=8,lmax=3),core_log_profile='global')
        cls.problem=build_binary_problem(cls.config)
        p=cls.problem
        c,s=np.zeros(p.core_shape),np.zeros(p.shell_shape)
        c[:,:,0,:]=[.03,.01,-.02,.007]
        c[:,:,1,1]=.004
        c[:,:,2,3]=-.005
        xyz=p.exterior.xyz
        values=np.zeros(xyz.shape[:-1]+(4,))
        values[...,0]=-.012+.003*xyz[...,0]
        values[...,1]=.005+.006*xyz[...,1]
        values[...,2]=.007*xyz[...,0]*xyz[...,2]
        values[...,3]=-.009
        s=p.exterior.project(values)
        cls.state=p.pack(c,s)
        cls.old=BinaryCTTSampler(p,cls.state)
        cls.blend=BinaryCTTSampler(p,cls.state,blend_radii=(.41,.49),chunk_size=37)

    def test_default_and_explicit_patch_are_preserved(self):
        d=np.array([[1.,.3,-.1],[-.4,1.,.2],[0.,0.,1.]])
        d/=np.linalg.norm(d,axis=1)[:,None]
        x=np.array([.40,.44,.51])[:,None]*d
        disabled=BinaryCTTSampler(self.problem,self.state,blend_radii=None)
        for key,value in self.old.conformal(x).items():
            np.testing.assert_array_equal(value,disabled.conformal(x)[key])
        x=.45*d
        for patch in ('core','shell'):
            a,b=self.old.conformal(x,patch),self.blend.conformal(x,patch)
            for key in a:np.testing.assert_array_equal(a[key],b[key],err_msg=key)
        for radius,patch in ((.41,'core'),(.49,'shell')):
            a,b=self.blend.conformal(radius*d),self.old.conformal(radius*d,patch)
            for key in a:np.testing.assert_allclose(a[key],b[key],rtol=1e-13,atol=2e-13,err_msg=key)

    def test_invalid_intervals(self):
        for interval in ([.49,.41],[.4,.49],[.41,.5],[.41], [.41,np.nan]):
            with self.subTest(interval=interval),self.assertRaises(ValueError):
                BinaryCTTSampler(self.problem,self.state,blend_radii=interval)

    def test_archive_configuration_and_explicit_override(self):
        c,s=self.problem.unpack(self.state)
        config=dict(self.config,sampling={'blend_radii':[.41,.49]})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.npz'
            np.savez_compressed(path,core_coefficients=c,shell_coefficients=s,configuration=json.dumps(config))
            configured=BinaryCTTSampler.from_archive(path)
            self.assertEqual(configured.blend_radii,(.41,.49))
            disabled=BinaryCTTSampler.from_archive(path,blend_radii=None)
            self.assertIsNone(disabled.blend_radii)
            x=np.array([[.45,.02,.01]])
            for key,value in self.blend.conformal(x).items():
                np.testing.assert_allclose(value,configured.conformal(x)[key],rtol=0,atol=0)
            for key,value in self.old.conformal(x).items():
                np.testing.assert_allclose(value,disabled.conformal(x)[key],rtol=0,atol=0)

    def test_cartesian_product_jets_and_raw_baseline_consistency(self):
        # Include both C6 endpoints, the ordinary x-axis, and nonspherical
        # interior positions. No finite differences select an explicit patch.
        d=np.array([[1.,0,0],[-1.,0,0],[.4,.8,-.3],[.3,-.4,.8],[0.,1.,0],[0.,0.,1.]])
        d/=np.linalg.norm(d,axis=1)[:,None]
        x=np.array([.41,.49,.425,.46,.478,.435])[:,None]*d
        center=self.blend.conformal(x)
        errors=[]
        for eps in (1e-4,5e-5):
            first=np.array([1.,-8.,8.,-1.])/(12*eps)
            fderr=0.
            for axis in range(3):
                stencil=x[:,None,:]+eps*np.array([-2,-1,1,2])[None,:,None]*np.eye(3)[axis]
                samples=self.blend.conformal(stencil)
                for value,gradient,hessian in (('phi','grad_phi','hess_phi'),('W','grad_W','hess_W'),
                    ('raw_scalar','raw_scalar_gradient','raw_scalar_hessian'),('u','grad_u',None),('W_correction','grad_W_correction',None)):
                    fd=np.einsum('s,ns...->n...',first,samples[value]-center[value][:,None])
                    expected=center[gradient][...,axis]
                    err=np.max(abs(fd-expected)/(1+abs(expected)))
                    fderr=max(fderr,float(err))
                    np.testing.assert_allclose(fd,expected,rtol=3e-7,atol=4e-6,err_msg=value)
                    if hessian:
                        fd=np.einsum('s,ns...->n...',first,samples[gradient]-center[gradient][:,None])
                        expected=center[hessian][...,axis]
                        np.testing.assert_allclose(fd,expected,rtol=3e-7,atol=4e-5,err_msg=hessian)
            errors.append(fderr)
        self.assertLess(errors[-1],2e-7)
        self.assertTrue(all(np.all(np.isfinite(a)) for a in center.values()))
        # Check exactly the advertised diagnostic meaning with distinct
        # core-global / shell-compact analytic vector baselines.
        c=self.blend._free(x,'core');s=self.blend._free(x,'shell')
        from scipy.special import betainc
        r=np.linalg.norm(x,axis=1);z=(r-.41)/.08;w=betainc(7,7,np.clip(z,0,1))
        baseline=c['W0']+w[:,None]*(s['W0']-c['W0'])
        np.testing.assert_allclose(center['W']-center['W_correction'],baseline,rtol=2e-13,atol=2e-13)
        scalar=c['phi0']+w*(s['phi0']-c['phi0'])
        np.testing.assert_allclose(center['phi']-center['u'],scalar,rtol=2e-13,atol=2e-13)

    def test_Ahat_and_evolution_roundtrip_use_total_W(self):
        x=np.array([[.44,.02,.01],[-.46,0.,0.],[0.,.48,0.]])
        data=self.blend.conformal(x)
        exported=conformal_evolution_fields(data)
        physical=self.blend.physical(x)
        omega=data['omega']
        np.testing.assert_allclose(np.linalg.det(exported['metric']),1.,atol=2e-15)
        np.testing.assert_allclose(np.einsum('...ij,...ij->...',np.linalg.inv(exported['metric']),exported['bar_A']),0.,atol=3e-12)
        gamma=exported['metric']/(omega**2*exported['bar_chi'])[:,None,None]
        K=exported['bar_A']/(omega*exported['bar_chi'])[:,None,None]+gamma*data['K'][:,None,None]/3
        np.testing.assert_allclose(gamma,physical['gamma'],rtol=2e-14)
        np.testing.assert_allclose(K,physical['K_cov'],rtol=2e-13,atol=3e-12)
        # Reconstruct the Lie derivative from independently FD-differentiated
        # total W, exposing a blend-of-A error or omitted weight derivative.
        eps=1e-6;gW=np.empty_like(data['grad_W'])
        for a in range(3):
            plus=self.blend.conformal(x+eps*np.eye(3)[a])['W']
            minus=self.blend.conformal(x-eps*np.eye(3)[a])['W']
            gW[...,a]=(plus-minus)/(2*eps)
        f=self.blend._free(x,'shell');h,inv=f['h'],f['hinv']
        div=np.trace(gW,axis1=-2,axis2=-1)+.5*np.einsum('nij,njik,nk->n',inv,f['dh'],data['W'])
        L=np.einsum('nk,nijk->nij',data['W'],f['dh'])+np.einsum('nik,nkj->nij',h,gW)+np.einsum('njk,nki->nij',h,gW)-(2/3)*h*div[:,None,None]
        A=f['M_up']+np.einsum('nia,njb,nab->nij',inv,inv,L)
        np.testing.assert_allclose(A,data['Ahat'],rtol=3e-8,atol=3e-7)
        exporter=CurvedEvolutionExporter(self.blend,self.blend.reference,gauge='precollapsed-core')
        q=exporter.evolution_fields(x)
        np.testing.assert_array_equal(q[:,25:28],q[:,15:18])
        np.testing.assert_array_equal(q[:,19:22],0.)
        np.testing.assert_array_equal(q[:,28:31],0.)
        native=q.copy();native[:,18]+=.015
        preserved=CurvedEvolutionExporter(self.blend,self.blend.reference).evolution_fields(x,native)
        np.testing.assert_array_equal(preserved[:,18],native[:,18])


if __name__=='__main__':unittest.main(verbosity=2)
