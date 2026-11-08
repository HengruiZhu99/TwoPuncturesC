"""Explicit rational companion free data, independently checked native jets."""
import unittest
import numpy as np
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData


class CompanionProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=HiSpIDHyperboloidalFreeData(scalar_seed='sum',background_vector='core-zero',log_profile='global')
        cls.new=HiSpIDHyperboloidalFreeData(reference=cls.old.reference,library=cls.old.library_path,
            scalar_seed='sum',background_vector='core-zero',log_profile='global',companion_profile='rational4')
        cls.centers=np.array([p['center']for p in cls.old.punctures])
        cls.n=np.array([[.3,.4,.5],[-.6,.2,.4],[.1,-.9,.2]])
        cls.n/=np.linalg.norm(cls.n,axis=-1)[:,None]
        cls.points=np.concatenate([c+r*cls.n for c in cls.centers for r in (.009,.0275,.05)]
            +[np.array([[.51,.02,.01],[.6,0,0],[.8,0,0],[0,0,1.]])])

    def test_default_identity_and_explicit_free_data_change(self):
        explicit=HiSpIDHyperboloidalFreeData(reference=self.old.reference,library=self.old.library_path,
            scalar_seed='sum',background_vector='core-zero',log_profile='global',companion_profile='compact')
        old,new,same=self.old.sample(self.points),self.new.sample(self.points),explicit.sample(self.points)
        for key in old:np.testing.assert_array_equal(old[key],same[key],err_msg=key)
        for key in ('psi_seed','dpsi_seed','ddpsi_seed','phi0','dphi0','ddphi0','omega','domega','ddomega',
                    'W0','dW0','ddW0','Wbg','dWbg','ddWbg','K','dK'):
            np.testing.assert_array_equal(old[key],new[key],err_msg=key)
        self.assertGreater(np.max(abs(old['h']-new['h'])),1e-4)
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(new['h'])),1-2e-14)
        np.testing.assert_array_equal(new['h'][-3:],np.broadcast_to(np.eye(3),(3,3,3)))
        for key in ('dh','ddh','M_cov','dM_cov','M_up','dM_up','divM'):
            np.testing.assert_array_equal(new[key][-3:],0.)
        self.assertEqual(self.new.companion_metadata['length'],.0275)
        self.assertEqual(self.new._lib.hyperboloidal_hispid_abi(),3)

    def test_independent_h_and_trace_projected_M_construction(self):
        x=self.points;f=self.new.sample(x);d=np.linalg.norm(self.centers[0]-self.centers[1]);L=self.new.companion_length
        radius=np.linalg.norm(x[:,None,:]-self.centers[None,:,:],axis=-1)
        raw=radius**4
        weights=np.stack([raw[:,1]/(raw[:,1]+(L/d)**4*raw[:,0]),raw[:,0]/(raw[:,0]+(L/d)**4*raw[:,1])],axis=1)
        h=np.broadcast_to(np.eye(3),(len(x),3,3)).copy();M=np.zeros_like(h);BY=np.zeros_like(h)
        for a,p in enumerate(self.new.punctures):
            seed=self.new.isolated(x,a);w=f['outer_weight']*weights[:,a]
            h+=w[:,None,None]*(seed['h']-np.eye(3));M+=w[:,None,None]*seed['M_cov']
            n=(x-p['center'])/radius[:,a,None];P=p['orbital_momentum_compact'];pn=np.einsum('ni,i->n',n,P)
            tensor=P[None,:,None]*n[:,None,:]+n[:,:,None]*P[None,None,:]-(np.eye(3)-n[:,:,None]*n[:,None,:])*pn[:,None,None]
            BY+=(1.5*w/radius[:,a]**2)[:,None,None]*tensor
        M+=np.einsum('nia,njb,nab->nij',h,h,BY)
        hi=np.linalg.inv(h);M-=h*np.einsum('nij,nij->n',hi,M)[:,None,None]/3
        np.testing.assert_allclose(f['h'],h,rtol=3e-15,atol=3e-15)
        np.testing.assert_allclose(f['M_cov'],M,rtol=2e-13,atol=2e-10)
        trace=np.einsum('nij,nij->n',f['hinv'],f['M_cov'])
        self.assertLess(np.max(abs(trace)/(1+np.linalg.norm(f['M_cov'],axis=(1,2)))),4e-15)
        div=np.einsum('nijj->ni',f['dM_up'])+np.einsum('nijk,nkj->ni',f['Gamma'],f['M_up'])+np.einsum('njjk,nik->ni',f['Gamma'],f['M_up'])
        np.testing.assert_allclose(div,f['divM'],rtol=3e-11,atol=1e-7)

    def test_cartesian_derivatives_include_both_centers(self):
        # Include the algebraically identical evaluation-branch midpoint;
        # the Cartesian stencil crosses it in both directions.
        x=np.concatenate([self.points[[3,4,12,13,18]],np.array([[0.,.03,.02],[0.,0.,0.]])])
        f=self.new.sample(x);step=2e-6
        for a in range(3):
            dx=step*np.eye(3)[a];s=[self.new.sample(x+j*dx)for j in (-2,-1,1,2)]
            for key,derivative in (('h','dh'),('dh','ddh'),('M_cov','dM_cov'),('M_up','dM_up')):
                fd=(s[0][key]-8*s[1][key]+8*s[2][key]-s[3][key])/(12*step)
                self.assertLess(np.max(abs(fd-f[derivative][...,a])/(1+abs(f[derivative][...,a]))),4e-7,(key,a))

    def test_puncture_metric_perturbation_is_quartic(self):
        errors=[]
        for r in (.002,.001,.0005):
            x=self.centers[0]+r*self.n;old,new=self.old.sample(x),self.new.sample(x)
            errors.append([np.max(abs(new[k]-old[k]))for k in ('h','dh','ddh')])
        errors=np.array(errors)
        for order,minimum in enumerate((14,7,3.5)):
            self.assertTrue(np.all(errors[:-1,order]/errors[1:,order]>minimum),errors)

    def test_single_hole_and_isolated_seed_unchanged(self):
        kwargs=dict(holes=(self.old.holes[0],),reference=self.old.reference,library=self.old.library_path)
        one=HiSpIDHyperboloidalFreeData(**kwargs)
        rational=HiSpIDHyperboloidalFreeData(**kwargs,companion_profile='rational4')
        for method in ('sample','isolated'):
            a,b=getattr(one,method)(self.points),getattr(rational,method)(self.points)
            for key in a:np.testing.assert_array_equal(a[key],b[key],err_msg=key)
        for profile in (self.old,self.new):
            with self.assertRaises(ValueError):profile.sample(self.centers[:1])

    def test_invalid_profile_length_or_coincident_holes_rejected(self):
        for kwargs in (dict(companion_profile='wrong'),dict(companion_profile='rational4',companion_window=(0.,0.)),
                       dict(companion_profile='rational4',companion_window=(.01,np.inf)),
                       dict(companion_profile='rational4',holes=(self.old.holes[0],self.old.holes[0]))):
            with self.assertRaises(ValueError):
                HiSpIDHyperboloidalFreeData(reference=self.old.reference,library=self.old.library_path,**kwargs)


if __name__=='__main__':unittest.main()
