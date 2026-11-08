"""Independent sphere/Kerr and coordinate-covariance controls for CW spin."""
import unittest
import numpy as np
from numpy.polynomial.legendre import leggauss

from hyperboloidal_akv import (measure_akv, surface_geometry, harmonic_jets,
                              physical_geometry_from_conformal, _critical_points)


def sphere(radius=1., center=(0., 0., 0.)):
    return {'center':list(center), 'a0':[radius*np.sqrt(4*np.pi)], 'ac':[0.], 'as':[0.]}


def flat(points):
    n = len(points)
    return dict(gamma=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(),
                dgamma=np.zeros((n, 3, 3, 3)), ddgamma=np.zeros((n, 3, 3, 3, 3)),
                K_cov=np.zeros((n, 3, 3)))


def shifted_sphere(radius, actual_center, chart_center, lmax=10):
    mu, w = leggauss(32)
    theta, phi = np.meshgrid(np.arccos(mu), np.arange(64)*np.pi/32, indexing='ij')
    theta, phi = theta.ravel(), phi.ravel()
    n = np.c_[np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)]
    delta = np.asarray(chart_center)-actual_center
    p = np.einsum('pi,i->p',n,delta)
    radial = -p+np.sqrt(radius**2-delta@delta+p*p)
    Y = harmonic_jets(lmax, theta, phi)[0]
    c = np.einsum('pm,p->m',Y,radial*np.repeat(w,64)*np.pi/32)
    out = dict(center=list(chart_center), a0=np.zeros(lmax+1),
               ac=np.zeros((lmax+1)**2), as_=np.zeros((lmax+1)**2))
    for index,(ell,m) in enumerate(( (ell,m) for ell in range(lmax+1) for m in range(-ell,ell+1) )):
        if m == 0: out['a0'][ell] = c[index]
        else: out['ac' if m > 0 else 'as_'][ell*(lmax+1)+abs(m)] = (-1.)**abs(m)*c[index]
    out['as'] = out.pop('as_')
    return out


class RoundSphereTests(unittest.TestCase):
    def test_curvature_spectrum_and_degenerate_rejection(self):
        result, f = measure_akv(sphere(1.7, (.2, -.4, .1)), flat,
                              lmax=3, ntheta=12, return_fields=True)
        self.assertFalse(result['qualified'])
        self.assertTrue(any('degenerate' in r for r in result['reasons']), result)
        self.assertNotIn('signed_spin', result)
        np.testing.assert_allclose(result['eigenvalues'], [0,0,0,2,2,2], atol=2e-13)
        np.testing.assert_allclose(f['geometry']['curvature'], 2/1.7**2, rtol=3e-14)
        self.assertAlmostEqual(result['gauss_bonnet'], 8*np.pi, delta=5e-13)
        self.assertAlmostEqual(result['area'], 4*np.pi*1.7**2, delta=5e-13)

    def test_conformal_to_physical_second_jets(self):
        rng=np.random.default_rng(31); x=rng.uniform(-.4,.4,(9,3))
        f=.03*x[:,0]**2+.05*x[:,1]*x[:,2]
        df=np.c_[.06*x[:,0],.05*x[:,2],.05*x[:,1]]
        ddf=np.broadcast_to([[.06,0,0],[0,0,.05],[0,.05,0]],(9,3,3))
        p=np.exp(f); o=np.full(9,.42)
        data=dict(phi=p,grad_phi=p[:,None]*df,hess_phi=p[:,None,None]*(ddf+df[:,:,None]*df[:,None,:]),
                  omega=o,grad_omega=np.zeros((9,3)),hess_omega=np.zeros((9,3,3)),
                  h=np.broadcast_to(np.eye(3),(9,3,3)),dh=np.zeros((9,3,3,3)),
                  ddh=np.zeros((9,3,3,3,3)),Ahat=np.zeros((9,3,3)),K=np.full(9,.2))
        q=physical_geometry_from_conformal(data)
        expected=np.exp(4*f)/.42**2
        np.testing.assert_allclose(q['gamma'],expected[:,None,None]*np.eye(3))
        np.testing.assert_allclose(q['dgamma'],4*expected[:,None,None,None]*np.eye(3)[None,:,:,None]*df[:,None,None,:])
        np.testing.assert_allclose(q['ddgamma'],expected[:,None,None,None,None]*np.eye(3)[None,:,:,None,None]*(4*ddf+16*df[:,:,None]*df[:,None,:])[:,None,None,:,:],rtol=4e-15,atol=2e-15)
        np.testing.assert_allclose(q['K_cov'],q['gamma']*.2/3)

    def test_failed_geometry_cannot_produce_a_charge(self):
        def invalid(x):
            f=flat(x);f['gamma'][:,0,0]=-1;return f
        result=measure_akv(sphere(),invalid,lmax=3,ntheta=10)
        self.assertFalse(result['qualified']);self.assertNotIn('signed_spin',result)

    def test_negative_curvature_and_invalid_tolerance_rejected(self):
        def geometry(x):
            z=x[:,2];scale=np.exp(2*z*z)
            f=flat(x);f['gamma']*=scale[:,None,None]
            f['dgamma'][...,2]=4*z[:,None,None]*f['gamma']
            f['ddgamma'][...,2,2]=(4+16*z*z)[:,None,None]*f['gamma']
            return f
        result=measure_akv(sphere(),geometry,lmax=3,ntheta=18)
        self.assertFalse(result['qualified']);self.assertLess(result['curvature_min'],0)
        self.assertTrue(any('nonpositive' in r for r in result['reasons']))
        result=measure_akv(sphere(),flat,lmax=3,ntheta=12,gap_tolerance=-1)
        self.assertFalse(result['qualified']);self.assertNotIn('signed_spin',result)

    def test_critical_point_search_finds_extra_quadrupolar_stationary_points(self):
        # Real Y_22 is proportional to x²-y², with maxima/minima on ±x/±y
        # and saddles on ±z. None may be discarded as an unwanted axis.
        c=np.zeros(9);c[8]=1
        points,converged=_critical_points(c,2)
        self.assertEqual(len(points),6)
        self.assertEqual(sorted(p['kind'] for p in points),
            ['maximum','maximum','minimum','minimum','saddle_or_unresolved','saddle_or_unresolved'])
        self.assertGreater(converged,60)


class KerrAKVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData, KerrHole
        cls.mass=1/6; cls.chi=.7
        cls.axis=np.array([.2,-.3,.6]);cls.axis/=np.linalg.norm(cls.axis)
        cls.hole=KerrHole(cls.mass,(2.,.13,-.07),tuple(cls.chi*cls.mass**2*cls.axis))
        cls.free=HiSpIDHyperboloidalFreeData((cls.hole,))
        cls.center=np.array(cls.hole.center)*cls.free.k
        cls.radius=cls.hole.liu_coefficient*cls.free.k
        def geometry(points):
            f=cls.free.isolated(points)
            p,dp,ddp=(f[k] for k in ('psi_seed','dpsi_seed','ddpsi_seed'))
            h,dh,ddh=(f[k] for k in ('h','dh','ddh'))
            g=p[:,None,None]**4*h
            dg=p[:,None,None,None]**4*dh+4*p[:,None,None,None]**3*h[...,None]*dp[:,None,None,:]
            ddg=p[:,None,None,None,None]**4*ddh
            ddg+=4*p[:,None,None,None,None]**3*(dh[..., :,None]*dp[:,None,None,None,:]+dh[...,None,:]*dp[:,None,None,:,None])
            ddg+=h[...,None,None]*(12*p[:,None,None]**2*dp[:,:,None]*dp[:,None,:]+4*p[:,None,None]**3*ddp)[:,None,None,:,:]
            K=f['M_cov']/p[:,None,None]**2+g*f['K_seed'][:,None,None]/3
            return dict(gamma=g,dgamma=dg,ddgamma=ddg,K_cov=K)
        cls.geometry=staticmethod(geometry)
        cls.base_surface=sphere(cls.radius,cls.center)

    def test_exact_rotated_kerr_curvature_spin_and_normalization(self):
        result,f=measure_akv(self.base_surface,self.geometry,lmax=4,ntheta=24,
                             orientation=self.axis,return_fields=True)
        self.assertTrue(result['qualified'],result)
        a=self.chi*self.mass; rp=self.mass+np.sqrt(self.mass**2-a*a)
        mu=np.einsum('pi,i->p',f['geometry']['directions'],self.axis)
        curvature=2*(rp*rp+a*a)*(rp*rp-3*a*a*mu*mu)/(rp*rp+a*a*mu*mu)**3
        np.testing.assert_allclose(f['geometry']['curvature'],curvature,rtol=5e-12,atol=5e-10)
        self.assertAlmostEqual(result['area'],4*np.pi*(rp*rp+a*a),delta=2e-13)
        self.assertAlmostEqual(result['signed_spin'],self.chi*self.mass**2,delta=3e-12)
        self.assertAlmostEqual(result['christodoulou_mass'],self.mass,delta=3e-12)
        np.testing.assert_allclose(result['pole_axis'],self.axis,atol=2e-8)
        self.assertAlmostEqual(result['normalized_potential_range'],result['area']/(2*np.pi),delta=1e-14)
        exact_vector=np.cross(self.axis,f['geometry']['points']-self.center)
        np.testing.assert_allclose(f['vector'],exact_vector,atol=1e-10)
        self.assertLess(result['maximum_tangency_error'],1e-13)

    def test_displaced_surface_and_rigid_coordinate_covariance(self):
        displaced=shifted_sphere(self.radius,self.center,self.center+self.radius*np.array([.04,-.03,.02]))
        first=measure_akv(displaced,self.geometry,lmax=8,ntheta=28,orientation=self.axis)
        self.assertTrue(first['qualified'],first)
        # Passive rotation/translation of the SAME tensors and represented
        # surface, not a second seed with an assumed coordinate-z axis.
        a,b=.63,-.41
        Rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        Rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
        R=Rz@Rx;shift=np.array([.07,-.04,.02])
        def transformed(y):
            f=self.geometry(np.einsum('pj,ij->pi',y,R)+shift)
            g=np.einsum('ai,pab,bj->pij',R,f['gamma'],R)
            # A rotation's two independently accumulated symmetric entries
            # differ by roundoff when the compact-coordinate metric is large.
            g=.5*(g+g.swapaxes(-1,-2))
            return dict(gamma=g,
                K_cov=np.einsum('ai,pab,bj->pij',R,f['K_cov'],R),
                dgamma=np.einsum('ai,bj,ck,pabc->pijk',R,R,R,f['dgamma']),
                ddgamma=np.einsum('ai,bj,ck,dl,pabcd->pijkl',R,R,R,R,f['ddgamma']))
        actual=R.T@(self.center-shift); chart=R.T@(np.array(displaced['center'])-shift)
        transformed_surface=shifted_sphere(self.radius,actual,chart)
        second=measure_akv(transformed_surface,transformed,lmax=8,ntheta=28,orientation=R.T@self.axis)
        self.assertTrue(second['qualified'],second)
        self.assertAlmostEqual(first['signed_spin'],self.chi*self.mass**2,delta=2e-10)
        self.assertAlmostEqual(first['christodoulou_mass'],self.mass,delta=2e-10)
        for key in ('area','signed_spin','christodoulou_mass','dimensionless_spin'):
            self.assertAlmostEqual(first[key],second[key],delta=2e-10,msg=key)
        np.testing.assert_allclose(second['pole_axis'],R.T@np.array(first['pole_axis']),atol=2e-7)

    def test_orientation_and_exact_gradient_flux_invariance(self):
        first=measure_akv(self.base_surface,self.geometry,lmax=4,ntheta=24,orientation=self.axis)
        def changed_flux(x):
            f=self.geometry(x)
            direction=(x-self.center)/self.radius
            up=np.einsum('pij,pj->pi',np.linalg.inv(f['gamma']),direction)
            length=np.sqrt(np.einsum('pi,pi->p',direction,up))
            s=up/length[:,None];scov=direction/length[:,None]
            # Arbitrary nonaxisymmetric ambient polynomial restricted to the
            # surface. The flux shift is its exact intrinsic gradient.
            y=(x-self.center)/self.radius
            grad=np.c_[y[:,1]+.4*y[:,0],y[:,0]+.3*y[:,2]**2,.6*y[:,1]*y[:,2]]/self.radius
            tangent=grad-scov*np.einsum('pi,pi->p',s,grad)[:,None]
            f['K_cov']=f['K_cov']+.07*(tangent[:,:,None]*scov[:,None,:]+scov[:,:,None]*tangent[:,None,:])
            return f
        changed=measure_akv(self.base_surface,changed_flux,lmax=4,ntheta=24,orientation=-self.axis)
        self.assertTrue(first['qualified']);self.assertTrue(changed['qualified'])
        self.assertAlmostEqual(first['signed_spin'],-changed['signed_spin'],delta=2e-13)
        np.testing.assert_allclose(first['pole_axis'],-np.array(changed['pole_axis']),atol=1e-13)
        np.testing.assert_allclose(first['embedding_spin_vector'],changed['embedding_spin_vector'],atol=2e-13)


if __name__=='__main__':unittest.main(verbosity=2)
