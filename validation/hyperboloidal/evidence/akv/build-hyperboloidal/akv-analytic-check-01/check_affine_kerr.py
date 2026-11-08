"""Non-isometric coordinate change of exact Kerr; no AKV runtime edits."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'python'),str(root/'tests')]
import hyperboloidal_akv as akv
from test_hyperboloidal_akv import KerrAKVTests
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
before=sha(akv.__file__)
KerrAKVTests.setUpClass();fixture=KerrAKVTests
J=np.diag([1.1,1.,1.])
center=np.linalg.solve(J,fixture.center)
axis=np.linalg.solve(J,fixture.axis);axis/=np.linalg.norm(axis)

def pulled_back(y):
    f=fixture.geometry(np.einsum('ij,pj->pi',J,y))
    g=np.einsum('ai,pab,bj->pij',J,f['gamma'],J)
    g=.5*(g+g.swapaxes(-1,-2))
    return dict(gamma=g,K_cov=np.einsum('ai,pab,bj->pij',J,f['K_cov'],J),
        dgamma=np.einsum('ai,bj,ck,pabc->pijk',J,J,J,f['dgamma']),
        ddgamma=np.einsum('ai,bj,ck,dl,pabcd->pijkl',J,J,J,J,f['ddgamma']))

shape_degree=20
mu,w=leggauss(40);th,ph=np.meshgrid(np.arccos(mu),np.arange(80)*np.pi/40,indexing='ij')
th,ph=th.ravel(),ph.ravel()
direction=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]
radius=fixture.radius/np.linalg.norm(np.einsum('ij,pj->pi',J,direction),axis=-1)
Y=akv.harmonic_jets(shape_degree,th,ph)[0]
coeff=np.einsum('pm,p->m',Y,radius*np.repeat(w,80)*np.pi/40)
surface=dict(center=center.tolist(),a0=np.zeros(shape_degree+1),ac=np.zeros((shape_degree+1)**2))
surface['as']=np.zeros((shape_degree+1)**2)
for i,(ell,m) in enumerate(( (ell,m) for ell in range(shape_degree+1) for m in range(-ell,ell+1) )):
    if m==0:surface['a0'][ell]=coeff[i]
    else:surface['ac' if m>0 else 'as'][ell*(shape_degree+1)+abs(m)]=(-1.)**abs(m)*coeff[i]

rows=[]
for degree in (8,12):
    result,fields=akv.measure_akv(surface,pulled_back,lmax=degree,ntheta=32,
        orientation=axis,return_fields=True)
    assert result['qualified'],result
    g=fields['geometry'];delta=g['points']-center
    coordinate_rotation=np.cross(axis,delta)
    flux=np.einsum('pij,pj->pi',g['K_cov'],g['normal'])
    coordinate_spin=float(np.sum(g['weights']*np.sum(flux*coordinate_rotation,axis=-1))/(8*np.pi))
    shape_error=float(np.max(abs(np.linalg.norm(np.einsum('ij,pj->pi',J,delta),axis=-1)/fixture.radius-1)))
    rows.append(dict(lmax=degree,ntheta=32,qualified=result['qualified'],
        spin=result['signed_spin'],spin_error=result['signed_spin']-fixture.chi*fixture.mass**2,
        mass_error=result['christodoulou_mass']-fixture.mass,
        coordinate_rotation_spin=coordinate_spin,
        coordinate_rotation_error=coordinate_spin-fixture.chi*fixture.mass**2,
        shape_relative_error=shape_error,gauss_bonnet_relative_error=result['gauss_bonnet_relative_error'],
        eigenvalues=result['eigenvalues'],axis=result['pole_axis']))
assert abs(rows[-1]['spin_error'])<1e-10
assert abs(rows[-1]['mass_error'])<1e-10
assert abs(rows[-1]['coordinate_rotation_error'])>1e-6
assert rows[-1]['shape_relative_error']<1e-11
after=sha(akv.__file__)
report=dict(status='passed' if before==after else 'source-changed',
    transformation='x=diag(1.1,1,1)y; covariant tensors and all metric derivative indices pulled back',
    exact_spin=fixture.chi*fixture.mass**2,exact_mass=fixture.mass,shape_degree=shape_degree,
    rows=rows,module_sha256_before=before,module_sha256_after=after,
    fixture_sha256=sha(root/'tests/test_hyperboloidal_akv.py'),script_sha256=sha(__file__),
    qualification='Exact-Kerr coordinate control only. No binary measurement or evolution.')
(Path(__file__).parent/'affine-kerr-report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if before!=after:raise SystemExit(1)
