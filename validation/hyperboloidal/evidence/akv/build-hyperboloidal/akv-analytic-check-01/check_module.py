"""Independent analytic and gradient checks of the current AKV module.

Round matrices use closed analytic spectra. The Kerr fixture supplies an
analytic native Kerr geometry only; its test assertions are not reused.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'python'),str(root/'tests')]
import hyperboloidal_akv as akv
from test_hyperboloidal_akv import KerrAKVTests

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=Path(akv.__file__);before=sha(source)
radius=2.3
surface=dict(center=[.2,-.1,.3],a0=[radius*np.sqrt(4*np.pi)],ac=[0.])
surface['as']=[0.]
def flat(x):
    n=len(x)
    return dict(gamma=np.broadcast_to(np.eye(3),(n,3,3)),dgamma=np.zeros((n,3,3,3)),
                ddgamma=np.zeros((n,3,3,3,3)),K_cov=np.zeros((n,3,3)))
r,f=akv.measure_akv(surface,flat,lmax=5,ntheta=24,return_fields=True)
mode_l=np.array([ell for ell in range(1,6) for m in range(-ell,ell+1)])
n=mode_l*(mode_l+1)
expected=(n-2)/2
ev=eigh(f['A'],f['B'],eigvals_only=True)
round_checks=dict(degeneracy_rejected=not r['qualified'],
    eigenvalue_linf=float(np.max(abs(ev-np.sort(expected)))),
    A_diagonal_error=float(np.max(abs(f['A']-np.diag(n*(n-2)/radius**2)))),
    B_diagonal_error=float(np.max(abs(f['B']-np.diag(2*n/radius**2)))))
assert round_checks['degeneracy_rejected']
assert round_checks['eigenvalue_linf']<1e-10
assert round_checks['A_diagonal_error']<2e-10
assert round_checks['B_diagonal_error']<2e-11

# Pole-regular gradient helper against independent great-circle FD4 values.
directions=np.array([[0,0,1],[0,0,-1],[1,0,0],[.3,.4,.5],[-.2,.7,.1]])
directions=directions/np.linalg.norm(directions,axis=-1)[:,None]
coeff=np.cos(np.arange(36)*.7)/(1+np.arange(36))**2
value,tangent=akv._values_tangents(5,directions)
grad=np.einsum('pmi,m->pi',tangent,coeff)
errors=[]
for i,direction in enumerate(directions):
    guide=np.eye(3)[np.argmin(abs(direction))]
    one=np.cross(direction,guide);one/=np.linalg.norm(one)
    for vector in (one,np.cross(direction,one)):
        step=2e-4
        values=[]
        for factor in (-2,-1,1,2):
            angle=factor*step
            point=np.cos(angle)*direction+np.sin(angle)*vector
            values.append(float(akv._values_tangents(5,point)[0][0]@coeff))
        finite=(values[0]-8*values[1]+8*values[2]-values[3])/(12*step)
        errors.append(finite-float(grad[i]@vector))
gradient_error=float(np.max(np.abs(errors)))
assert gradient_error<2e-8

KerrAKVTests.setUpClass();fixture=KerrAKVTests
result,fields=akv.measure_akv(fixture.base_surface,fixture.geometry,
    lmax=4,ntheta=24,orientation=fixture.axis,return_fields=True)
assert result['qualified'],result
theta,phi=fields['theta'],fields['phi']
s,c=np.sin(theta),np.cos(theta)
ct,st=np.cos(phi),np.sin(phi)
df=np.stack(((2*s*c*c-s**3)*ct*st,s*s*c*(ct*ct-st*st)),axis=-1)
integrand=np.sum(fields['coordinate_vector']*df,axis=-1)
delta=float(np.sum(fields['geometry']['weights']*integrand)/(8*np.pi))
kerr_checks=dict(gauge_gradient_spin_shift=delta,
    gradient_contribution_l1=float(np.sum(fields['geometry']['weights']*abs(integrand))/(8*np.pi)),
    normalized_spin_error=float(result['signed_spin']-fixture.chi*fixture.mass**2),
    mass_error=float(result['christodoulou_mass']-fixture.mass),
    axis_error=float(np.linalg.norm(np.array(result['pole_axis'])-fixture.axis)))
assert abs(delta)<1e-12
assert kerr_checks['gradient_contribution_l1']>1e-5
assert abs(kerr_checks['normalized_spin_error'])<5e-12
assert abs(kerr_checks['mass_error'])<5e-12
after=sha(source)
report=dict(status='passed' if before==after else 'source-changed-during-check',
    round=round_checks,pole_regular_gradient_FD4_error=gradient_error,kerr=kerr_checks,
    module_sha256_before=before,module_sha256_after=after,source_unchanged=before==after,
    fixture_sha256=sha(root/'tests/test_hyperboloidal_akv.py'),script_sha256=sha(__file__),
    qualification='Independent analytic spectra and FD/boost-gradient controls; no binary AKV angular convergence claim.')
(Path(__file__).parent/'module-report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if before!=after:raise SystemExit(1)
