"""Independent analytic CW factor/sign/normalization checks, without AKV module."""
import hashlib
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
from scipy.special import sph_harm


def basis(lmax,theta,phi):
    """Independent complex-harmonic ladder derivatives in ordinary coordinates."""
    modes=[];rows=[]
    for ell in range(1,lmax+1):
        for m in range(-ell,ell+1):
            order=abs(m)
            z=sph_harm(order,ell,phi,theta)
            zt=order/np.tan(theta)*z
            if order<ell:
                zt+=np.sqrt((ell-order)*(ell+order+1))*np.exp(-1j*phi)*sph_harm(order+1,ell,phi,theta)
            ztt=(-ell*(ell+1)+order**2/np.sin(theta)**2)*z-zt/np.tan(theta)
            zp=1j*order*z;ztp=1j*order*zt;zpp=-order**2*z
            scale=np.sqrt(2.) if order else 1.
            project=(lambda a:a.imag) if m<0 else (lambda a:a.real)
            rows.append([scale*project(a) for a in (z,zt,zp,ztt,ztp,zpp)])
            modes.append((ell,m))
    return np.asarray(modes),np.transpose(np.array(rows),(1,2,0))


radius=2.3;lmax=5
mu,wmu=leggauss(24);phase=np.arange(48)*2*np.pi/48
tt,pp=np.meshgrid(np.arccos(mu),phase,indexing='ij');theta,phi=tt.ravel(),pp.ravel()
weight=np.repeat(wmu,48)*2*np.pi/48
modes,jets=basis(lmax,theta,phi)
y,yt,yp,ytt,ytp,ypp=jets
s=np.sin(theta);c=np.cos(theta)
# Covariant Hessian from the exact round metric's coordinate connection.
h00=ytt
h01=ytp-yp/np.tan(theta[:,None])
h11=ypp+(s*c)[:,None]*yt
lap=(h00+h11/s[:,None]**2)/radius**2
tf00=h00-.5*radius**2*lap
tf11=h11-.5*(radius*s)[:,None]**2*lap
area_weight=radius**2*weight
# Contract all tensor components explicitly, independently of frame factors.
A=2*np.einsum('p,pi,pj->ij',area_weight/radius**4,tf00,tf00)
A+=4*np.einsum('p,pi,pj->ij',area_weight/(radius**4*s*s),h01,h01)
A+=2*np.einsum('p,pi,pj->ij',area_weight/(radius**4*s**4),tf11,tf11)
B=np.einsum('p,pi,pj->ij',2*area_weight/radius**4,yt,yt)
B+=np.einsum('p,pi,pj->ij',2*area_weight/(radius**4*s*s),yp,yp)
L=np.einsum('p,pi,pj->ij',area_weight,lap,lap)
n=modes[:,0]*(modes[:,0]+1)
expected_A=np.diag(n*(n-2)/radius**2)
expected_B=np.diag(2*n/radius**2)
ev=eigh(A,B,eigvals_only=True)
expected_ev=np.sort((n-2)/2)
checks=dict(A_matrix_linf=float(np.max(abs(A-expected_A))),
    B_matrix_linf=float(np.max(abs(B-expected_B))),
    Bochner_factor_identity_linf=float(np.max(abs(A-(L-B)))),
    eigenvalue_linf=float(np.max(abs(ev-expected_ev))),
    measured_eigenvalues=ev.tolist(),expected_eigenvalues=expected_ev.tolist())
assert checks['A_matrix_linf']<2e-10
assert checks['B_matrix_linf']<2e-11
assert checks['Bochner_factor_identity_linf']<2e-10
assert checks['eigenvalue_linf']<2e-11

# Sign and physical normalization of the standard +z generator.
amplitude=7.1
potential_range=2*amplitude*radius**2
area=float(np.sum(area_weight))
scale=area/(2*np.pi*potential_range)
ztheta=-scale*amplitude*radius**2*s
zphi=np.zeros_like(s)
xi=np.stack((zphi/(radius**2*s),-ztheta/(radius**2*s)),axis=-1)
assert np.max(abs(xi[:,1]-1))<2e-14
target_spin=.32
j=np.stack((np.zeros_like(s),3*target_spin/radius**2*s*s),axis=-1)
spin=float(np.sum(area_weight*np.sum(xi*j,axis=1))/(8*np.pi))
assert abs(spin-target_spin)<2e-14
checks.update(normalization_scale=scale,normalized_xi_phi_error=float(np.max(abs(xi[:,1]-1))),
    measured_round_spin=spin,target_round_spin=target_spin)

# Nonaxisymmetric boost-gradient gauge test on a nonaxisymmetric positive metric.
qweight=1+.2*(3*np.cos(theta)**2-1)/2+.08*s*s*np.cos(2*phi)
det_root=radius**2*qweight*s
potential_coeff=np.array([np.sin(.71*(i+1))/(i+1)**2 for i in range(len(modes))])
boost_coeff=np.array([np.cos(.43*(i+1))/(i+1)**2 for i in range(len(modes))])
gradient_z=np.stack((np.einsum('pi,i->p',yt,potential_coeff),np.einsum('pi,i->p',yp,potential_coeff)),axis=-1)
gradient_f=np.stack((np.einsum('pi,i->p',yt,boost_coeff),np.einsum('pi,i->p',yp,boost_coeff)),axis=-1)
xi_general=np.stack((gradient_z[:,1],-gradient_z[:,0]),axis=-1)/det_root[:,None]
physical_area=radius**2*qweight*weight
before=np.sum(physical_area*np.sum(xi_general*j,axis=1))/(8*np.pi)
after=np.sum(physical_area*np.sum(xi_general*(j+gradient_f),axis=1))/(8*np.pi)
checks['gradient_shift_spin_difference']=float(after-before)
assert abs(after-before)<2e-14
# Non-divergence-free negative control: a latitude-dependent rotation alone
# would miss the issue, so use an explicitly azimuth-dependent multiplier.
bad_xi_phi=(1+.2*s*np.cos(phi))/qweight
boost_phi=s*np.cos(phi)  # f=sin(theta)sin(phi)
bad_shift=float(np.sum(physical_area*bad_xi_phi*boost_phi)/(8*np.pi))
checks['non_divergence_free_negative_control_shift']=bad_shift
checks['negative_control_expected_shift']=.2*radius**2/6
assert abs(bad_shift-.2*radius**2/6)<2e-14

# Same range normalization does not set every nonsymmetric orbit period to2pi.
# For z=a²mu and q_AB=a²[1+.2P2(mu)+.08(1-mu²)cos(2phi)]q_unit,
# xi_phi=1/qweight and the exact orbit period is2pi[1+.2P2(mu)].
period=2*np.pi*(1+.2*(3*mu*mu-1)/2)
mean_period=float(np.sum(wmu*period)/2)
checks.update(mean_orbit_period=mean_period,expected_mean_orbit_period=float(2*np.pi),
    orbit_period_min=float(period.min()),orbit_period_max=float(period.max()))
assert abs(mean_period-2*np.pi)<2e-14
assert np.ptp(period)>.5

report=dict(status='passed-independent-analytic-controls',implementation_module_used=False,
    lmax=lmax,ntheta=24,nphi=48,radius=radius,checks=checks,
    qualification='Analytic factor/sign and constant-normalization controls only; no binary AKV measurement or eigenmode convergence claim.',
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(Path(__file__).parent/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
