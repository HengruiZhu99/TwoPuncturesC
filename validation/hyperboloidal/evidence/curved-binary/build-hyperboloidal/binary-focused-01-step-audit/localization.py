"""Saved-step flat/coupled operator audit; no nonlinear or Krylov solve."""
import json,signal,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigvals,svdvals
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
archive=root/'build-hyperboloidal/binary-focused-01'
sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
saved_metadata=json.loads((archive/'report.json').read_text())
old_bridge=root/'build-hyperboloidal/hispid-bridge/libhispid-hyperboloidal-f6ba6b67d270ce78.so'
bridge_receipt=json.loads(old_bridge.with_name('f6ba6b67d270ce78.json').read_text())
assert bridge_receipt['sources']==saved_metadata['bridge_source_sha256']
hispid.build_bridge=lambda **kw:(old_bridge,bridge_receipt['sources'])
from hyperboloidal_binary_solver import build_binary_problem,add_fixed_fields,outer_chart_jets
started=time.monotonic()
def deadline(*_):raise RuntimeError('90 second saved-step audit budget exceeded')
signal.signal(signal.SIGALRM,deadline);signal.alarm(90)
print('loading saved state',flush=True)
data=np.load(out/'step.npz',allow_pickle=False);z,step=data['state'],data['step']
p=build_binary_problem(json.loads(str(data['configuration'].item())))
print('problem built',flush=True)
r,f=p.residual(z,return_fields=True);c,s=p.unpack(step)
print('residual evaluated',flush=True)
cj,sj=p.core.field_jets(c),p.shell.field_jets(s)
cv,cd,ch=add_fixed_fields(cj,p.cf,True);sv,sd,sh=outer_chart_jets(sj,p.sf,p.outer_mask,True)
report={}
def save():
 report['seconds']=time.monotonic()-started
 (out/'linear_localization.json').write_text(json.dumps(report,indent=2)+'\n')
def norms(x):return dict(l2=float(np.linalg.norm(x)),linf=float(np.max(abs(x))))
def flat(dd):return np.trace(dd,axis1=-2,axis2=-1)+np.einsum('pjij->pi',dd)/3

cr=np.zeros_like(cv);sr=np.zeros_like(sv);cr[:,1:]=flat(ch[:,1:]);sr[:,1:]=flat(sh[:,1:])
cb=p._core_boundary(cr,c,s)
rc=p.core.project(cb)*p.cweights
rs=p.exterior.project(sr.reshape(p.exterior.nr,p.exterior.na,4));rs=p._shell_boundary(rs,c,s)*p.sweights
flat_global=p.pack(rc,rs)
vectorc=c.copy();vectors=s.copy();vectorc[...,0]=0;vectors[...,0]=0
scalarc=c.copy();scalars=s.copy();scalarc[...,1:]=0;scalars[...,1:]=0
Jvector=p.jvp(z,p.pack(vectorc,vectors),f);Jscalar=p.jvp(z,p.pack(scalarc,scalars),f)
print('flat and split actions evaluated',flush=True)
amplitude=max(np.max(np.linalg.norm(cv[:,1:],axis=-1)),np.max(np.linalg.norm(sv[:,1:],axis=-1)))
report['saved_step_operator']=dict(curved_total=norms(data['jvp_step']),curved_vector=norms(Jvector),curved_scalar=norms(Jscalar),
 flat_vector_plus_same_interfaces=norms(flat_global),physical_W_amplitude=float(amplitude),
 flat_normalized_l2=float(np.linalg.norm(flat_global)/amplitude),curved_vector_normalized_l2=float(np.linalg.norm(Jvector)/amplitude),
 core_flat_unweighted=norms(cr[:-p.core.point_shape[1]*p.core.nphi,1:]),shell_flat_unweighted=norms(sr[p.spde,1:]))
raw_curved=p.cop.jvp(f['cv'],f['cd'],f['ch'],cv,cd,ch,fields=f['cf'])
weighted=raw_curved.reshape(p.core.point_shape+(4,))*p.cweights
retained=p.core.inverse_project(p.core.project(weighted.reshape(-1,4))).reshape(p.core.point_shape+(4,))
mask=p.cpde
report['core_projected_vs_pointwise']=dict(weighted_all=norms(weighted[mask]),weighted_retained=norms(retained[mask]),
 weighted_discarded=norms((weighted-retained)[mask]),discarded_fraction=float(np.linalg.norm((weighted-retained)[mask])/np.linalg.norm(weighted[mask])))
power={}
for m in range(p.core.nphi//2+1):
 co=np.ones(p.core.nphi) if m==0 else np.sqrt(2)*np.cos(m*p.core.phi)
 si=np.zeros(p.core.nphi) if m==0 else np.sqrt(2)*np.sin(m*p.core.phi)
 ac=np.einsum('k,ijkc->ijc',co/p.core.nphi,weighted);bs=np.einsum('k,ijkc->ijc',si/p.core.nphi,weighted)
 power[str(m)]=np.sqrt(np.sum(ac[:-1]**2+bs[:-1]**2,axis=(0,1))).tolist()
report['core_weighted_jvp_azimuth_l2']=power;save()

g=p.core;nt,ne,_=g.coefficient_shape;N=nt*ne;inner=(nt-1)*ne
# Eliminate P_last using exact P(s=1,eta)=0. Every eta line has its own
# boundary condition; this leaves only PDE rows in the eigenproblem.
extension=np.zeros((N,inner));extension[:inner]=np.eye(inner)
for j in range(ne):
 extension[inner+j,np.arange(nt-1)*ne+j]=-g.outer_weights[:-1]/g.outer_weights[-1]
xi=(1+g.t)/(1-g.t)
D=g.b**2*(xi[:,None]**2-g.eta[None,:]**2)
blocks={}
for m in range(5):
 radial=(g.t*(1-g.t)**2)[:,None]*g.Dtt+((m+1)*(1-g.t)**2)[:,None]*g.Dt
 polar=(1-g.eta*g.eta)[:,None]*g.Dee-(2*(m+1)*g.eta)[:,None]*g.De
 B=np.kron(radial,np.eye(ne))+np.kron(np.eye(nt),polar)-m*(m+1)*np.eye(N)
 reduced=np.einsum('ij,jk->ik',B[:inner],extension,optimize=True)/D.reshape(-1)[:inner,None]
 ev=eigvals(reduced,check_finite=False);order=np.argsort(abs(ev))
 block=dict(nearest_eigenvalues=[[float(ev[k].real),float(ev[k].imag)] for k in order[:6]],
            positive_real_count=int(np.sum(ev.real>1e-7)),max_real=float(ev.real.max()),min_abs=float(abs(ev).min()))
 if m in (0,4):
  # q similarity changes conditioning but not eigenvalues. Test physical
  # nodal Fourier variables with the same positive meridional equation
  # weights used for the vector solve, then natural unweighted variables.
  q=g.mode_factors[:,:,g.modes.index(m)].reshape(-1)[:inner]
  physical=q[:,None]*reduced/q[None,:]
  natural=svdvals(physical,check_finite=False)
  weights=p.cweights[:-1,:,0,1].reshape(-1)
  scaled=svdvals(weights[:,None]*physical,check_finite=False)
  block['physical_variable_singular_extremes']=[float(natural[0]),float(natural[-1])]
  block['fixed_weighted_singular_extremes']=[float(scaled[0]),float(scaled[-1])]
 blocks[str(m)]=block;report['core_scalar_laplacian_dirichlet_blocks']=blocks;save();print(json.dumps({str(m):block}),flush=True)
signal.alarm(0)
