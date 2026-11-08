"""Frozen actual C6 sampler, bounded matched coarse/fine export audit.

No custom blending callback, nonlinear solve, or runtime source change.
"""
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',required=True,type=Path)
ap.add_argument('--archive',required=True,type=Path)
ap.add_argument('--output',required=True,type=Path)
args=ap.parse_args();root=args.repository_root.resolve();archive=args.archive.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
started=time.monotonic();sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('Matching frozen native bridge is required')
hispid.build_bridge=lambda **kwargs:(library,metadata['bridge_source_sha256'])
sampler_path=Path(__file__).resolve().parent/'source_snapshot/hyperboloidal_binary_sampler.py'
spec=importlib.util.spec_from_file_location('audited_actual_sampler',sampler_path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
BinaryCTTSampler=module.BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_binary_solver import operator_data
sampler=BinaryCTTSampler.from_archive(archive/'solution.npz',blend_radii=(.41,.49))
hard=BinaryCTTSampler(sampler.problem,sampler.problem.pack(sampler.core_coefficients,sampler.shell_coefficients),blend_radii=None)

def directions(n):
    mu,_=np.polynomial.legendre.leggauss(n);phi=2*np.pi*(np.arange(2*n+1)+.271)/(2*n+1)
    mm,pp=np.meshgrid(mu,phi,indexing='ij')
    return np.stack((mm,np.sqrt(1-mm*mm)*np.cos(pp),np.sqrt(1-mm*mm)*np.sin(pp)),axis=-1).reshape(-1,3)
def selector(points):
    output=[]
    for i in range(0,len(points),128):
        x=points[i:i+128];f=sampler.conformal(x);free=sampler.free_data.sample(x)
        op=CurvedCTTOperator(operator_data(free))
        v=np.column_stack((f['phi'],f['W']));g=np.concatenate((f['grad_phi'][:,None],f['grad_W']),axis=1)
        h=np.concatenate((f['hess_phi'][:,None],f['hess_W']),axis=1)
        H,M=op.physical_constraints(op.residual(v,g,h),f['phi'])
        inv=free['hinv']*(f['omega']**2/f['phi']**4)[:,None,None]
        N=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
        output.append((H,M,N))
    return tuple(np.concatenate([a[k] for a in output]) for k in range(3))
def stats(H,M,N):return dict(H_linf=float(np.max(abs(H))),M_covector_linf=float(np.max(abs(M))),M_norm_linf=float(max(N)))
def fd(callback,x,step):
    results=[cartesian_adm_constraints(callback,x[i:i+16],step) for i in range(0,len(x),16)]
    return tuple(np.concatenate([a[k] for a in results]) for k in ('H','M','M_norm'))
store={}
report=dict(status='actual-C6-sampler-export-diagnostic',archive=str(archive),archive_sha256=hashlib.sha256((archive/'solution.npz').read_bytes()).hexdigest(),
    source_sampler_path=str(sampler_path),original_sampler_path=str(root/'python/hyperboloidal_binary_sampler.py'),
    source_sampler_sha256=hashlib.sha256(sampler_path.read_bytes()).hexdigest(),native_bridge=str(library),
    native_bridge_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),bridge_source_sha256=metadata['bridge_source_sha256'],
    dependency_snapshot=str(archive/'source_snapshot'),configuration=sampler.archive_config,
    sampling_override=dict(blend_radii=[.41,.49]),normalization='Unscaled physical H and momentum metric norm; no mass multiplier.')

from scipy.fft import dct
from hyperboloidal_binary_solver import add_fixed_fields
core=sampler.core;c=sampler.core_coefficients
nt,ne,nm=core.coefficient_shape
axis_radius=core.b*(1+core.t)/(1-core.t)
irs=np.flatnonzero((axis_radius>.36)&(axis_radius<.51))
js=np.r_[np.arange(4),np.arange(ne-4,ne)]
report['selection']=dict(radial_indices=irs.tolist(),axis_radii=axis_radius[irs].tolist(),polar_indices=js.tolist(),polar_eta=core.eta[js].tolist(),nphi=core.nphi,modes=core.modes)

def evaluate_jets(x,jets,free=None):
    free=sampler.core_free_data.sample(x) if free is None else free
    op=CurvedCTTOperator(operator_data(free));v,g,h=add_fixed_fields(jets,free)
    residual=op.residual(v,g,h)
    H,M=op.physical_constraints(residual,v[:,0])
    inv=free['hinv']*(free['omega']**2/v[:,0]**4)[:,None,None]
    N=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
    return dict(H=H,M=M,M_norm=N,raw=residual,op=op,value=v,gradient=g,hessian=h,free=free)
def project(raw,nphi):
    f=np.ones((nphi,nm));phi=2*np.pi*np.arange(nphi)/nphi
    for k,m in enumerate(core.modes[1:],1):f[:,k]=np.sqrt(2)*(np.cos(m*phi) if m>0 else np.sin(-m*phi))
    anchor=raw[:,:,0];coef=np.einsum('pk,ijpc->ijkc',f/nphi,raw-anchor[:,:,None]);coef[:,:,0]+=anchor
    back=np.einsum('pk,ijkc->ijpc',f,coef)
    return coef,back


import copy
from scipy.fft import dct
old=core;new=copy.copy(core);new.constrained_low_modes=True;new.focus_powers=tuple(max(abs(m)-1,1) for m in core.modes);new._initialize_focus_constraints();new._preconditioners={}
xi=(1+core.t)/(1-core.t);D=xi[:,None]**2-core.eta[None,:]**2
raw=c.copy()
for k,(pnew,pold) in enumerate(zip(new.focus_powers,old.focus_powers)):
    raw[:,:,k]*=D[:,:,None]**(pnew-pold)
lifted=raw.copy();defects=[]
sgrid,zgrid=np.meshgrid(core.radial_coordinate,core.polar_coordinate,indexing='ij')
for mode in (0,1,-1):
    k=core.modes.index(mode);order=abs(mode);C=new._focus_functionals[order].reshape(-1,nt*ne)
    lifts=[]
    for end in (-1.,1.):
        L=(1+end*zgrid)/2;lifts.append(((1-sgrid)*L).ravel())
        if order==0:lifts.append((sgrid*(1-sgrid)*L).ravel())
    L=np.array(lifts).T;before=C@raw[:,:,k].reshape(nt*ne,4);amplitudes=np.linalg.solve(C@L,before);correction=L@amplitudes
    lifted[:,:,k]-=correction.reshape(nt,ne,4)
    after=C@lifted[:,:,k].reshape(nt*ne,4)
    defects.append(dict(mode=mode,before=before.tolist(),after=after.tolist(),nodal_lift_linf=float(np.max(abs(correction)))))
report['constraint_lift']=defects
previous=np.load(Path(__file__).parent/'fine01/profiles.npz');x=previous['cross_points'];labels=previous['cross_labels']
results={}
for name,grid,coeff in [('legacy',old,c),('new_raw',new,raw),('new_lifted',new,lifted)]:
    jets=grid.sample(coeff,x);result=evaluate_jets(x,jets);results[name]=result
    report[name]={}
    for label in dict.fromkeys(labels):
        sel=labels==label;ix=np.flatnonzero(sel)[np.argmax(result['M_norm'][sel])]
        report[name][label]=dict(**stats(result['H'][sel],result['M'][sel],result['M_norm'][sel]),M_max_xyz=x[ix].tolist())
    store[name+'_M_norm']=result['M_norm'];store[name+'_H']=result['H'];store[name+'_M']=result['M']
    a=dct(dct(coeff[::-1,::-1],type=2,axis=0),type=2,axis=1)/(nt*ne);a[0]*=.5;a[:,0]*=.5
    report[name]['m1_coefficient_tail']=dict(full_l2=float(np.linalg.norm(a[:,:,1,1:])),radial_last4=float(np.linalg.norm(a[-4:,:,1,1:])),polar_last4=float(np.linalg.norm(a[:,-4:,1,1:])))
# Measure actual total-field shifts on precisely the existing probe set.
report['offgrid_field_change']={}
for name in ['new_raw','new_lifted']:
    report['offgrid_field_change'][name]=dict(phi_linf=float(np.max(abs(results[name]['value'][:,0]-results['legacy']['value'][:,0]))),W_linf=float(np.max(abs(results[name]['value'][:,1:]-results['legacy']['value'][:,1:]))))
# Independent physical observer only at the previously identified legacy
# radial-mid/polar-mid maximum, auto path equals core below the blend.
i=int(np.argmax(results['legacy']['M_norm']));xp=x[i:i+1]
report['legacy_maximum_independent']=dict(point=xp[0].tolist(),steps=[])
for step in [2e-4,1e-4,5e-5,2.5e-5]:
    H,M,N=fd(sampler.physical,xp,step);report['legacy_maximum_independent']['steps'].append(dict(step=step,**stats(H,M,N)))
store.update(points=x,labels=labels)
report['elapsed_seconds']=time.monotonic()-started
report['limits']='Node-preserving numerator re-expression and a documented low-degree focus constraint lift change the off-grid represented field. They are causal controls, not new solved data. No runtime source edit, no solve.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'profiles.npz',**store);(out/'audit_script.py').write_bytes(Path(__file__).read_bytes());print(json.dumps(report,indent=2),flush=True)
