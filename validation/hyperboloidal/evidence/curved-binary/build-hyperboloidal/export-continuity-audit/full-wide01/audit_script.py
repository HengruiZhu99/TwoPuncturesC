"""Audit the actual hard export switch and one explicit total-field blend.

No source edits or nonlinear solve. The optional blend is a different
represented physical field, not a repair accepted without constraint checks.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import betainc

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',type=Path,required=True)
ap.add_argument('--archive',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--blend-hi',type=float,default=.49)
args=ap.parse_args();root=args.repository_root.resolve();archive=args.archive.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('No matching frozen native bridge')
hispid.build_bridge=lambda **kw:(library,metadata['bridge_source_sha256'])
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_binary_solver import operator_data
start=time.monotonic();sampler=BinaryCTTSampler.from_archive(archive/'solution.npz');lo,hi=.41,args.blend_hi
if not .4<lo<hi<.5:raise ValueError('blend must remain strictly inside existing overlap')
def directions(n):
    mu,_=np.polynomial.legendre.leggauss(n);phi=2*np.pi*(np.arange(2*n+1)+.271)/(2*n+1)
    mm,pp=np.meshgrid(mu,phi,indexing='ij')
    return np.stack((mm,np.sqrt(1-mm*mm)*np.cos(pp),np.sqrt(1-mm*mm)*np.sin(pp)),axis=-1).reshape(-1,3)
def physical(field):
    psi=field['phi']/np.sqrt(field['omega']);gamma=psi[:,None,None]**4*field['h']
    Acov=np.einsum('nia,njb,nab->nij',field['h'],field['h'],field['Ahat'])
    return dict(gamma=gamma,K_cov=Acov/psi[:,None,None]**2+gamma*field['K'][:,None,None]/3)
def blend_fields(x):
    x=np.asarray(x);radius=np.linalg.norm(x,axis=1);active=(radius>lo)&(radius<hi)
    # Outside the overlap choose the appropriate smooth patch, not the old
    # automatic switch (the shorter control may finish before r=.46).
    choose=np.where(radius<=lo,'core','shell');result=None
    for patch in ('core','shell'):
        ids=np.flatnonzero((choose==patch)&~active)
        if not len(ids):continue
        f=sampler.conformal(x[ids],patch=patch)
        if result is None:result={key:np.empty((len(x),)+v.shape[1:]) for key,v in f.items()}
        for key,value in f.items():result[key][ids]=value
    ids=np.flatnonzero(active)
    if len(ids):
        y=x[ids];r=radius[ids];n=y/r[:,None]
        c=sampler.conformal(y,patch='core');s=sampler.conformal(y,patch='shell')
        if result is None:result={key:np.empty((len(x),)+v.shape[1:]) for key,v in c.items()}
        for key,value in c.items():result[key][ids]=value
        z=(r-lo)/(hi-lo);w=betainc(7,7,z)
        wp=12012*z**6*(1-z)**6/(hi-lo)
        wpp=72072*z**5*(1-z)**5*(1-2*z)/(hi-lo)**2
        dw=wp[:,None]*n
        ddw=wpp[:,None,None]*n[:,:,None]*n[:,None,:]+(wp/r)[:,None,None]*(np.eye(3)-n[:,:,None]*n[:,None,:])
        for value,grad,hess in [('phi','grad_phi','hess_phi'),('W','grad_W','hess_W')]:
            vector=value=='W';v=c[value];d=c[grad];h=c[hess];delta=s[value]-v;dg=s[grad]-d
            if vector:
                result[value][ids]=v+w[:,None]*delta
                result[grad][ids]=d+w[:,None,None]*dg+delta[:,:,None]*dw[:,None,:]
                result[hess][ids]=h+w[:,None,None,None]*(s[hess]-h)+delta[:,:,None,None]*ddw[:,None,:,:]
                result[hess][ids]+=dg[:,:,:,None]*dw[:,None,None,:]+dg[:,:,None,:]*dw[:,None,:,None]
            else:
                result[value][ids]=v+w*delta
                result[grad][ids]=d+w[:,None]*dg+delta[:,None]*dw
                result[hess][ids]=h+w[:,None,None]*(s[hess]-h)+delta[:,None,None]*ddw+dg[:,:,None]*dw[:,None,:]+dg[:,None,:]*dw[:,:,None]
        # Reconstruct A from L_h of the blended TOTAL contravariant W.
        # Never blend A or physical K independently.
        free=sampler.free_data.sample(y);h,dh,inv=free['h'],free['dh'],free['hinv']
        W,gW=result['W'][ids],result['grad_W'][ids]
        div=np.trace(gW,axis1=-2,axis2=-1)+.5*np.einsum('nij,njik,nk->n',inv,dh,W)
        Lcov=np.einsum('nk,nijk->nij',W,dh)+np.einsum('nik,nkj->nij',h,gW)+np.einsum('njk,nki->nij',h,gW)-(2/3)*h*div[:,None,None]
        result['Ahat'][ids]=free['M_up']+np.einsum('nia,njb,nab->nij',inv,inv,Lcov)
    return result
def blend_physical(x):return physical(blend_fields(x))
def selector(x,kind):
    field=blend_fields(x) if kind=='blend' else sampler.conformal(x,patch=kind)
    free=sampler.free_data.sample(x);op=CurvedCTTOperator(operator_data(free))
    v=np.column_stack((field['phi'],field['W']));g=np.concatenate((field['grad_phi'][:,None],field['grad_W']),axis=1)
    h=np.concatenate((field['hess_phi'][:,None],field['hess_W']),axis=1)
    rr=op.residual(v,g,h);H,M=op.physical_constraints(rr,field['phi'])
    inv=free['hinv']*(field['omega']**2/field['phi']**4)[:,None,None]
    norm=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
    return H,M,norm

report=dict(status='full-wide-C6-export-diagnostic-no-global-qualification',archive=str(archive),native_bridge=str(library),
    archive_sha256=hashlib.sha256((archive/'solution.npz').read_bytes()).hexdigest(),switch_radius=sampler.switch_radius,
    blend_interval=[lo,hi],blend_weight='beta(7,7) C6 smoothstep with exact Cartesian derivative product rules',
    normalization='Raw unscaled physical H and covector momentum metric norm. No mass multiplier.',
    method='Dense exact-jet residual selectors followed by independent gamma/K-only Cartesian ADM FD4 at all distinct stratified positions, all 87 fixed probes, endpoint directions, and selected band extrema. No patch bypass in blend observer.')
store={}
def batch_selector(x):
    blocks=[selector(x[i:i+256],'blend') for i in range(0,len(x),256)]
    return tuple(np.concatenate([b[j] for b in blocks]) for j in range(3))
def stats(H,M,N):return dict(H_linf=float(np.max(abs(H))),M_covector_linf=float(np.max(abs(M))),M_norm_linf=float(np.max(N)))
def observer(points,steps,label):
    Hs=[];Ms=[];Ns=[];rows=[]
    sh,sm,sn=batch_selector(points)
    for k,spacings in enumerate(steps):
        dd=[cartesian_adm_constraints(blend_physical,points[i:i+16],spacings[i:i+16]) for i in range(0,len(points),16)]
        H,M,N=(np.concatenate([d[key] for d in dd]) for key in ('H','M','M_norm'))
        Hs.append(H);Ms.append(M);Ns.append(N)
        row=dict(step_index=k,actual_step_min=float(min(spacings)),actual_step_max=float(max(spacings)),**stats(H,M,N),
                 H_minus_selector_linf=float(np.max(abs(H-sh))),M_minus_selector_linf=float(np.max(abs(M-sm))))
        if k:row.update(H_previous_step_difference_linf=float(np.max(abs(H-Hs[-2]))),M_previous_step_difference_linf=float(np.max(abs(M-Ms[-2]))))
        rows.append(row);print(json.dumps(dict(stage=label,**row)),flush=True)
        (out/'progress.json').write_text(json.dumps(dict(stage=label,rows=rows,seconds=time.monotonic()-start),indent=2)+'\n')
    store.update({label+'_points':points,label+'_steps':steps,label+'_H':np.array(Hs),label+'_M':np.array(Ms),label+'_M_norm':np.array(Ns),label+'_selector_H':sh,label+'_selector_M':sm,label+'_selector_M_norm':sn})
    return dict(point_count=len(points),selector=stats(sh,sm,sn),observer=rows)
fixed=np.load(archive/'independent-validation-01/profiles.npz')
x=fixed['physical_points'];steps=fixed['physical_actual_steps']
report['fixed87']=observer(x,steps,'fixed87')
report['fixed87']['original_hard_branchwise_finest']=stats(fixed['physical_H'][-1],fixed['physical_M'][-1],fixed['physical_M_norm'][-1])
scan=np.load(archive/'stratified-scan-01/profiles.npz')
x=np.unique(scan['scan_points'],axis=0)
r=np.linalg.norm(x,axis=1)
nearest=np.min(np.stack([np.linalg.norm(x-p['center'],axis=1) for p in sampler.free_data.punctures]),axis=0)
length=np.minimum(nearest,1-r)
# Outside the blending interval only, stay within each shell polynomial piece.
# Inside the interval and at the two C6 endpoints stencils explicitly cross.
sel=r>hi+.001
margin=np.min(abs(r[:,None]-sampler.exterior.radial_bounds[None,:]),axis=1)
length[sel]=np.minimum(length[sel],margin[sel])
steps=np.array([v*np.minimum(1.,length/.01) for v in [2e-4,1e-4,5e-5,2.5e-5]])
report['stratified']=observer(x,steps,'stratified')
# Dense 41-radial by 406-direction band scan, endpoint-inclusive.
d=directions(14);r=np.linspace(lo,hi,41);x=(r[:,None,None]*d[None,:,:]).reshape(-1,3)
H,M,N=batch_selector(x);store.update(band_points=x,band_H=H,band_M=M,band_M_norm=N)
indices=[]
for rank in (np.argsort(-abs(H)),np.argsort(-N)):
    found=0
    for i in rank:
        if not indices or np.min(np.linalg.norm(x[indices]-x[i],axis=1))>.005:
            indices.append(int(i));found+=1
        if found==6:break
report['band_selector']=dict(points=len(x),radii=len(r),directions=len(d),**stats(H,M,N),
        H_max_xyz=x[np.argmax(abs(H))].tolist(),M_max_xyz=x[np.argmax(N)].tolist())
print(json.dumps(dict(stage='band_selector',**report['band_selector'])),flush=True)
# Include all 406 directions on both endpoints, so FD stencils cross the
# endpoints rather than silently selecting an explicit underlying patch.
obs=np.concatenate((lo*d,hi*d,x[indices]))
steps=np.broadcast_to(np.array([2e-4,1e-4,5e-5,2.5e-5])[:,None],(4,len(obs))).copy()
report['endpoints_and_band_extrema']=observer(obs,steps,'endpoints_and_band_extrema')
report['endpoints_and_band_extrema'].update(endpoint_points=2*len(d),interior_extrema_indices=indices,interior_extrema_xyz=x[indices].tolist())
report['elapsed_seconds']=time.monotonic()-start
report['limits']='Finite scans and FD consistency are not global error bounds or a resolution-convergence result. The C6 blend changes the represented field and is explicitly tested as such. Every auto observation uses the blend including its endpoints, with no explicit-patch hiding.'
report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
np.savez_compressed(out/'profiles.npz',**store)
(out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(stage='complete',seconds=report['elapsed_seconds'])),flush=True)
