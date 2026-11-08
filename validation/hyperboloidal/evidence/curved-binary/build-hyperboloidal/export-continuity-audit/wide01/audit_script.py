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

report=dict(status='export-continuity-diagnostic-no-acceptance',archive=str(archive),native_bridge=str(library),
    archive_sha256=hashlib.sha256((archive/'solution.npz').read_bytes()).hexdigest(),switch_radius=sampler.switch_radius,
    blend_interval=[lo,hi],blend_weight='beta(7,7) C6 smoothstep, exact first/second Cartesian product rules',
    normalization='All H and momentum norm statistics are unscaled physical units; no M0^2 multiplier.',radii=[])
stored={}
for r in [.41,.42,.44,.45,.46,.47,.48,.49]:
    d=directions(36 if r==.46 else 18);x=r*d
    c=sampler.conformal(x,patch='core');s=sampler.conformal(x,patch='shell')
    jump={k:s[k]-c[k] for k in ('phi','grad_phi','hess_phi','W','grad_W','hess_W')}
    normal_phi=np.einsum('ni,ni->n',jump['grad_phi'],d)
    normal_W=np.einsum('nci,ni->nc',jump['grad_W'],d)
    radial_hphi=np.einsum('nij,ni,nj->n',jump['hess_phi'],d,d)
    radial_hW=np.einsum('ncij,ni,nj->nc',jump['hess_W'],d,d)
    pc,ps=physical(c),physical(s)
    row=dict(radius=r,angular_points=len(x),**{k+'_jump_linf':float(np.max(abs(v))) for k,v in jump.items()},
        radial_dphi_jump_linf=float(np.max(abs(normal_phi))),radial_dW_jump_linf=float(np.max(abs(normal_W))),
        radial_ddphi_jump_linf=float(np.max(abs(radial_hphi))),radial_ddW_jump_linf=float(np.max(abs(radial_hW))),
        gamma_jump_linf=float(np.max(abs(ps['gamma']-pc['gamma']))),Kcov_jump_linf=float(np.max(abs(ps['K_cov']-pc['K_cov']))),
        relative_gamma_frobenius_jump=float(np.max(np.linalg.norm(ps['gamma']-pc['gamma'],axis=(1,2))/np.linalg.norm(pc['gamma'],axis=(1,2)))),constraints={})
    for kind in ('core','shell','blend'):
        H,M,norm=selector(x,kind);row['constraints'][kind]=dict(H_linf=float(np.max(abs(H))),M_norm_linf=float(norm.max()))
    report['radii'].append(row)
    if r==.46:stored.update(switch_points=x,**{'jump_'+k:v for k,v in jump.items()})
(out/'trace-report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(stage='traces',switch=next(r for r in report['radii'] if r['radius']==.46),blend_interval=[lo,hi]),indent=2),flush=True)

# Pick distinct high-jump directions without assuming symmetry.
x=stored['switch_points'];metrics=[abs(stored['jump_phi']),np.max(abs(stored['jump_W']),axis=1),np.max(abs(stored['jump_grad_phi']),axis=1),np.max(abs(stored['jump_grad_W']),axis=(1,2))]
indices=[]
for metric in metrics:
    for i in np.argsort(-metric):
        if not indices or np.min(np.linalg.norm(x[indices]-x[i],axis=1))>.025:
            indices.append(int(i));break
indices += [0,len(x)//4,len(x)//2,3*len(x)//4]
indices=np.unique(indices);observe=x[indices]
callbacks={'hard':sampler.physical,'core':lambda y:sampler.physical(y,patch='core'),
           'shell':lambda y:sampler.physical(y,patch='shell'),'blend':blend_physical}
report['crossing_observer']=dict(points=observe.tolist(),steps=[])
observations={kind:[] for kind in callbacks}
for step in (2e-4,1e-4,5e-5,2.5e-5):
    row=dict(step=step)
    for kind,callback in callbacks.items():
        data=cartesian_adm_constraints(callback,observe,step);observations[kind].append(data)
        row[kind]=dict(H_linf=float(np.max(abs(data['H']))),M_norm_linf=float(data['M_norm'].max()))
    report['crossing_observer']['steps'].append(row);print(json.dumps(dict(stage='crossing',**row)),flush=True)

# Check blending in the interval, not only at the old switch. Separate
# Cartesian ADM finite differences from exact-jet operator selectors.
d=observe/np.linalg.norm(observe,axis=1)[:,None]
test_r=np.array([lo+.15*(hi-lo),(lo+hi)/2,hi-.15*(hi-lo)])
interior=(test_r[:,None,None]*d[None,:,:]).reshape(-1,3)
report['blend_interior_observer']=dict(radii=test_r.tolist(),steps=[])
for step in (1e-4,5e-5,2.5e-5):
    data=cartesian_adm_constraints(blend_physical,interior,step);H,M,norm=selector(interior,'blend')
    report['blend_interior_observer']['steps'].append(dict(step=step,H_linf=float(np.max(abs(data['H']))),M_norm_linf=float(data['M_norm'].max()),
        H_minus_selector_linf=float(np.max(abs(data['H']-H))),M_minus_selector_linf=float(np.max(abs(data['M']-M)))))
report['seconds']=time.monotonic()-start
report['interpretation']='Hard-switch jumps are finite represented-field limits, so this export is not continuous at finite resolution. A C6 total-field blend defines a different field with gamma C6 and Kcov at least C5 across blend endpoints, provided each branch is smooth there; constraint acceptance must be checked separately. Finite angular scans are not global bounds.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
(out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
np.savez_compressed(out/'profiles.npz',**stored,observer_points=observe,
    **{kind+'_'+key:np.asarray([v[key] for v in values]) for kind,values in observations.items() for key in ('H','M','M_norm')})
print(json.dumps(dict(stage='finished',seconds=report['seconds'])),flush=True)
