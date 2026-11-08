"""Bounded fixed-state representation control for the Liu vector cusp.

No solve, free-data change, or acceptance claim. The frozen representation
is changed by exact T(c)-I[T(c)], using the original narrow C6 window.
"""
import argparse,ast,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import dctn
from scipy.special import betainc

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',type=Path,required=True)
ap.add_argument('--archive',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
args=ap.parse_args();root=args.repository_root.resolve();archive=args.archive.resolve();out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('No matching native bridge')
hispid.build_bridge=lambda **kw:(library,metadata['bridge_source_sha256'])
from hyperboloidal_binary_solver import build_binary_problem,operator_data,add_fixed_fields
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved import CurvedCTTOperator

# Load only the reviewed exact derivative function, without importing the
# diagnostic module's live provider imports over this frozen source tree.
helper=out/'jet_helper_snapshot.py'
if not helper.exists():
    helper.write_bytes((root/'validation/hyperboloidal/audit_puncture_completion.py').read_bytes())
tree=ast.parse(helper.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='radial_vector_jets')
namespace={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(helper),'exec'),namespace)
radial_vector_jets=namespace['radial_vector_jets']
start=time.monotonic();z=np.load(archive/'solution.npz',allow_pickle=False)
p=build_binary_problem(json.loads(str(z['configuration'].item())));c,s=p.unpack(z['solution']);g=p.core
sampler=BinaryCTTSampler(p,z['solution']);nt,ne,nm,_=c.shape
def transform(v):
    a=dctn(v[::-1,::-1],type=2,axes=(0,1))/(nt*ne);a[0]*=.5;a[:,0]*=.5;return a
def focus(v):
    coeff=transform(v)[:,:,0]
    return np.array([np.einsum('i,j,ijc->c',(-1.)**np.arange(nt),np.sign(q['center'][0])**np.arange(ne),coeff)
                     for q in p.free_data.punctures])
def norm(v):return float(np.linalg.norm(v.ravel()))

window=(.005,.012)
def completion(x,constants):
    x=np.asarray(x);vals=np.zeros_like(x);grad=np.zeros((len(x),3,3));hess=np.zeros((len(x),3,3,3))
    for q,P in zip(p.free_data.punctures,constants):
        dx=x-np.asarray(q['center']);r=np.linalg.norm(dx,axis=1);act=(r<window[1])&(r>0)
        y,rr=dx[act],r[act]
        if not len(rr):continue
        zz=np.clip((rr-window[0])/(window[1]-window[0]),0,1);width=window[1]-window[0]
        eta=1-betainc(7,7,zz);ep=-12012*zz**6*(1-zz)**6/width
        epp=-72072*zz**5*(1-zz)**5*(1-2*zz)/width**2
        a=-.5*q['liu_metric_linear']
        jets=radial_vector_jets(y,P,a*rr*eta,a*(eta+rr*ep),a*(2*ep+rr*epp))
        vals[act]+=jets[0];grad[act]+=jets[1];hess[act]+=jets[2]
    return dict(values=vals,gradient=grad,hessian=hess)

constants=focus(c[...,1:]);raw=completion(g.xyz,constants);tc=g.fit_values(raw['values'])
relabel=c.copy();relabel[...,1:]-=tc
shift=focus(relabel[...,1:])-constants

# Expose the six-dimensional focus feedback. This algebraic control removes
# the spurious focus shift of a naive finite-grid relabeling; no PDE solve.
feedback=np.empty((6,6));templates=[]
for k in range(6):
    unit=np.zeros((2,3));unit.ravel()[k]=1
    t=g.fit_values(completion(g.xyz,unit)['values']);templates.append(t)
    feedback[:,k]=focus(t).ravel()
selfconsistent=np.linalg.solve(np.eye(6)+feedback,constants.ravel()).reshape(2,3)
st=np.einsum('k,kijmc->ijmc',selfconsistent.ravel(),np.asarray(templates))
relabel_self=c.copy();relabel_self[...,1:]-=st

cc=transform(c[...,1:]);tt=transform(tc);report=dict(archive=str(archive),native_library=str(library),
 status='fixed-state-representation-diagnostic-only-no-solve',window=list(window),configuration=metadata['configuration'],
 exact_jet_helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
 exact_jet_function_ast_sha256=hashlib.sha256(ast.dump(fn,include_attributes=False).encode()).hexdigest(),
 focus_constants=constants.tolist(),focus_shift_from_fixed_c_relabel=shift.tolist(),
 focus_feedback_matrix=feedback.tolist(),focus_feedback_condition=float(np.linalg.cond(np.eye(6)+feedback)),
 selfconsistent_constants=selfconsistent.tolist(),
 selfconsistent_focus_identity_linf=float(np.max(abs(focus(relabel_self[...,1:])-selfconsistent))),
 fields=['Wx','Wy','Wz'],bands={})
for name,axis,count in [('radial_last4',0,4),('radial_last20pct',0,nt-int(.8*nt)),('polar_last4',1,4),('polar_last20pct',1,ne-int(.8*ne))]:
    sl=[slice(None)]*4;sl[axis]=slice(-count,None);sl=tuple(sl)
    x,y=cc[sl],tt[sl]
    axes=tuple(range(3));nx=np.sqrt(np.sum(x*x,axis=axes));ny=np.sqrt(np.sum(y*y,axis=axes))
    report['bands'][name]=dict(before=nx.tolist(),after=np.sqrt(np.sum((x-y)**2,axis=axes)).tolist(),
        ratio=(np.sqrt(np.sum((x-y)**2,axis=axes))/np.maximum(nx,1e-300)).tolist(),
        correlation=(np.sum(x*y,axis=axes)/np.maximum(nx*ny,1e-300)).tolist())

def measure(points,patches):
    output={k:np.empty(len(points)) for k in ('H_old','Mnorm_old','H_fixed_c','Mnorm_fixed_c','H_selfconsistent','Mnorm_selfconsistent')}
    corrections=np.zeros((len(points),3))
    for patch in ('core','shell'):
        ids=np.flatnonzero(patches==patch)
        if not len(ids):continue
        x=points[ids];f=p.free_data.sample(x);op=CurvedCTTOperator(operator_data(f));field=sampler.conformal(x,patch=patch)
        vv=np.column_stack((field['phi'],field['W']));gg=np.concatenate((field['grad_phi'][:,None],field['grad_W']),axis=1)
        hh=np.concatenate((field['hess_phi'][:,None],field['hess_W']),axis=1)
        for label,constants_here,coeff in [('old',None,None),('fixed_c',constants,tc),('selfconsistent',selfconsistent,st)]:
            v,d,h=vv.copy(),gg.copy(),hh.copy()
            if patch=='core' and constants_here is not None:
                exact=completion(x,constants_here);interp=g.sample(coeff,x)
                v[:,1:]+=exact['values']-interp['values'];d[:,1:]+=exact['gradient']-interp['gradient'];h[:,1:]+=exact['hessian']-interp['hessian']
                if label=='fixed_c':corrections[ids]=exact['values']-interp['values']
            rr=op.residual(v,d,h);H,M=op.physical_constraints(rr,v[:,0])
            inv=f['hinv']*(f['omega']**2/v[:,0]**4)[:,None,None]
            mn=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
            output['H_'+label][ids]=H;output['Mnorm_'+label][ids]=mn
    return output,corrections

saved=np.load(archive/'independent-validation-01/profiles.npz',allow_pickle=False)
fixed_points=saved['physical_points'];fixed_patches=np.where(np.linalg.norm(fixed_points,axis=1)<sampler.switch_radius,'core','shell')
fixed,change=measure(fixed_points,fixed_patches)
rank=np.argsort(-fixed['Mnorm_old'])[:12]
report['fixed_points']=dict(npoints=len(fixed_points),maxima={k:float(np.max(abs(v))) for k,v in fixed.items()},
    worst_original=[dict(index=int(i),xyz=fixed_points[i].tolist(),region=str(saved['physical_region_labels'][i]),
        radius_from_nearest_focus=float(min(np.linalg.norm(fixed_points[i]-q['center']) for q in p.free_data.punctures)),
        **{k:float(v[i]) for k,v in fixed.items()}) for i in rank],
    old_selector_vs_saved_ADM_finest_Mnorm_linf=float(np.max(abs(fixed['Mnorm_old']-saved['physical_M_norm'][-1]))),
    relabel_value_change_linf=float(np.max(abs(change))))

scan=np.load(archive/'stratified-scan-01/profiles.npz',allow_pickle=False)
spoints=scan['scan_points'];spatches=scan['scan_patches'];dense,densechange=measure(spoints,spatches)
auto=scan['selected_by_automatic_composite']
report['dense_points']=dict(nrecords=len(spoints),all_patch_maxima={k:float(np.max(abs(v))) for k,v in dense.items()},
    automatic_composite_maxima={k:float(np.max(abs(v[auto]))) for k,v in dense.items()},
    old_selector_reproduction_linf=float(np.max(abs(dense['Mnorm_old']-scan['selector_M_norm']))),
    relabel_value_change_linf=float(np.max(abs(densechange))))
report['momentum_by_puncture_radius']={}
for label,points,values in [('fixed',fixed_points,fixed),('dense',spoints,dense)]:
    radius=np.min([np.linalg.norm(points-q['center'],axis=1) for q in p.free_data.punctures],axis=0)
    rows=[]
    for lo,hi in ((0,.001),(.001,.005),(.005,.012),(.012,.015),(.015,.04),(.04,2)):
        mask=(radius>=lo)&(radius<hi)
        if np.any(mask):rows.append(dict(bounds=[lo,hi],npoints=int(mask.sum()),
            **{k:float(np.max(v[mask])) for k,v in values.items() if k.startswith('Mnorm')}))
    report['momentum_by_puncture_radius'][label]=rows
report['tails_by_azimuthal_mode']={}
for label,sl in [('radial_last4',(slice(-4,None),slice(None))),('polar_last4',(slice(None),slice(-4,None)))]:
    x,y=cc[sl],tt[sl]
    report['tails_by_azimuthal_mode'][label]=[
        dict(mode=int(m),before=np.sqrt(np.sum(x[:,:,k]**2,axis=(0,1))).tolist(),
             after=np.sqrt(np.sum((x[:,:,k]-y[:,:,k])**2,axis=(0,1))).tolist())
        for k,m in enumerate(g.modes)]

# Finite-radius limits distinguish the intended zero exact T limit from
# the spurious interpolant's nonzero extrapolated focus value.
directions=np.array([[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1],[1,1,1]],float)
directions/=np.linalg.norm(directions,axis=1)[:,None]
probes=[]
for k,q in enumerate(p.free_data.punctures):
    for rho in (1e-3,1e-4,1e-5,1e-6):
        x=np.asarray(q['center'])+rho*directions
        old=g.sample(c[...,1:],x)['values'];new=g.sample(relabel[...,1:],x)['values']+completion(x,constants)['values']
        probes.append(dict(focus=k,rho=rho,old_mean=old.mean(axis=0).tolist(),new_mean=new.mean(axis=0).tolist(),
            old_directional_spread=np.ptp(old,axis=0).tolist(),new_directional_spread=np.ptp(new,axis=0).tolist()))
report['focus_limit_probes']=probes
report['seconds']=time.monotonic()-start
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(out/'profiles.npz',fixed_points=fixed_points,**{'fixed_'+k:v for k,v in fixed.items()},
    scan_points=spoints,scan_patches=spatches,**{'scan_'+k:v for k,v in dense.items()},
    core_vector_chebyshev=cc,completion_chebyshev=tt,feedback=feedback)
print(json.dumps(report,indent=2))
