"""Reproduce one frozen Newton step; no nonlinear evolution or parameter sweep."""
import hashlib,json,signal,sys,time
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
archive=root/'build-hyperboloidal/binary-focused-01'
out=Path(__file__).resolve().parent
sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
old_bridge=root/'build-hyperboloidal/hispid-bridge/libhispid-hyperboloidal-f6ba6b67d270ce78.so'
bridge_receipt=json.loads(old_bridge.with_name('f6ba6b67d270ce78.json').read_text())
assert bridge_receipt['sources']==json.loads((archive/'report.json').read_text())['bridge_source_sha256']
hispid.build_bridge=lambda **kw:(old_bridge,bridge_receipt['sources'])
from hyperboloidal_binary_solver import build_binary_problem,add_fixed_fields,outer_chart_jets
from hyperboloidal_solver import PunctureKrylov

started=time.monotonic()
def deadline(*_):
    raise RuntimeError('120 second diagnostic budget exceeded')
signal.signal(signal.SIGALRM,deadline);signal.alarm(120)
saved=json.loads((archive/'report.json').read_text())
record={'archive':str(archive),'frozen_snapshot':str(archive/'source_snapshot'),'max_krylov':100,
        'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (archive/'source_snapshot').glob('*.py')}}
def persist():
    record['elapsed_seconds']=time.monotonic()-started
    (out/'report.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
def emit(key,value):
    record[key]=value;persist();print(json.dumps({key:value}),flush=True)

def location(value,points,problem):
    value=np.asarray(value);index=int(np.argmax(value))
    x=points[index]
    return dict(maximum=float(value[index]),rms=float(np.sqrt(np.mean(value*value))),xyz=x.tolist(),
                radius=float(np.linalg.norm(x)),puncture_distance=float(min(np.linalg.norm(x-[problem.core.b,0,0]),np.linalg.norm(x+[problem.core.b,0,0]))))

try:
    data=np.load(archive/'solution.npz',allow_pickle=False)
    z=np.array(data['solution']);configuration=json.loads(str(data['configuration'].item()))
    p=build_binary_problem(configuration)
    r,f=p.residual(z,return_fields=True);norm=float(np.linalg.norm(r));norminf=float(np.max(abs(r)))
    emit('initial',dict(l2=norm,linf=norminf,archive_l2=saved['history'][0]['residual_l2'],archive_linf=saved['history'][0]['residual_linf']))
    pc=p.radial_preconditioner(z);calls=[0]
    def action(v):
        if time.monotonic()-started>115:deadline()
        calls[0]+=1
        return p.jvp(z,v,f)
    forcing=min(.05,max(1e-9,.01*np.sqrt(norminf)))
    step,info=PunctureKrylov(root/'build-hyperboloidal/libHyperboloidalKrylov.dylib').solve(action,pc.matvec,-r,forcing*norm,100,80)
    js=action(step)
    np.savez_compressed(out/'step.npz',state=z,step=step,residual=r,jvp_step=js,configuration=json.dumps(configuration))
    emit('linear',dict(info,forcing=forcing,true_relative=float(np.linalg.norm(js+r)/norm),
                       normalized_directional_derivative=float(np.sum(r*js)/norm**2),step_l2=float(np.linalg.norm(step)),step_linf=float(np.max(abs(step)))))
    c,s=p.unpack(step)
    cj,sj=p.core.field_jets(c),p.shell.field_jets(s)
    cv,cd,ch=add_fixed_fields(cj,p.cf,homogeneous=True)
    sv,sd,sh=outer_chart_jets(sj,p.sf,p.outer_mask,homogeneous=True)
    metrics={};positive_limit=1e300
    for name,v,d,h,base,op,points,free in [('core',cv,cd,ch,f['cf'],p.cop,p.core.xyz,p.cf),('shell',sv,sd,sh,f['sf'],p.sop,p.shell.xyz,p.sf)]:
        A,_=op.geometry.longitudinal(v[:,1:],d[:,1:],h[:,1:])
        ratio=v[:,0]/base['phi']
        negative=ratio<0
        if np.any(negative):positive_limit=min(positive_limit,float(np.min(-1/ratio[negative])))
        amix=np.einsum('pij,pjk->pik',A-6*ratio[:,None,None]*base['A'],op.geometry.h)
        amix*= (free['omega']**3/base['phi']**6)[:,None,None]
        metrics[name]=dict(delta_phi_over_phi=location(abs(ratio),points,p),
                           delta_W=location(np.linalg.norm(v[:,1:],axis=-1),points,p),
                           delta_Ahat=location(np.linalg.norm(A,axis=(-2,-1)),points,p),
                           delta_physical_A_mixed=location(np.linalg.norm(amix,axis=(-2,-1)),points,p))
    metrics['positive_step_limit']=positive_limit
    metrics['core_mode_coefficient_max']={str(mode):np.max(abs(c[:,:,j]),axis=(0,1)).tolist() for j,mode in enumerate(p.core.modes)}
    metrics['core_mode_physical_amplitude_max']={str(mode):np.max(abs(c[:,:,j])*p.core.mode_factors[:,:,j,None],axis=(0,1)).tolist() for j,mode in enumerate(p.core.modes)}
    metrics['shell_ell_coefficient_max']={str(ell):float(np.max(abs(s[:,p.exterior.ell==ell]))) for ell in range(p.exterior.lmax+1)}
    x=p.core.xyz;eye=np.eye(3);r2=np.sum(x*x,axis=-1)
    basis=[np.broadcast_to(e,x.shape) for e in eye]+[np.cross(np.broadcast_to(e,x.shape),x) for e in eye]+[x]+[2*x*x[:,i,None]-r2[:,None]*eye[i] for i in range(3)]
    matrix=np.stack(basis,axis=-1).reshape(-1,10);target=cv[:,1:].reshape(-1)
    coeff=np.linalg.lstsq(matrix,target,rcond=None)[0]
    metrics['flat_conformal_killing_fit']=dict(coefficients=coeff.tolist(),relative_residual=float(np.linalg.norm(matrix@coeff-target)/np.linalg.norm(target)))
    emit('step_fields',metrics)
    trials=[]
    epsilons=[1.,.1,.01,.001,2**-15,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10]
    for eps in epsilons:
        row={'epsilon':eps}
        try:
            rp=p.residual(z+eps*step)
            row.update(l2=float(np.linalg.norm(rp)),relative_l2=float(np.linalg.norm(rp)/norm),
                       linf=float(np.max(abs(rp))),armijo=bool(np.linalg.norm(rp)<(1-1e-4*eps)*norm),
                       forward_jvp_relative=float(np.linalg.norm((rp-r)/eps-js)/np.linalg.norm(js)))
            try:
                rm=p.residual(z-eps*step)
                row['central_jvp_relative']=float(np.linalg.norm((rp-rm)/(2*eps)-js)/np.linalg.norm(js))
            except ValueError as error:row['minus_rejected']=str(error)
        except ValueError as error:row['rejected']=str(error)
        trials.append(row);record['trials']=trials;persist();print(json.dumps(row),flush=True)
    emit('status','complete')
except Exception as error:
    record['failure']=repr(error);persist();raise
finally:signal.alarm(0)
