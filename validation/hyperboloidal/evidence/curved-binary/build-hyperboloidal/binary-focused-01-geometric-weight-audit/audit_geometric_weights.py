"""ONE frozen Newton linear solve: change only core equation row weights.

Loads the original Python snapshot and the matching cached native seed
library. No main solver/provider files or accepted nonlinear state change.
"""
from pathlib import Path
import hashlib,json,signal,sys,time
import numpy as np

root=Path(__file__).resolve().parents[2]
archive=root/'build-hyperboloidal/binary-focused-01'
out=Path(__file__).resolve().parent
if (out/'report.json').exists():raise FileExistsError('refusing to overwrite diagnostic')
started=time.monotonic()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
saved=json.loads((archive/'report.json').read_text())
snapshot=archive/'source_snapshot'
for name,expected in saved['implementation_sha256'].items():
    if digest(snapshot/name)!=expected:raise RuntimeError('frozen Python source mismatch: '+name)
manifests=root/'build-hyperboloidal/hispid-bridge'
matching=[]
for path in manifests.glob('*.json'):
    data=json.loads(path.read_text())
    library=path.with_name('libhispid-hyperboloidal-'+path.stem+'.so')
    if data.get('sources')==saved['bridge_source_sha256'] and library.exists():matching.append((path,library))
if len(matching)!=1:raise RuntimeError('need one exact cached native seed build')
bridge_manifest,bridge=matching[0]
krylov=root/'build-hyperboloidal/libHyperboloidalKrylov.dylib'
if digest(krylov)!=saved['native_krylov_sha256']:raise RuntimeError('native Krylov identity mismatch')
sys.path.insert(0,str(snapshot))
import hyperboloidal_hispid as hispid
hispid.build_bridge=lambda **kwargs:(bridge,dict(saved['bridge_source_sha256']))
from hyperboloidal_binary_solver import build_binary_problem,add_fixed_fields,outer_chart_jets
from hyperboloidal_solver import PunctureKrylov

record=dict(archive=str(archive),frozen_snapshot=str(snapshot),
    source_hashes={p.name:digest(p) for p in snapshot.glob('*.py')},
    archive_sha256=digest(archive/'solution.npz'),driver_sha256=digest(__file__),
    bridge_library=str(bridge),bridge_library_sha256=digest(bridge),
    bridge_manifest=json.loads(bridge_manifest.read_text()),native_krylov_sha256=digest(krylov),
    only_change='core weights r_plus*r_minus for all four equations; outer core tau weight1; shell weights unchanged',
    limits=dict(linear_solves=1,maximum_iterations=150,restart=80,wall_seconds=90),
    qualification='Diagnostic linear direction only; no accepted Newton update, nonlinear solve, or evolution')
def persist():
    record['elapsed_seconds']=time.monotonic()-started
    (out/'report.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
def emit(key,value):
    record[key]=value;persist();print(json.dumps({key:value}),flush=True)
def deadline(*_):raise RuntimeError('90-second diagnostic wall cap reached')
signal.signal(signal.SIGALRM,deadline);signal.alarm(90)

def location(value,points,p):
    value=np.asarray(value);index=int(np.argmax(value));x=points[index]
    return dict(maximum=float(value[index]),rms=float(np.sqrt(np.mean(value*value))),xyz=x.tolist(),
        radius=float(np.linalg.norm(x)),puncture_distance=float(min(np.linalg.norm(x-[p.core.b,0,0]),np.linalg.norm(x+[p.core.b,0,0]))))
def norms(value):return dict(l2=float(np.linalg.norm(value)),linf=float(np.max(abs(value))))

try:
    data=np.load(archive/'solution.npz',allow_pickle=False)
    z=np.array(data['initial']);configuration=json.loads(str(data['configuration'].item()))
    if not np.array_equal(z,data['solution']):raise RuntimeError('focused archive no longer equals its initial state')
    p=build_binary_problem(configuration)
    r_old,f_old=p.residual(z,return_fields=True)
    if not np.isclose(np.linalg.norm(r_old),saved['history'][0]['residual_l2'],rtol=2e-13):
        raise RuntimeError('frozen initial residual not reproduced')
    old_weights=p.cweights.copy();shell_weights=p.sweights.copy()
    xi=(1+p.core.t)/(1-p.core.t)
    D=p.core.b**2*(xi[:,None]**2-p.core.eta[None,:]**2)
    x=p.core.xyz
    product=np.linalg.norm(x-[p.core.b,0,0],axis=-1)*np.linalg.norm(x+[p.core.b,0,0],axis=-1)
    p.cweights=np.broadcast_to(D[...,None,None],old_weights.shape).copy();p.cweights[-1]=1
    new_weights=p.cweights.copy()
    if not np.array_equal(p.sweights,shell_weights):raise RuntimeError('shell weights changed')
    r,f=p.residual(z,return_fields=True)
    norm=float(np.linalg.norm(r));oldnorm=float(np.linalg.norm(r_old))
    def old_scaling(value):
        c,s=p.unpack(value)
        return p.pack(c/new_weights*old_weights,s)
    row_error=np.max(abs(old_scaling(r)-r_old))/(1+np.max(abs(r_old)))
    if row_error>2e-14:raise RuntimeError('change not restricted to core row scaling')
    emit('initial',dict(original_weighted=norms(r_old),geometric_weighted=norms(r),
        physical=p.physical_residual_norms(z,f),row_rescaling_error=float(row_error),
        core_weight_range=[float(new_weights.min()),float(new_weights.max())],
        original_core_weight_range=[float(old_weights.min()),float(old_weights.max())],
        analytic_distance_product_error=float(np.max(abs(D[...,None]-product.reshape(p.core.point_shape)))),
        shell_weights_unchanged=True))
    pc=p.radial_preconditioner(z)
    pk=PunctureKrylov(krylov);calls=[0];preconditioner_calls=[0];errors=[]
    # Same forcing tolerance and restart as the original frozen step. Reserve
    # time within the total90s cap for the true residual and field diagnostics.
    forcing=min(.05,max(1e-9,.01*np.sqrt(np.max(abs(r_old)))))
    linear_started=time.monotonic();linear_deadline=min(started+72,linear_started+70)
    def action(v):
        if time.monotonic()>linear_deadline:raise RuntimeError('linear sub-budget reached; diagnostic time reserved')
        calls[0]+=1
        return p.jvp(z,v,f)
    def inverse(v):
        if time.monotonic()>linear_deadline:raise RuntimeError('linear sub-budget reached; diagnostic time reserved')
        preconditioner_calls[0]+=1
        return pc.matvec(v)
    # Identical native Krylov ABI/options to snapshot PunctureKrylov.solve;
    # retain its current direction even if a wall-budget callback aborts.
    import ctypes
    rhs=np.ascontiguousarray(-r);step=np.zeros_like(rhs);n=len(rhs)
    def wrap(fn):
        def call(_,a,b):
            try:
                np.ctypeslib.as_array(b,shape=(n,))[:]=fn(np.ctypeslib.as_array(a,shape=(n,)))
                return 0
            except Exception as error:errors.append(str(error));return 1
        return pk.callback(call)
    A,M=wrap(action),wrap(inverse)
    options=pk.Options(2,150,80,1,0,0,forcing*norm,None,None);result=pk.Result()
    pk.library.PK_solve(n,rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        step.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),ctypes.byref(options),A,M,
        None,None,None,ctypes.byref(result))
    info={key:getattr(result,key) for key,_ in result._fields_}
    js=p.jvp(z,step,f)
    true=js+r;true_old=old_scaling(true)
    np.savez_compressed(out/'step.npz',state=z,step=step,residual=r,jvp_step=js,
        original_residual=r_old,original_core_weights=old_weights,core_weights=new_weights,
        shell_weights=shell_weights,configuration=json.dumps(configuration))
    emit('linear',dict(info,forcing=forcing,callback_errors=errors,
        solve_seconds=time.monotonic()-linear_started,
        true_geometric_relative=float(np.linalg.norm(true)/norm),
        true_original_weighted_relative=float(np.linalg.norm(true_old)/oldnorm),
        true_geometric=norms(true),true_original_weighted=norms(true_old),
        normalized_directional_derivative=float(np.sum(r*js)/norm**2),
        coefficient_step=norms(step),operator_calls_observed=calls[0],preconditioner_calls_observed=preconditioner_calls[0]))
    c,s=p.unpack(step);cj,sj=p.core.field_jets(c),p.shell.field_jets(s)
    cv,cd,ch=add_fixed_fields(cj,p.cf,True);sv,sd,sh=outer_chart_jets(sj,p.sf,p.outer_mask,True)
    metrics={};positive_limit=1e300
    for name,v,d,h,base,op,points,free in [('core',cv,cd,ch,f['cf'],p.cop,p.core.xyz,p.cf),
                                           ('shell',sv,sd,sh,f['sf'],p.sop,p.shell.xyz,p.sf)]:
        da,_=op.geometry.longitudinal(v[:,1:],d[:,1:],h[:,1:])
        ratio=v[:,0]/base['phi'];negative=ratio<0
        if np.any(negative):positive_limit=min(positive_limit,float(np.min(-1/ratio[negative])))
        amix=np.einsum('pij,pjk->pik',da-6*ratio[:,None,None]*base['A'],op.geometry.h)
        amix*=(free['omega']**3/base['phi']**6)[:,None,None]
        metrics[name]=dict(delta_phi=location(abs(v[:,0]),points,p),
            delta_phi_over_phi=location(abs(ratio),points,p),delta_W=location(np.linalg.norm(v[:,1:],axis=-1),points,p),
            delta_Ahat=location(np.linalg.norm(da,axis=(-2,-1)),points,p),
            delta_physical_A_mixed=location(np.linalg.norm(amix,axis=(-2,-1)),points,p))
    metrics['positive_step_limit']=positive_limit
    metrics['core_mode_coefficient_max']={str(mode):np.max(abs(c[:,:,j]),axis=(0,1)).tolist() for j,mode in enumerate(p.core.modes)}
    metrics['core_mode_physical_amplitude_max']={str(mode):np.max(abs(c[:,:,j])*p.core.mode_factors[:,:,j,None],axis=(0,1)).tolist() for j,mode in enumerate(p.core.modes)}
    emit('step_fields',metrics)
    trials=[]
    for eps in (1.,.1,.01,.001,1e-4,1e-5,1e-6):
        if time.monotonic()-started>86:break
        row={'epsilon':eps}
        try:
            rp,fp=p.residual(z+eps*step,return_fields=True)
            row.update(geometric=norms(rp),geometric_relative_l2=float(np.linalg.norm(rp)/norm),
                original_weighted=norms(old_scaling(rp)),
                original_relative_l2=float(np.linalg.norm(old_scaling(rp))/oldnorm),
                physical=p.physical_residual_norms(z+eps*step,fp),
                armijo=bool(np.linalg.norm(rp)<(1-1e-4*eps)*norm),
                forward_jvp_relative=float(np.linalg.norm((rp-r)/eps-js)/np.linalg.norm(js)))
            if eps<=1e-3:
                try:
                    rm=p.residual(z-eps*step)
                    row['central_jvp_relative']=float(np.linalg.norm((rp-rm)/(2*eps)-js)/np.linalg.norm(js))
                except ValueError as error:row['minus_rejected']=str(error)
        except ValueError as error:row['rejected']=str(error)
        trials.append(row);record['trials']=trials;persist();print(json.dumps(row),flush=True)
    emit('status','diagnostic_complete')
except Exception as error:
    record['status']='diagnostic_failed';record['failure']=repr(error);persist();raise
finally:signal.alarm(0)
