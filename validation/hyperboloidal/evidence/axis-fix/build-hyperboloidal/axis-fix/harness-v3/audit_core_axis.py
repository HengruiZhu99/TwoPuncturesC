"""Bounded, shared-plan core-axis validation; no solver or runtime edits.

prepare freezes a common physical/off-grid probe union. run observes an existing
archive using the actual C6 export and unchanged independent ADM FD4 routines.
Core resolution and optional basis changes are labeled separately; physical
free data, shell/grid layers and export window must match the plan exactly.
"""
from pathlib import Path
import argparse,hashlib,json,os,signal,subprocess,sys,time,traceback
from types import SimpleNamespace
import numpy as np
K=.10116863541976967
CORE_OPTIONS={'radial_points','polar_points','mmax','azimuth_points','constrained_low_modes','low_mode_fields'}
BLEND=[.41,.49]
STEPS=np.array([2e-4,1e-4,5e-5,2.5e-5])

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def canonical(config):
    c=json.loads(json.dumps(config));c['sampling']=dict(c.get('sampling',{}),blend_radii=BLEND)
    return c

def invariant(config):
    c=canonical(config)
    for key in CORE_OPTIONS:c['core'].pop(key,None)
    return c

def roots(n,a,b):return a+(b-a)*.5*(1-np.cos(np.pi*(np.arange(n)+.5)/n))
def maps(config):
    core=config['core'];b=K*config['binary']['total_mass']*config['binary']['separation_over_mass']/2
    major=np.hypot(core['transverse_radius'],b);tm=(major/b-1)/(major/b+1)
    def radial(s):return tm*core['radial_stretch']*s/(1-(1-core['radial_stretch'])*s)
    def polar(z):
        k=core['polar_stretch'];return z if not k else np.tanh(k*z)/np.tanh(k)
    return b,radial,polar

def make_plan(configs):
    if any(invariant(c)!=invariant(configs[0])for c in configs):raise ValueError('physical data, shell/layer, mapping and export settings must be identical')
    b,_,_=maps(configs[0]);points=[];labels=[]
    phase4=np.arange(4)*np.pi/2
    phase8=np.r_[phase4,phase4+.271]
    fixed_angles=np.array([0,.00025,.0005,.001,.0025,.005,.01,.02,.04,.08,.12])
    radii=np.unique(np.r_[np.linspace(.30,.49,25),np.linspace(.42,.44,9),.3767,.41,.45,.49])
    def add(x,name,band=True):
        x=np.asarray(x).reshape(-1,3)
        if band:x=x[(np.linalg.norm(x,axis=1)>=.3-2e-14)&(np.linalg.norm(x,axis=1)<=.49+2e-14)]
        if len(x):points.append(x);labels.extend([name]*len(x))
    def spherical(rr,theta,phis):
        rr,theta,phi=np.meshgrid(rr,theta,phis,indexing='ij')
        return np.stack((rr*np.cos(theta),rr*np.sin(theta)*np.cos(phi),rr*np.sin(theta)*np.sin(phi)),axis=-1).reshape(-1,3)
    def prolate(t,eta,phis):
        t,eta,phi=np.meshgrid(t,eta,phis,indexing='ij');xi=(1+t)/(1-t)
        rho=b*np.sqrt(np.maximum(0,(xi*xi-1)*(1-eta*eta)))
        return np.stack((b*xi*eta,rho*np.cos(phi),rho*np.sin(phi)),axis=-1).reshape(-1,3)
    x=spherical(radii,fixed_angles,phase8);add(x,'fixed_r_physical_angle');add(-x,'fixed_r_physical_angle')
    seen=set()
    for config in configs:
        core=config['core'];key=(core['radial_points'],core['polar_points'])
        if key in seen:continue
        seen.add(key);_,radial,polar=maps(config)
        sr=roots(core['radial_points'],0,1);zr=roots(core['polar_points'],-1,1)
        sm=(sr[:-1]+sr[1:])/2
        # Ordinary root midpoints and end-cap midpoints, without assuming that
        # collocation-only angular observations find a radial interpolation layer.
        zm=np.r_[(-1+zr[0])/2,(zr[:-1]+zr[1:])/2,(zr[-1]+1)/2]
        eta=polar(zr);em=polar(zm);tm=radial(sm)
        add(prolate(tm,eta,phase4+.173),'radial_mid_native_polar')
        add(prolate(tm,em,phase4+.173),'radial_mid_polar_mid')
        # Exact computational radial midpoints at independently chosen physical
        # axis angles; both signs are retained, no reflection is imposed.
        xx=[]
        for t in tm:
            xi=(1+t)/(1-t)
            ee=np.sqrt((xi*xi-1)/(xi*xi-1+xi*xi*np.tan(fixed_angles)**2))
            xx.append(prolate([t],np.r_[ee,-ee],phase8))
        add(np.concatenate(xx),'radial_mid_fixed_angle')
        # Full polar collocation midpoints at a small fixed off-grid radial set.
        for rr in [.307,.351,.389,.429,.471,.489]:
            xi=np.sqrt((rr/b)**2+1-em*em);rho=b*np.sqrt(np.maximum(0,(xi*xi-1)*(1-em*em)))
            x=np.stack(np.broadcast_arrays((b*xi*em)[:,None],rho[:,None]*np.cos(phase4+.173),rho[:,None]*np.sin(phase4+.173)),axis=-1)
            add(x,'fixed_r_polar_mid')
        # Shrinking polar layer: root/end-cap locations from every compared
        # resolution are shared by every archive, avoiding moving probe sets.
        cap=np.unique(np.r_[eta[-3:],em[-3:]])
        for rr in radii:
            ee=np.r_[cap,-cap];xi=np.sqrt((rr/b)**2+1-ee*ee);rho=b*np.sqrt(np.maximum(0,(xi*xi-1)*(1-ee*ee)))
            x=np.stack(np.broadcast_arrays((b*xi*ee)[:,None],rho[:,None]*np.cos(phase8),rho[:,None]*np.sin(phase8)),axis=-1)
            add(x,'fixed_r_polar_cap')
    # Both punctures and both local axial sides, never at either focus.
    local=spherical([.005,.0083,.0125,.025,.04],[0,.0025,.01,.04,.12],phase8)
    for sign in (-1,1):
        for side in (-1,1):add(np.array([sign*b,0,0])+side*local,'two_puncture_neighborhood',False)
    # The ordinary prolate axis also includes the inter-puncture t=0 rod.
    xs=np.array([-.18,-.15,-.1,-.05,0,.05,.1,.15,.18])
    for xx in xs:
        rho,ph=np.meshgrid([0,1e-6,1e-5,1e-4,1e-3],phase8,indexing='ij')
        add(np.stack((np.full_like(rho,xx),rho*np.cos(ph),rho*np.sin(ph)),axis=-1),'interpuncture_rod',False)
    x=np.concatenate(points);lab=np.asarray(labels)
    # Deduplicate only within a family; shared positions retain their distinct
    # coverage labels. No function values or source terms are altered.
    keep=[]
    for label in dict.fromkeys(lab):
        ids=np.flatnonzero(lab==label);_,ii=np.unique(np.round(x[ids],14),axis=0,return_index=True);keep.extend(ids[np.sort(ii)])
    keep=np.asarray(keep);x,lab=x[keep],lab[keep]
    if len(x)>45000:raise ValueError(f'probe plan exceeds45000-point bound: {len(x)}')
    assert np.all(np.isfinite(x))
    distance=np.minimum(np.linalg.norm(x-[b,0,0],axis=1),np.linalg.norm(x+[b,0,0],axis=1))
    assert distance.min()>1e-6
    return x,lab,dict(compact_scale_k=K,puncture_half_separation=b,points=len(x),distinct_positions=len(np.unique(np.round(x,14),axis=0)),family_counts={str(z):int(np.count_nonzero(lab==z))for z in dict.fromkeys(lab)},maximum_selector_points=45000,maximum_independent_extrema=24,observer_steps=STEPS.tolist(),probe_policy='One shared union across all declared core resolutions; exact radial computational midpoints, polar root/midpoint/end-cap coverage, fixed/shrinking physical angles, both punctures, t=0 rod; no symmetry projection.',qualification='Finite bounded sample coverage, not global bounds or acceptance.')

def prepare(args):
    cs=[json.loads(Path(p).read_text())for p in args.configurations]
    x,labels,meta=make_plan(cs);args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'points.npz',points=x,families=labels)
    meta.update(configurations=cs,invariant=invariant(cs[0]),source_configs={str(Path(p).resolve()):sha(p)for p in args.configurations},script_sha256=sha(__file__),plan_sha256=sha(args.output/'points.npz'))
    write(args.output/'plan.json',meta);print(json.dumps({k:meta[k]for k in ('points','distinct_positions','family_counts')}),flush=True)

def worker(args):
    start=time.monotonic();runtime=args.runtime_root.resolve()
    sys.path[:0]=[str(runtime/'python'),str(runtime/'validation/hyperboloidal')]
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    from hyperboloidal_curved_verify import cartesian_adm_constraints
    import scan_binary as dense
    import validate_binary as fixed
    plan=json.loads((args.plan/'plan.json').read_text())
    assert sha(args.plan/'points.npz')==plan['plan_sha256']
    with np.load(args.archive,allow_pickle=False)as z:config=canonical(json.loads(str(z['configuration'].item())))
    if invariant(config)!=plan['invariant']:raise ValueError('candidate changes physical free data, shell/layers, map or export')
    runtime_hash={str(p.relative_to(runtime)):sha(p)for p in runtime.rglob('*')if p.is_file()and'__pycache__'not in p.parts}
    sampler=BinaryCTTSampler.from_archive(args.archive,config=config)
    assert list(sampler.blend_radii)==BLEND and abs(sampler.free_data.k-K)<2e-15
    with np.load(args.plan/'points.npz',allow_pickle=False)as z:x,labels=z['points'],z['families']
    patches=np.full(len(x),'auto');H,M,N=dense.selector(sampler,x,patches,chunk_size=128)
    families={};selected=[]
    def select(i):
        if not selected or np.min(np.linalg.norm(x[selected]-x[i],axis=1))>1e-12:selected.append(int(i))
    for family in dict.fromkeys(labels):
        ids=np.flatnonzero(labels==family);ih=ids[np.argmax(abs(H[ids]))];im=ids[np.argmax(N[ids])]
        families[str(family)]=dict(points=len(ids),H_linf=float(max(abs(H[ids]))),M_norm_linf=float(max(N[ids])),H_xyz=x[ih].tolist(),M_xyz=x[im].tolist())
        select(ih)
        for side in (-1,1):
            chosen=ids[side*x[ids,0]>=0]
            if len(chosen):select(chosen[np.argmax(N[chosen])])
    assert len(selected)<=24
    selected=np.asarray(selected);xx=x[selected]
    nearest=np.min(np.stack([np.linalg.norm(xx-p['center'],axis=1)for p in sampler.free_data.punctures]),axis=0)
    transverse=np.linalg.norm(xx[:,1:],axis=1)
    scale=np.minimum(1.,nearest/.01)
    # Primary FD4 steps match the established observer. Transverse position
    # alone is not a known variation scale, and forcing h~rho near the rod
    # can amplify metric-value cancellation. Record a separate tighter series
    # where needed instead of replacing the primary H evidence by that floor.
    tight_scale=scale.copy();mask=transverse>1e-12
    tight_scale[mask]=np.minimum(tight_scale[mask],transverse[mask]/(4*STEPS[0]))
    observed=[]
    for step in STEPS:
        parts=[cartesian_adm_constraints(sampler.physical,xx[j:j+8],step*scale[j:j+8])for j in range(0,len(xx),8)]
        observed.append({key:np.concatenate([p[key]for p in parts])for key in ('H','M','M_norm')})
    rows=[]
    for i,step in enumerate(STEPS):
        z=observed[i];row=dict(base_step=float(step),actual_step_min=float(min(step*scale)),actual_step_max=float(max(step*scale)),H_linf=float(max(abs(z['H']))),M_norm_linf=float(max(z['M_norm'])),H_minus_selector_linf=float(max(abs(z['H']-H[selected]))),M_component_minus_selector_linf=float(np.max(abs(z['M']-M[selected]))))
        if i:row.update(H_previous_step_difference=float(max(abs(z['H']-observed[i-1]['H']))),M_previous_step_difference=float(np.max(abs(z['M']-observed[i-1]['M']))))
        rows.append(row)
    tight_rows=[]
    if np.any(tight_scale<scale):
        for step in STEPS:
            parts=[cartesian_adm_constraints(sampler.physical,xx[j:j+8],step*tight_scale[j:j+8])for j in range(0,len(xx),8)]
            zz={key:np.concatenate([p[key]for p in parts])for key in ('H','M','M_norm')}
            tight_rows.append(dict(base_step=float(step),actual_step_min=float(min(step*tight_scale)),H_linf=float(max(abs(zz['H']))),M_norm_linf=float(max(zz['M_norm'])),H_minus_selector_linf=float(max(abs(zz['H']-H[selected]))),M_component_minus_selector_linf=float(np.max(abs(zz['M']-M[selected])))))
    report=dict(status='bounded-core-axis-diagnostic-not-acceptance',archive=str(args.archive.resolve()),archive_sha256=sha(args.archive),configuration=config,plan=str(args.plan.resolve()),plan_sha256=plan['plan_sha256'],families=families,selector_H_linf=float(max(abs(H))),selector_M_norm_linf=float(max(N)),selected_count=len(selected),independent_steps=rows,transverse_refinement_steps=tight_rows,transverse_refinement_qualification='Additional h<=rho/4 series only; raw small-step H cancellation is retained and does not supersede the primary fixed-spacing study.',selected_points=[dict(index=int(index),family=str(labels[index]),xyz=x[index].tolist(),selector_H=float(H[index]),selector_M_norm=float(N[index]),independent_H=[float(z['H'][j])for z in observed],independent_M_norm=[float(z['M_norm'][j])for z in observed])for j,index in enumerate(selected)],seconds=time.monotonic()-start,runtime_source_sha256=runtime_hash,script_sha256=sha(__file__),normalization='Raw physical H and sqrt(gamma^ij M_i M_j); no L2/sphere/horizon-exterior interpretation.',qualification='Selectors locate extrema; only saved FD4 points are independently observed. Four steps and selector differences remain visible, including possible second-derivative cancellation at tiny spacing. Config invariants enforce fixed physical free data/shell/layer/export, not identical core basis.')
    np.savez_compressed(args.output/'axis-profiles.npz',points=x,families=labels,H=H,M=M,M_norm=N,selected_indices=selected,observer_steps=STEPS[:,None]*scale[None],observer_H=np.stack([z['H']for z in observed]),observer_M=np.stack([z['M']for z in observed]),observer_M_norm=np.stack([z['M_norm']for z in observed]))
    write(args.output/'axis-report.json',report)
    (args.output/'audit_script.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(dict(phase='axis-completed',selector_H=report['selector_H_linf'],selector_M=report['selector_M_norm_linf'],independent=rows[-1],seconds=report['seconds'])),flush=True)
    if not args.layer_only:
        # Observer code is unchanged; a module-local factory adapter avoids
        # re-allocating the same geometry/grid three times. No source mutation.
        def same(*a,**kw):return sampler
        fixed.BinaryCTTSampler=SimpleNamespace(from_archive=same)
        dense.BinaryCTTSampler=SimpleNamespace(from_archive=same)
        fixed.validate(args.archive,args.output/'standard-fixed',config=config)
        dense.scan(args.archive,args.output/'standard-dense')
    assert all(sha(runtime/p)==h for p,h in runtime_hash.items())
    write(args.output/'completion.json',dict(status='completed-diagnostic-only',seconds=time.monotonic()-start,source_unchanged=True,standard_checks=not args.layer_only))

def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,str(Path(__file__).resolve()),'_worker','--archive',str(args.archive.resolve()),'--plan',str(args.plan.resolve()),'--runtime-root',str(args.runtime_root.resolve()),'--output',str(args.output.resolve())]
    if args.layer_only:command.append('--layer-only')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    start=time.monotonic();p=None
    try:
        with (args.output/'run.log').open('w')as log:
            p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);code=p.wait(timeout=args.seconds)
        if code:raise RuntimeError(f'validator exited{code}')
        result=dict(status='completed',seconds=time.monotonic()-start,command=command)
    except Exception as error:
        if p is not None and p.poll()is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
        result=dict(status='failed',error=str(error),seconds=time.monotonic()-start,command=command)
    write(args.output/'launch-receipt.json',result);print(json.dumps(result),flush=True)
    if result['status']!='completed':raise SystemExit(1)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--configurations',nargs='+',required=True,type=Path);q.add_argument('--output',required=True,type=Path)
    for action in ('run','_worker'):
        q=sub.add_parser(action)
        for name in ('archive','plan','runtime-root','output'):q.add_argument('--'+name,required=True,type=Path)
        q.add_argument('--seconds',type=float,default=360);q.add_argument('--layer-only',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare(a)
    elif a.action=='run':run(a)
    else:
        try:worker(a)
        except Exception as error:
            write(a.output/'failure.json',dict(status='failed',error=str(error),traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
