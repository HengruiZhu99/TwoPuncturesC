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
# Same angular set for both resolutions. Add the prior coarse near-axis and
# largest-band directions so the known maxima are never silently discarded.
evidence=root/'build-hyperboloidal/export-continuity-audit'
a=json.loads((evidence/'wide01/report.json').read_text());prior=np.array(a['crossing_observer']['points']);prior/=np.linalg.norm(prior,axis=1)[:,None]
a=json.loads((evidence/'nearaxis01/report.json').read_text());ext=np.array(a['independent']['extrema_xyz']);ext/=np.linalg.norm(ext,axis=1)[:,None]
d=np.concatenate((directions(14),prior,ext,np.eye(3),-np.eye(3)))
r=np.linspace(.41,.49,41);x=(r[:,None,None]*d[None,:,:]).reshape(-1,3)
H,M,N=selector(x);store.update(band_points=x,band_radii=r,band_directions=d,band_H=H,band_M=M,band_M_norm=N)
report['band_selector']=dict(points=len(x),directions=len(d),radii=len(r),**stats(H,M,N),H_max_xyz=x[np.argmax(abs(H))].tolist(),M_max_xyz=x[np.argmax(N)].tolist())
print(json.dumps(dict(stage='band',**report['band_selector'])),flush=True)
indices=[]
for ranking in (np.argsort(-abs(H)),np.argsort(-N)):
    found=0
    for i in ranking:
        if not indices or np.min(np.linalg.norm(x[indices]-x[i],axis=1))>.005:
            indices.append(int(i));found+=1
        if found==6:break
# All endpoint directions, the actual maxima, and dense internal shell join.
obs=np.concatenate((.41*d,.49*d,.45*d,x[indices]))
sh,sm,sn=selector(obs);rows=[];HS=[];MS=[];NS=[]
for step in [2e-4,1e-4,5e-5,2.5e-5]:
    hh,mm,nn=fd(sampler.physical,obs,step);HS.append(hh);MS.append(mm);NS.append(nn)
    row=dict(step=step,**stats(hh,mm,nn),H_minus_selector_linf=float(np.max(abs(hh-sh))),M_minus_selector_linf=float(np.max(abs(mm-sm))))
    rows.append(row);print(json.dumps(dict(stage='endpoints-join-extrema',**row)),flush=True)
store.update(observer_points=obs,observer_H=np.array(HS),observer_M=np.array(MS),observer_M_norm=np.array(NS),observer_selector_H=sh,observer_selector_M=sm,observer_selector_M_norm=sn)
report['endpoint_join_extrema_observer']=dict(point_count=len(obs),endpoint_points=2*len(d),join_points=len(d),interior_extrema_xyz=x[indices].tolist(),steps=rows)
# Hard switch traces measured on the same fixed dense directions at each N.
dt=directions(36);xt=.46*dt;c=sampler.conformal(xt,patch='core');s=sampler.conformal(xt,patch='shell')
jump={key:s[key]-c[key] for key in ('phi','grad_phi','hess_phi','W','grad_W','hess_W')}
report['hard_switch_limits']=dict(radius=.46,angular_points=len(dt),**{k+'_jump_linf':float(np.max(abs(v))) for k,v in jump.items()},
    radial_dphi_jump_linf=float(np.max(abs(np.einsum('ni,ni->n',jump['grad_phi'],dt)))),
    radial_dW_jump_linf=float(np.max(abs(np.einsum('nci,ni->nc',jump['grad_W'],dt)))))
# Use identical prior coarse high-jump directions for the matched comparison;
# additionally check each resolution's worst phi/W direction, labeled.
worst=[np.argmax(abs(jump['phi'])),np.argmax(np.max(abs(jump['W']),axis=1))]
xc=np.concatenate((.46*prior,xt[worst]));report['old_switch_observer']=dict(points=xc.tolist(),matched_direction_count=len(prior),steps=[])
store['crossing_points']=xc
for kind,callback in [('hard',hard.physical),('PU',sampler.physical)]:
    vals=[]
    for step in [2e-4,1e-4,5e-5,2.5e-5]:
        hh,mm,nn=fd(callback,xc,step);vals.append((hh,mm,nn))
        report['old_switch_observer']['steps'].append(dict(kind=kind,step=step,**stats(hh,mm,nn),matched_only=stats(hh[:len(prior)],mm[:len(prior)],nn[:len(prior)])))
    for k,key in enumerate(('H','M','M_norm')):store['crossing_'+kind+'_'+key]=np.array([v[k] for v in vals])
report['elapsed_seconds']=time.monotonic()-started
report['limits']='Matched finite scans and observer-step checks, not global error bounds. C6 endpoints remove the hard switch; each patch retains its own finite-resolution shell-join regularity. Exact-jet selector values are not independent physical validation; gamma/K-only FD supplies that evidence.'
report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
np.savez_compressed(out/'profiles.npz',**store)
(out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(stage='complete',seconds=report['elapsed_seconds'],hard_limits=report['hard_switch_limits'])),flush=True)
