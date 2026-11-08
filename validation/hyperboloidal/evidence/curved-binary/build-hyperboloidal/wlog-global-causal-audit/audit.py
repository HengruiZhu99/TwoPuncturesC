"""Frozen-state Wlog representation control with only a spherical taper.

No solve and no physical free-data change. Exact total W is unchanged before
projection; the measured state change is only I(delta)-delta. Independent
ADM differences are evaluated at the original archived probe points/steps.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import dctn

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',type=Path,required=True)
ap.add_argument('--archive',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--selectors-only',action='store_true')
ap.add_argument('--core-only',action='store_true')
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
from hyperboloidal_binary_solver import build_binary_problem,operator_data
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_curved_verify import cartesian_adm_constraints
from hyperboloidal_puncture_log import puncture_log_jets
start=time.monotonic();z=np.load(archive/'solution.npz',allow_pickle=False)
p=build_binary_problem(json.loads(str(z['configuration'].item())));c,s=p.unpack(z['solution']);g=p.core;sg=p.exterior
old=BinaryCTTSampler(p,z['solution']);nt,ne,nm,_=c.shape

def global_log(x,free):
    # All points in the compact ball have puncture distance<1.21, so this
    # helper's window is identically one. It is not a new cutoff parameter.
    raw=puncture_log_jets(x,p.free_data.punctures,window=(2.,3.),log_scale=p.free_data.log_scale)
    v,d,h=raw['W0'],raw['dW0'],raw['ddW0']
    F,Fg,Fh=free['scalar_weight'],free['dscalar_weight'],free['ddscalar_weight']
    return dict(W0=F[:,None]*v,
        dW0=F[:,None,None]*d+v[:,:,None]*Fg[:,None,:],
        ddW0=F[:,None,None,None]*h+v[:,:,None,None]*Fh[:,None,:,:]
             +d[:,:,:,None]*Fg[:,None,None,:]+d[:,:,None,:]*Fg[:,None,:,None])

newcorelog=global_log(g.xyz,p.cf);newshlog=global_log(sg.xyz.reshape(-1,3),p.sf)
core_delta=p.cf['Wlog']-newcorelog['W0'];shell_delta=p.sf['Wlog']-newshlog['W0']
if args.core_only:
    shell_delta=np.zeros_like(shell_delta)
dc=g.fit_values(core_delta);ds=sg.project(shell_delta.reshape(sg.nr,sg.na,3))
cn=c.copy();sn=s.copy();cn[...,1:]+=dc;sn[...,1:]+=ds

class ResplitSampler(BinaryCTTSampler):
    def _free(self,x):
        original=super()._free(x)
        result=original.copy();new=global_log(x,original)
        for total,log in [('W0','Wlog'),('dW0','dWlog'),('ddW0','ddWlog')]:
            result[total]=original[total]-original[log]+new[total]
        return result

class CoreOnlySampler(ResplitSampler):
    def _conformal_chunk(self,x,patch):
        if patch=='shell':return old._conformal_chunk(x,patch)
        return super()._conformal_chunk(x,patch)

new=(CoreOnlySampler if args.core_only else ResplitSampler)(p,p.pack(cn,sn))
def transform(v):
    a=dctn(v[::-1,::-1],type=2,axes=(0,1))/(nt*ne);a[0]*=.5;a[:,0]*=.5;return a
cc,dd=transform(c[...,1:]),transform(dc)
report=dict(archive=str(archive),archive_sha256=hashlib.sha256((archive/'solution.npz').read_bytes()).hexdigest(),
    configuration=metadata['configuration'],native_bridge=str(library),
    status='diagnostic-only-frozen-state-representation-transfer-no-solve',
    prescription='Raw Wlog at the identical log_scale, summed over punctures, multiplied only by the existing scalar global taper [.60,r0]. h/M/K/Omega unchanged. Delta=oldWlog-newWlog transferred into both patches.',
    global_window=list(p.free_data.scalar_outer_window),
    core_only_split=bool(args.core_only),
    core_nodal_total_W_change_linf=float(np.max(abs(g.evaluate(dc)-core_delta))),
    shell_nodal_total_W_change_linf=float(np.max(abs(sg.evaluate(ds).reshape(-1,3)-shell_delta))),
    fields=['Wx','Wy','Wz'],bands={})
if args.core_only:
    report['prescription']+=' Core-only variant: shell coefficients and fixed split are retained exactly; only the core receives Delta.'
shell_change=sg.evaluate(ds).reshape(-1,3)-shell_delta
report['shell_projection_change_by_radius']=[dict(radius=float(sg.r[i]),
    W_linf=float(np.max(abs(shell_change.reshape(sg.nr,sg.na,3)[i])))) for i in range(sg.nr)]
for label,axis,count in [('radial_last4',0,4),('radial_last20pct',0,nt-int(.8*nt)),('polar_last4',1,4),('polar_last20pct',1,ne-int(.8*ne))]:
    sl=[slice(None)]*4;sl[axis]=slice(-count,None);sl=tuple(sl);a,b=cc[sl],dd[sl]
    before=np.sqrt(np.sum(a*a,axis=(0,1,2)));after=np.sqrt(np.sum((a+b)**2,axis=(0,1,2)))
    report['bands'][label]=dict(before=before.tolist(),after=after.tolist(),ratio=(after/np.maximum(before,1e-300)).tolist())

def selector(sampler,points,patches=None):
    if patches is None:patches=np.where(np.linalg.norm(points,axis=1)<sampler.switch_radius,'core','shell')
    H,M,norm=np.empty(len(points)),np.empty_like(points),np.empty(len(points))
    for patch in ('core','shell'):
        ids=np.flatnonzero(patches==patch)
        for begin in range(0,len(ids),256):
            ix=ids[begin:begin+256];x=points[ix];field=sampler.conformal(x,patch=patch)
            free=p.free_data.sample(x);op=CurvedCTTOperator(operator_data(free))
            val=np.column_stack((field['phi'],field['W']))
            grad=np.concatenate((field['grad_phi'][:,None],field['grad_W']),axis=1)
            hess=np.concatenate((field['hess_phi'][:,None],field['hess_W']),axis=1)
            residual=op.residual(val,grad,hess);H[ix],M[ix]=op.physical_constraints(residual,field['phi'])
            inv=free['hinv']*(field['omega']**2/field['phi']**4)[:,None,None]
            norm[ix]=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M[ix],M[ix])))
    return H,M,norm

saved=np.load(archive/'independent-validation-01/profiles.npz',allow_pickle=False)
points=saved['physical_points'];oldH,oldM,oldnorm=selector(old,points);newH,newM,newnorm=selector(new,points)
report['fixed_selectors']=dict(old=dict(H_linf=float(np.max(abs(oldH))),M_norm_linf=float(oldnorm.max())),
    new=dict(H_linf=float(np.max(abs(newH))),M_norm_linf=float(newnorm.max())),
    old_vs_saved_ADM_finest_Mnorm_linf=float(np.max(abs(oldnorm-saved['physical_M_norm'][-1]))))
overlap=saved['overlap_points'];normal=overlap/np.linalg.norm(overlap,axis=1)[:,None]
report['overlap']={}
for label,core_sampler,shell_sampler in [('old',old,old),('new',new,new),('core_only_split_control',new,old),('shell_only_split_control',old,new)]:
    a,b=core_sampler.conformal(overlap,patch='core'),shell_sampler.conformal(overlap,patch='shell')
    dv=a['W']-b['W'];dg=a['grad_W']-b['grad_W'];dn=np.einsum('pci,pi->pc',dg,normal)
    report['overlap'][label]=dict(W_linf=float(np.max(abs(dv))),normal_dW_linf=float(np.max(abs(dn))),
        Ahat_linf=float(np.max(abs(a['Ahat']-b['Ahat']))))

scan=np.load(archive/'stratified-scan-01/profiles.npz',allow_pickle=False)
spoints,spatches=scan['scan_points'],scan['scan_patches'];sh,sm,snrm=selector(new,spoints,spatches)
auto=scan['selected_by_automatic_composite']
report['dense_selectors']=dict(old=dict(H_linf=float(np.max(abs(scan['selector_H'][auto]))),M_norm_linf=float(np.max(scan['selector_M_norm'][auto]))),
    new=dict(H_linf=float(np.max(abs(sh[auto]))),M_norm_linf=float(np.max(snrm[auto]))))
report['momentum_by_puncture_radius']=[]
radius=np.min([np.linalg.norm(spoints-q['center'],axis=1) for q in p.free_data.punctures],axis=0)
for lo,hi in ((0,.001),(.001,.005),(.005,.012),(.012,.015),(.015,.04),(.04,2)):
    mask=(radius>=lo)&(radius<hi)&auto
    if np.any(mask):report['momentum_by_puncture_radius'].append(dict(bounds=[lo,hi],npoints=int(mask.sum()),
        old=float(scan['selector_M_norm'][mask].max()),new=float(snrm[mask].max())))

# Publish selector diagnostics before the more expensive independent check.
(out/'selector-report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(stage='selectors',fixed=report['fixed_selectors'],dense=report['dense_selectors'],overlap=report['overlap']),indent=2),flush=True)
if args.selectors_only:
    (out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
    sys.exit(0)
obH,obM,obnorm=[],[],[];report['independent_ADM_steps']=[]
for i,base in enumerate(saved['physical_steps']):
    result=cartesian_adm_constraints(new.physical,points,saved['physical_actual_steps'][i])
    H,M,norm=result['H'],result['M'],result['M_norm'];obH.append(H);obM.append(M);obnorm.append(norm)
    row=dict(base_step=float(base),H_linf=float(np.max(abs(H))),M_norm_linf=float(norm.max()),
        H_minus_selector_linf=float(np.max(abs(H-newH))),M_component_minus_selector_linf=float(np.max(abs(M-newM))))
    if i:row.update(previous_H_difference_linf=float(np.max(abs(H-obH[-2]))),previous_M_difference_linf=float(np.max(abs(M-obM[-2]))))
    report['independent_ADM_steps'].append(row);print(json.dumps(dict(stage='independent',**row)),flush=True)
report['seconds']=time.monotonic()-start
report['interpretation']='Independent ADM checks apply only to these probes/steps; selectors elsewhere are not independent validation. A finite split transfer changes physical fields by interpolation error and does not solve the constraints.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
(out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
np.savez_compressed(out/'profiles.npz',physical_points=points,old_H=oldH,old_M=oldM,old_Mnorm=oldnorm,
    new_H=newH,new_M=newM,new_Mnorm=newnorm,independent_H=np.asarray(obH),independent_M=np.asarray(obM),
    independent_Mnorm=np.asarray(obnorm),core_old_chebyshev=cc,core_delta_chebyshev=dd,
    scan_points=spoints,scan_patches=spatches,new_scan_H=sh,new_scan_Mnorm=snrm)
print(json.dumps(dict(stage='finished',seconds=report['seconds'])),flush=True)
