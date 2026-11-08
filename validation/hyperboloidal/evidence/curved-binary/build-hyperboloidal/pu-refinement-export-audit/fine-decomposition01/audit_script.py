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



from scipy.special import betainc
fine=np.array([.42997850017916606,-.004299928333691666,0.]);coarse=np.array([-.42291540281996237,-.008459436011279893,0.])
x=np.array([fine,-fine,coarse,-coarse,[.43,0,0],[-.43,0,0]])
f=sampler.conformal(x);c=sampler.conformal(x,patch='core');s=sampler.conformal(x,patch='shell');free=sampler.free_data.sample(x)
op=CurvedCTTOperator(operator_data(free));inv=free['hinv']*(f['omega']**2/f['phi']**4)[:,None,None]
def arrays(field):return (np.column_stack((field['phi'],field['W'])),np.concatenate((field['grad_phi'][:,None],field['grad_W']),axis=1),np.concatenate((field['hess_phi'][:,None],field['hess_W']),axis=1))
def norm(M):return np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
v,g,h=arrays(f);w=betainc(7,7,(np.linalg.norm(x,axis=1)-.41)/.08)
nv,ng,nh=v.copy(),g.copy(),h.copy()
nv[:,1:]=c['W']+w[:,None]*(s['W']-c['W'])
ng[:,1:]=c['grad_W']+w[:,None,None]*(s['grad_W']-c['grad_W'])
nh[:,1:]=c['hess_W']+w[:,None,None,None]*(s['hess_W']-c['hess_W'])
_,M=op.physical_constraints(op.residual(v,g,h),f['phi']);_,base=op.physical_constraints(op.residual(nv,ng,nh),f['phi']);comm=M-base
report['points']=x.tolist();report['blend_weight']=w.tolist()
report['momentum_decomposition']=dict(total_M=M.tolist(),inherited_weighted_M=base.tolist(),weight_derivative_M=comm.tolist(),total_norm=norm(M).tolist(),inherited_norm=norm(base).tolist(),commutator_norm=norm(comm).tolist())
# Linear mode attribution of the represented core correction at these same
# points. Shared geometry couples components; these are local contributions,
# not an assertion of orthogonal constraint Fourier power.
cv,cg,ch=arrays(c);modes=[];summed=np.zeros_like(M)
for k,mode in enumerate(sampler.core.modes):
    coeff=np.zeros_like(sampler.core_coefficients);coeff[:,:,k,1:]=sampler.core_coefficients[:,:,k,1:]
    jet=sampler.core.sample(coeff,x)
    d=op.jvp(cv,cg,ch,jet['values'],jet['gradient'],jet['hessian'])
    _,dm=op.physical_constraints(d,c['phi']);summed+=dm
    modes.append(dict(mode=mode,M_covector=dm.tolist(),norm=norm(dm).tolist()))
_,cm=op.physical_constraints(op.residual(cv,cg,ch),c['phi'])
report['local_core_mode_contributions']=modes
report['fixed_core_M_remainder']=(cm-summed).tolist()
# Actual endpoint clustering and the location of the already measured peak.
b=sampler.core.b;radius=np.linalg.norm(x,axis=1)
rp=np.linalg.norm(x-np.array([b,0,0]),axis=1);rm=np.linalg.norm(x+np.array([b,0,0]),axis=1);eta=(rm-rp)/(2*b)
e=sampler.core.eta[-3:]
xi=np.sqrt((.43/b)**2+1-e**2);theta=np.arccos(np.clip(b*xi*e/.43,-1,1))
report['geometry']=dict(peak_eta=eta.tolist(),positive_endpoint_eta_last3=e.tolist(),polar_angle_of_last3_at_r043=theta.tolist(),focus_product_at_fine_peak=float((rp[0]*rm[0])/b**2),mode_exponents=sampler.core.exponents,focus_powers=sampler.core.focus_powers)
report['elapsed_seconds']=time.monotonic()-started
report['limits']='Local linear attribution at preidentified points only, no parameter or spatial sweep. A small weight commutator does not establish global validity of an earlier switch; that would require a separate bounded export check.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'audit_script.py').write_bytes(Path(__file__).read_bytes());print(json.dumps(dict(decomposition=report['momentum_decomposition'],geometry=report['geometry']),indent=2),flush=True)
