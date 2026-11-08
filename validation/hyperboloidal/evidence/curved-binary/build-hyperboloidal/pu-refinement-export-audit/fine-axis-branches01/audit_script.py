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


# Fix the discovered fine-grid maximum, both signs and nearby exact axes.
x=np.array([[.42997850017916606,-.004299928333691666,0.],[-.42997850017916606,.004299928333691666,0.],[.43,0,0],[-.43,0,0]])
report['points']=x.tolist();report['branches']={}
for patch in ['core','shell',None]:
    name=patch or 'PU';f=sampler.conformal(x,patch=patch);free=sampler.free_data.sample(x);op=CurvedCTTOperator(operator_data(free))
    v=np.column_stack((f['phi'],f['W']));g=np.concatenate((f['grad_phi'][:,None],f['grad_W']),axis=1);h=np.concatenate((f['hess_phi'][:,None],f['hess_W']),axis=1)
    H,M=op.physical_constraints(op.residual(v,g,h),f['phi']);inv=free['hinv']*(f['omega']**2/f['phi']**4)[:,None,None];N=np.sqrt(np.einsum('nij,ni,nj->n',inv,M,M))
    row=dict(selector=dict(H=H.tolist(),M=M.tolist(),M_norm=N.tolist()),independent=[])
    for step in [1e-4,5e-5,2.5e-5]:
        hh,mm,nn=fd(lambda y:sampler.physical(y,patch=patch),x,step)
        row['independent'].append(dict(step=step,H=hh.tolist(),M=mm.tolist(),M_norm=nn.tolist()))
    report['branches'][name]=row
report['elapsed_seconds']=time.monotonic()-started
report['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'audit_script.py').write_bytes(Path(__file__).read_bytes());print(json.dumps(report['branches'],indent=2),flush=True)
