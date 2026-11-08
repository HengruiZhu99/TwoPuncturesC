"""Matched old/new fine core causal observer, with component-wise basis dispatch.

Uses the original frozen row/midpoint points, full CTT residual, and an
independent physical observer. No solver, filtering, or runtime edits.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import dct
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',required=True,type=Path)
ap.add_argument('--archive',required=True,type=Path)
ap.add_argument('--output',required=True,type=Path)
a=ap.parse_args();root=a.repository_root.resolve();archive=a.archive.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
if (out/'report.json').exists():raise FileExistsError('Preserve completed diagnostic output')
start=time.monotonic();sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('No native bridge matching the frozen solver receipt')
hispid.build_bridge=lambda **kwargs:(library,metadata['bridge_source_sha256'])
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import operator_data,add_fixed_fields
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_curved_verify import cartesian_adm_constraints
sampler=BinaryCTTSampler.from_archive(archive/'solution.npz')
g=sampler.core;c=sampler.core_coefficients
if getattr(g,'constrained_components',None)!=(1,2,3):raise ValueError('This observer requires the declared vector-only representation')
old_dir=Path(__file__).parent/'fine01';old=json.loads((old_dir/'report.json').read_text());saved=np.load(old_dir/'profiles.npz')
x=saved['cross_points'];labels=saved['cross_labels'];oldM=saved['cross_M_norm'];oldH=saved['cross_H']
if g.coefficient_shape[:2]!=(56,72):raise ValueError('Matched fine coordinate grid changed')
report=dict(status='matched-core-causal-check-not-global-qualification',archive=str(archive),archive_sha256=hashlib.sha256((archive/'solution.npz').read_bytes()).hexdigest(),
    original_probe_archive=str(old_dir),original_points_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
    sampler_source=str(sys.modules['hyperboloidal_binary_sampler'].__file__),core_source=str(sys.modules['hyperboloidal_binary_core'].__file__),
    source_sha256={name:hashlib.sha256((archive/'source_snapshot'/name).read_bytes()).hexdigest() for name in ('hyperboloidal_binary_core.py','hyperboloidal_prolate.py','hyperboloidal_binary_sampler.py','hyperboloidal_binary_solver.py','hyperboloidal_curved.py')},
    native_bridge=str(library),configuration=sampler.archive_config,normalization='Unscaled physical code units; explicit core fields, including points outside the auto export handoff.')

def evaluate(points,jets=None,free=None):
    jets=g.sample(c,points,partials=sampler._core_partials) if jets is None else jets
    free=sampler.core_free_data.sample(points) if free is None else free
    op=CurvedCTTOperator(operator_data(free));v,grad,hess=add_fixed_fields(jets,free)
    raw=op.residual(v,grad,hess);H,M=op.physical_constraints(raw,v[:,0])
    inv=free['hinv']*(free['omega']**2/v[:,0]**4)[:,None,None]
    N=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
    return H,M,N
results=[evaluate(x[i:i+256]) for i in range(0,len(x),256)]
H,M,N=(np.concatenate([v[k] for v in results]) for k in range(3))
report['categories']={}
for label in dict.fromkeys(labels):
    select=labels==label;indices=np.flatnonzero(select);ih=indices[np.argmax(abs(H[select]))];im=indices[np.argmax(N[select])]
    report['categories'][label]=dict(points=int(select.sum()),old_H_linf=float(max(abs(oldH[select]))),new_H_linf=float(max(abs(H[select]))),
        old_M_norm_linf=float(max(oldM[select])),new_M_norm_linf=float(max(N[select])),H_max_xyz=x[ih].tolist(),M_max_xyz=x[im].tolist())
# Native collocation kernel vs cached sampler with each component's own basis.
irs=np.array(old['selection']['radial_indices']);js=np.array(old['selection']['polar_indices'])
np.testing.assert_array_equal(g.b*(1+g.t[irs])/(1-g.t[irs]),old['selection']['axis_radii'])
i,j,k=np.meshgrid(irs,js,np.arange(g.nphi),indexing='ij');ids=((i*g.coefficient_shape[1]+j)*g.nphi+k).ravel();xn=g.xyz[ids]
alljets=g.field_jets(c);native={key:val[ids] for key,val in alljets.items()};del alljets
sample=g.sample(c,xn,partials=sampler._core_partials)
free={key:val[ids] for key,val in sampler.problem.cf.items() if isinstance(val,np.ndarray) and val.ndim and val.shape[0]==g.npoints}
hn,mn,nn=evaluate(xn,native,free);hs,ms,ns=evaluate(xn,sample,free)
report['native_kernel_check']=dict(**{key+'_difference_linf':float(np.max(abs(native[key]-sample[key]))) for key in native},
    M_covector_difference_linf=float(np.max(abs(mn-ms))),native_M_norm_linf=float(max(nn)),sample_M_norm_linf=float(max(ns)))
# Tail amplitudes are representation dependent, so retain normalized values.
nt,ne,nm=g.coefficient_shape
cc=dct(dct(c[::-1,::-1],type=2,axis=0),type=2,axis=1)/(nt*ne);cc[0]*=.5;cc[:,0]*=.5
report['vector_mode_tails']={}
for mode in [0,1,-1,2,-2]:
    q=cc[:,:,g.modes.index(mode),1:];full=float(np.linalg.norm(q));rad=float(np.linalg.norm(q[-4:]));pol=float(np.linalg.norm(q[:,-4:]))
    prior=old['coefficient_tails'][str(mode)]
    report['vector_mode_tails'][str(mode)]=dict(old=prior,new=dict(full_l2=full,radial_last4=rad,polar_last4=pol,
        radial_last4_fraction=rad/full,polar_last4_fraction=pol/full),normalized_radial_improvement=(prior['radial_last4']/prior['full_l2'])/(rad/full),
        normalized_polar_improvement=(prior['polar_last4']/prior['full_l2'])/(pol/full))
scalar=cc[:,:,:,0];oldscalar=saved['modal_chebyshev_coefficients'][:,:,:,0]
report['scalar_same_basis_tail']=dict(old_full=float(np.linalg.norm(oldscalar)),new_full=float(np.linalg.norm(scalar)),
    old_radial_last4=float(np.linalg.norm(oldscalar[-4:])),new_radial_last4=float(np.linalg.norm(scalar[-4:])),
    old_polar_last4=float(np.linalg.norm(oldscalar[:,-4:])),new_polar_last4=float(np.linalg.norm(scalar[:,-4:])))
# Independent core gamma/K observer at new extrema and the original two peaks.
indices=np.unique([np.argmax(abs(H)),np.argmax(N),np.argmax(oldM)])
observer=np.concatenate((x[indices],np.array([[.42997850017916606,-.004299928333691666,0.]])))
report['independent_core_observer']=dict(points=observer.tolist(),steps=[])
for step in [2e-4,1e-4,5e-5,2.5e-5]:
    observed=cartesian_adm_constraints(lambda y:sampler.physical(y,patch='core'),observer,step)
    report['independent_core_observer']['steps'].append(dict(step=step,H=observed['H'].tolist(),M_norm=observed['M_norm'].tolist()))
report['focus_tau']=dict(components=list(g.constrained_components),shape=list(g.focus_constraint_values(c,scaled=False).shape),
    raw_linf=float(np.max(abs(g.focus_constraint_values(c,scaled=False)))),scaled_linf=float(np.max(abs(g.focus_constraint_values(c)))))
report['elapsed_seconds']=time.monotonic()-start
report['limits']='Same fine coordinates and same original finite probe set; complete explicit-core residual and correctly dispatched scalar/vector bases. This causal check does not replace independent global/export convergence tests.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'profiles.npz',points=x,labels=labels,old_H=oldH,new_H=H,old_M_norm=oldM,new_M=M,new_M_norm=N,modal_chebyshev_coefficients=cc)
(out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(categories=report['categories'],m1=report['vector_mode_tails']['1'],native=report['native_kernel_check'],seconds=report['elapsed_seconds']),indent=2),flush=True)
