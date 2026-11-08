"""Bounded geometry-callback readiness only; NEVER calls a horizon finder."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository-root',type=Path,required=True)
args=parser.parse_args();root=args.repository_root.resolve();out=Path(__file__).resolve().parent
archive=out.parent;frozen=archive/'source_snapshot';start=time.monotonic()
sys.path.insert(0,str(frozen))
import hyperboloidal_hispid as bridge
saved=json.loads((archive/'report.json').read_text())
library=root/'build-hyperboloidal/hispid-bridge/libhispid-hyperboloidal-e8444da72e5d0afd.so'
receipt=json.loads(library.with_name('e8444da72e5d0afd.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert receipt['sources']==saved['bridge_source_sha256']
assert sha(library)==saved['native_bridge_sha256']
bridge.build_bridge=lambda **kw:(library,receipt['sources'])
from hyperboloidal_binary_sampler import BinaryCTTSampler
sampler=BinaryCTTSampler.from_archive(archive/'solution.npz')
centers=np.array([p['center'] for p in sampler.free_data.punctures])
radii=np.array([h.liu_coefficient*sampler.free_data.k for h in sampler.free_data.holes])
i=np.arange(12)+.37;z=1-2*i/12;angle=np.pi*(3-np.sqrt(5))*i
n=np.stack((np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z),axis=-1)
axes=np.concatenate((np.eye(3),-np.eye(3)))
points=np.concatenate([np.concatenate([center+factor*radius*n for factor in (.7,1.,1.3)]+[center+radius*axes]) for center,radius in zip(centers,radii)])
t=time.monotonic();data=sampler.physical(points);batch_seconds=time.monotonic()-t
assert all(np.all(np.isfinite(data[k])) for k in ('gamma','K_cov','dgamma'))
eigen=np.linalg.eigvalsh(data['gamma']);assert eigen.min()>0
phi=sampler.conformal(points)['phi'];assert phi.min()>0
# Exercise precisely the one-point tensor shapes required by the C callback.
t=time.monotonic()
for point in points[:12]:
 f=sampler.physical(point[None])
 assert f['gamma'].shape==(1,3,3) and f['K_cov'].shape==(1,3,3) and f['dgamma'].shape==(1,3,3,3)
pointwise_seconds=time.monotonic()-t
chosen=points[[0,12,24,42,54,66]];exact=sampler.physical(chosen)['dgamma'];derivatives=[]
for spacing in (1e-6,5e-7):
 offsets=np.concatenate([np.array([-2.,-1.,1.,2.])[:,None]*axis[None] for axis in np.eye(3)])
 g=sampler.physical((chosen[:,None]+spacing*offsets[None]).reshape(-1,3))['gamma'].reshape(len(chosen),3,4,3,3)
 fd=np.einsum('s,pasij->pija',np.array([1.,-8.,8.,-1.])/12,g)/spacing
 delta=fd-exact
 derivatives.append(dict(spacing=spacing,absolute_linf=float(abs(delta).max()),relative_frobenius=float(np.linalg.norm(delta)/np.linalg.norm(exact))))
fastflow_receipts=[]
for path in (root/'build-hyperboloidal/fastflow-bridge').glob('*.json'):
 d=json.loads(path.read_text());changed=[name for name,digest in d['dependencies'].items() if not Path(name).is_file() or sha(name)!=digest]
 image=path.with_name('libhyperboloidal-fastflow-'+path.stem+'.so')
 fastflow_receipts.append(dict(path=str(path),sha256=sha(path),native_dependencies_unchanged=not changed,changed_dependencies=changed,library_sha256=sha(image),matches_recorded_library=sha(image)==d['library_sha256']))
physical=json.loads((archive/'independent-validation-01/report.json').read_text())
report=dict(status='callback-ready-for-bounded-diagnostic-only-physically-unqualified',finder_calls=0,horizon_searches=0,evolutions=0,
 archive_sha256=sha(archive/'solution.npz'),source_snapshot_sha256={p.name:sha(p) for p in frozen.glob('*.py')},audit_sha256=sha(__file__),native_bridge_sha256=sha(library),
 seed_centers=centers.tolist(),seed_initial_radii=radii.tolist(),seed_radius_qualification='Unboosted isolated Liu coordinate horizon radii are initial guesses only; no actual binary horizon was located.',
 sample_points=len(points),sample_radius_factors=[.7,1.,1.3],ordinary_axis_points_per_hole=6,all_points_in_automatic_core=bool(np.all(np.linalg.norm(points,axis=1)<sampler.switch_radius)),maximum_global_radius=float(np.linalg.norm(points,axis=1).max()),automatic_patch_switch=sampler.switch_radius,
 minimum_metric_eigenvalue=float(eigen.min()),maximum_metric_condition_number=float(np.max(eigen[:,-1]/eigen[:,0])),minimum_sampled_phi=float(phi.min()),all_physical_jets_finite=True,
 callback_tensor_shapes='gamma,K_cov:(1,3,3); dgamma:(1,3,3,3), derivative last; C++ adapter transposes to derivative first',batch_seconds=batch_seconds,pointwise_12_calls_seconds=pointwise_seconds,metric_first_jet_checks=derivatives,
 existing_fastflow_builds=fastflow_receipts,
 existing_independent_physical_maxima={k:physical['physical_observer'][-1][k] for k in ('H_linf','M_covector_linf','M_norm_linf')},
 interpretation='Mechanical geometry callback is ready for a separately bounded built-in FastFlow diagnostic. A converged surface would be a MOTS of the represented slice, not a demonstrated constraint-satisfying vacuum binary. Current near-puncture momentum defects make individual horizon masses/spins provisional. Seed centers are fixed initial-data centers, not an evolved puncture track. Built-in coordinate-rotation spin is not an approximate-Killing-vector spin. No horizon finder was invoked.',
 suggested_future_diagnostic=dict(two_individual_horizons=True,initial_radii='recorded Liu seed radii; bounded displaced/perturbed-seed consistency if first searches succeed',native_expansion_rms_tolerance=1e-8,angular_orders_to_compare=[12,24],lmax=8,max_seconds_per_search=120,max_geometry_samples_per_search=200000,qualification='Only after separately authorized; preserve finder failure/complete-surface/geometry-budget records and report near-horizon constraints.'),
 seconds=time.monotonic()-start)
np.savez_compressed(out/'samples.npz',points=points,gamma=data['gamma'],K_cov=data['K_cov'],dgamma=data['dgamma'],metric_eigenvalues=eigen)
(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:report[k] for k in ('status','sample_points','minimum_metric_eigenvalue','maximum_metric_condition_number','metric_first_jet_checks','pointwise_12_calls_seconds','seconds')},indent=2))
