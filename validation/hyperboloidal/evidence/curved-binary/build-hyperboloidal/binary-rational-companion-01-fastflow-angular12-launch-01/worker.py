"""One fixed-geometry angular refinement of the previous hole0 search."""
from pathlib import Path
import hashlib,json
import numpy as np
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_fastflow import BuiltinFastFlow
ROOT=Path('/Users/hz0693/.codex/worktrees/hyperboloidal-initial-data/TwoPuncturesC-trumpet')
OLD=ROOT/'build-hyperboloidal/binary-rational-companion-01-fastflow-launch-01'
CASE=ROOT/'build-hyperboloidal/binary-rational-companion-01'
HERE=Path(__file__).resolve().parent
OUT=CASE/'fastflow-angular12-hole0-01'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
context=json.loads((OLD/'context.json').read_text())
assert sha(CASE/'solution.npz')==context['archive_sha256']
for name,h in context['snapshot_sha256'].items():assert sha(OLD/'source_snapshot'/name)==h,name
builds=list((OLD/'source_snapshot/build-hyperboloidal/fastflow-bridge').glob('*.json'));assert len(builds)==1
provenance=json.loads(builds[0].read_text())
for name,h in provenance['dependencies'].items():assert sha(name)==h,name
library=builds[0].with_name('libhyperboloidal-fastflow-'+builds[0].stem+'.so')
assert sha(library)==provenance['library_sha256']
OUT.mkdir(parents=True,exist_ok=False)
sampler=BinaryCTTSampler.from_archive(CASE/'solution.npz')
finder=BuiltinFastFlow(sampler.physical,library=library);finder.provenance=provenance
hole=sampler.free_data.holes[0]
center=np.array(hole.center)*sampler.free_data.k
radius=hole.liu_coefficient*sampler.free_data.k
previous=json.loads((CASE/'fastflow-diagnostic-01/hole-0.result.json').read_text())
np.testing.assert_array_equal(center,previous['center']);assert radius==previous['initial_radius']
record=dict(qualification='One controlled angular refinement of provisional N40 rational4/global-core hole0. No physical binary acceptance or eccentricity claim.',archive=str(CASE/'solution.npz'),archive_sha256=context['archive_sha256'],previous_result=str(CASE/'fastflow-diagnostic-01/hole-0.result.json'),previous_result_sha256=sha(CASE/'fastflow-diagnostic-01/hole-0.result.json'),frozen_runtime_source=str(OLD/'source_snapshot'),snapshot_sha256=context['snapshot_sha256'],library=str(library),library_sha256=sha(library),parameters=dict(lmax=12,ntheta=16,iterations=300,flow_alpha=.02,expansion_tolerance=1e-8,mass_tolerance=1e-10,seconds=420,maximum_samples=200000,center=center.tolist(),radius=radius),controlled_change='Only lmax8→12 and ntheta12→16; wall allowance240→420seconds permits the larger angular quadrature. Identical archive/sampler/bridge, center/radius, flow and tolerances; hole0 only.',driver_sha256=sha(__file__))
(OUT/'context.json').write_text(json.dumps(record,indent=2)+'\n')
result=finder.find(center,radius,OUT/'hole-0',lmax=12,ntheta=16,iterations=300,flow_alpha=.02,expansion_tolerance=1e-8,mass_tolerance=1e-10,seconds=420,maximum_samples=200000)
record.update(result=result,previous_last_rms=previous['last_expansion_rms'],rms_ratio=result['last_expansion_rms']/previous['last_expansion_rms'],source_unchanged=all(sha(OLD/'source_snapshot'/name)==h for name,h in context['snapshot_sha256'].items()),native_dependencies_unchanged=all(sha(name)==h for name,h in provenance['dependencies'].items()))
assert record['source_unchanged'] and record['native_dependencies_unchanged']
(OUT/'comparison.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:result.get(k)for k in ('status','found','iterations','geometry_samples','seconds','last_expansion_rms','mass','dimensionless_spin')}),flush=True)
