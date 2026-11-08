"""Compare production ABI3 with frozen ABI2 controls; no solve."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('frozen_rational_control',HERE/'control.py')
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData

old=np.load(HERE/'legacy-before-abi3.npz');points=old['points']
kwargs=dict(scalar_seed='sum',background_vector='core-zero',scalar_outer_window=(.6,.6402906611935943),log_profile='global')
compact=HiSpIDHyperboloidalFreeData(**kwargs)
rational=HiSpIDHyperboloidalFreeData(reference=compact.reference,library=compact.library_path,companion_profile='rational4',**kwargs)
actual=rational.sample(points);baseline=compact.sample(points)
scratch_library=Path(json.loads((HERE/'report.json').read_text())['native_library'])
scratch=control.HiSpIDHyperboloidalFreeData(reference=compact.reference,library=scratch_library,**kwargs)
expected=scratch.sample(points)
centers=np.array([p['center']for p in rational.punctures])
radius=np.min(np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=-1),axis=-1)
checks=[]
for fraction in (1.,.5,.25,.125):
    observed=control.fd_observer(rational,points,np.minimum(.001,.02*radius)*fraction)
    check=dict(step_fraction=fraction)
    for key in observed:
        target=actual['ddh' if key=='ddh_from_dh' else key]
        check[key+'_normalized_linf']=float(np.max(abs(observed[key]-target)/(1+abs(target))))
    checks.append(check)
report=dict(status='ABI3 native geometry/provider verification only; no solved binary qualification',
    abi=compact._lib.hyperboloidal_hispid_abi(),legacy_abi2_array_identity={k:bool(np.array_equal(old[k],v))for k,v in baseline.items()},
    rational_vs_scratch_normalized_linf={k:float(np.max(abs(v-expected[k])/(1+abs(expected[k]))))for k,v in actual.items()},
    fd_checks=checks,
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in
        (ROOT/'src/hyperboloidal_hispid_bridge.cpp',ROOT/'python/hyperboloidal_hispid.py',Path(__file__))})
(HERE/'production-validation.json').write_text(json.dumps(report,indent=2)+'\n')
print('legacy identical:',all(report['legacy_abi2_array_identity'].values()))
print('max production/scratch normalized difference:',max(report['rational_vs_scratch_normalized_linf'].values()))
print('last FD:',checks[-1])
