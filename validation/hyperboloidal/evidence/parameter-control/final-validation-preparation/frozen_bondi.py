"""Run the existing charge observer with a saved horizon context's geometry.

This wrapper makes no changes to the runtime hashed by the active controller.
The native seed library is selected explicitly; no build is performed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--context',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--orders',type=int,nargs='+',default=[12,24,36])
p.add_argument('--radii',type=float,nargs='+',default=[.97,.98,.99,.995])
args=p.parse_args()
if len(args.orders)<2 or min(args.orders)<2:p.error('at least two angular orders >=2 required')
root=Path(__file__).resolve().parents[3]
ctx=json.loads(args.context.read_text())
archive=Path(ctx['solution']).resolve()
snapshot=Path(ctx['source_snapshot']).resolve()
native=Path(ctx['native_seed_library']).resolve()
if digest(archive)!=ctx['archive_sha256']:
    raise ValueError('context archive hash mismatch')
if digest(native)!=ctx['native_seed_library_sha256']:
    raise ValueError('context native seed library hash mismatch')
metadata=json.loads((snapshot.parent/'report.json').read_text())
snapshot_hashes={str(f):digest(f) for f in snapshot.glob('*.py')}
sys.path.insert(0,str(snapshot))
import hyperboloidal_hispid as hispid
hispid.build_bridge=lambda **kwargs:(native,metadata['bridge_source_sha256'])
driver=root/'validation/hyperboloidal/diagnose_bondi.py'
spec=importlib.util.spec_from_file_location('saved_bondi_driver',driver)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
report=module.diagnose(archive,args.output,tuple(args.orders),tuple(args.radii))
loaded={name:dict(path=str(Path(m.__file__).resolve()),sha256=digest(m.__file__))
        for name,m in sys.modules.items()
        if name.startswith('hyperboloidal_') and getattr(m,'__file__',None)}
outside=[name for name,m in loaded.items() if Path(m['path']).parent!=snapshot]
changed=[name for name,sha in snapshot_hashes.items() if digest(name)!=sha]
receipt=dict(status='complete' if not outside and not changed else 'source-provenance-failed',
    context=str(args.context.resolve()),context_sha256=digest(args.context),
    archive=str(archive),archive_sha256=digest(archive),
    observer=str(driver),observer_sha256=digest(driver),wrapper_sha256=digest(__file__),
    native_seed_library=str(native),native_seed_library_sha256=digest(native),
    geometry_modules=loaded,modules_outside_snapshot=outside,source_changes=changed,
    report_sha256=digest(args.output/'report.json'),
    qualification='Fixed-cut monitors on the calibrated saved geometry; no evolution, eccentricity, AKV or continuum-error qualification.')
(args.output/'frozen-context-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(status=receipt['status'],charges=report['charges'][-1],
                     finest_quadrature_change=report['finest_quadrature_change'],
                     hawking_spheres=report['hawking_spheres']),indent=2))
if outside or changed:raise SystemExit(1)
