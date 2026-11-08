"""Read-only native finder identity comparison for every completed candidate."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--baseline',required=True,type=Path)
p.add_argument('--candidates',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args();base=json.loads(a.baseline.read_text());expected=base['finder_provenance']
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
adapter_suffixes=('python/hyperboloidal_fastflow.py',
                  'validation/hyperboloidal/measure_binary_horizons.py')
def adapter_hashes(report):
 return {suffix:next((value for path,value in report['source_sha256'].items()
                     if path.endswith('/'+suffix)),None) for suffix in adapter_suffixes}
expected_adapters=adapter_hashes(base)
results=[]
for path in sorted(a.candidates.rglob('horizons.json')):
 report=json.loads(path.read_text());provenance=report['finder_provenance'];errors=[]
 for key in ('library_sha256','dependencies'):
  if provenance.get(key)!=expected[key]:errors.append('report '+key+' differs')
 if adapter_hashes(report)!=expected_adapters:errors.append('Python finder adapter/driver source differs')
 for i,h in enumerate(report['horizons']):
  for key in ('library_sha256','dependencies'):
   if h['provenance'].get(key)!=expected[key]:errors.append(f'horizon {i} '+key+' differs')
 if report.get('source_changes'):errors.append('measurement source changed during run')
 results.append(dict(path=str(path.resolve()),sha256=digest(path),complete=len(report['horizons'])==2,
  matched=not errors,errors=errors,native_library_sha256=provenance.get('library_sha256')))
out=dict(status='pass' if results and all(r['matched'] for r in results) else 'failed' if results else 'no completed measurements yet',
 baseline=str(a.baseline.resolve()),baseline_sha256=digest(a.baseline),
 expected_library_sha256=expected['library_sha256'],
 expected_adapter_sha256=expected_adapters,
 expected_dependencies_sha256=hashlib.sha256(json.dumps(expected['dependencies'],sort_keys=True).encode()).hexdigest(),
 measurements=results,scope='Native finder library bytes and complete dependency hashes in each report and every horizon, plus Python finder adapter/measurement driver source; read-only, no flow/solver changes.')
if a.output.exists():raise FileExistsError(a.output)
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
