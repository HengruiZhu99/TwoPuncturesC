"""Archive only completed scalar-sum / broad-window stages and controls."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
root=Path(__file__).resolve().parents[1];out=root/'validation/hyperboloidal/evidence/curved-binary'
p=out/'manifest.json';manifest=json.loads(p.read_text())
new_stages=['binary-focus-cap-one-sum-01','binary-focus-cap-one-broad-01','vector-cutoff-split-control-01']
new_files=[];aliases={}
for name in new_stages:
 directory=root/'build-hyperboloidal'/name
 for source in directory.rglob('*'):
  if not source.is_file() or '__pycache__' in source.parts:continue
  if 'spectral-audit' in source.parts:continue # added separately only once its owner declares it stable
  if source.name=='checkpoint.npz':
   solution=source.with_name('solution.npz')
   digest=hashlib.sha256(source.read_bytes()).hexdigest()
   assert digest==hashlib.sha256(solution.read_bytes()).hexdigest()
   aliases[str(source.relative_to(root))]=dict(identical_to=str(solution.relative_to(root)),sha256=digest,bytes=source.stat().st_size,reason='byte-identical checkpoint omitted; unique saved solution retained')
   continue
  new_files.append((source,source.relative_to(root)))
 log=root/'build-hyperboloidal'/(name+'.log')
 if log.exists():new_files.append((log,log.relative_to(root)))
for name in ['focus-cap-one-sum.json','focus-cap-one-sum-broad.json']:
 source=root/'build-hyperboloidal/binary-configs'/name;new_files.append((source,source.relative_to(root)))
for relative in ['validation/hyperboloidal/audit_vector_cutoff_split.py','tests/test_hyperboloidal_vector_cutoff_split.py','tests/test_hyperboloidal_binary_transfer.py','tests/test_hyperboloidal_scalar_split.py','tests/test_hyperboloidal_hispid.py']:
 source=root/relative;new_files.append((source,Path('stage-05-source')/relative))
source=root/'build-hyperboloidal/curved-tests-05.log';new_files.append((source,Path('tests/2026-11-07-stage-05-112-tests.log')))
new_files.append((Path(__file__),Path('build-hyperboloidal')/Path(__file__).name))
# Preserve the exact provider used by the standalone split control, before its optional argument was added.
control=json.loads((root/'build-hyperboloidal/vector-cutoff-split-control-01/report.json').read_text())
for relative,digest in control['source_sha256'].items():
 if relative=='python/hyperboloidal_hispid.py':source=root/'build-hyperboloidal/binary-focus-cap-one-sum-01/source_snapshot/hyperboloidal_hispid.py'
 else:source=root/relative
 assert hashlib.sha256(source.read_bytes()).hexdigest()==digest,(relative,source)
 new_files.append((source,Path('build-hyperboloidal/vector-cutoff-split-control-01/source_snapshot')/relative))
for source,relative in new_files:
 target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
 data=source.read_bytes()
 if target.exists():assert target.read_bytes()==data,relative
 else:shutil.copy2(source,target)
 manifest['files'][str(relative)]=dict(source=str(source.relative_to(root)),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
manifest['omitted_identical_aliases']=aliases
manifest['included_completed_stages']+=new_stages
manifest['updated_utc']=datetime.now(timezone.utc).isoformat()
manifest['active_run_excluded_at_packaging']='binary-refinement-01; ongoing, not evidence in this bundle'
manifest['stage_test_records']=[manifest.pop('stage_test_record'),dict(path='tests/2026-11-07-stage-05-112-tests.log',tests=112,status='passed',seconds=30.590,qualification='post analytic-product preconditioner, transfer, and optional broad vector-window stage; does not certify later source')]
manifest['package_payload_bytes']=sum(entry['bytes'] for entry in manifest['files'].values())
p.write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(files=len(manifest['files']),payload_bytes=manifest['package_payload_bytes'],aliases=aliases),indent=2))
