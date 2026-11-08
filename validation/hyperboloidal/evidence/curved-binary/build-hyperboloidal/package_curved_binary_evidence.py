"""Copy completed evidence without rewriting the original numerical records."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
root=Path(__file__).resolve().parents[1];build=root/'build-hyperboloidal'
out=root/'validation/hyperboloidal/evidence/curved-binary'
out.mkdir(parents=True,exist_ok=False)
names=['binary-pilot-01','binary-core-zero-pilot','binary-focused-01','binary-focus-cap-one-01','binary-focus-cap-one-02','binary-refined-01','binary-refined-02','binary-focused-01-step-audit','binary-focused-01-geometric-weight-audit','focus-order-one-controls','binary-configs','hispid-bridge']
files=[]
for name in names:
 files.extend(p for p in (build/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 p=build/(name+'.log')
 if p.is_file():files.append(p)
coupled=build/'binary-core-zero-pilot-coupled-n12-01'
files.extend(p for p in coupled.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.bin' and p.name!='coupled-initial-probe')
files.extend([build/'curved-tests-04.log',build/'libHyperboloidalKrylov.dylib',Path(__file__)])
origins={}
for source in files:
 relative=source.relative_to(root);target=out/relative
 if source.name=='curved-tests-04.log':target=out/'tests/2026-11-07-stage-04-106-tests.log'
 target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
 raw=source.read_bytes();assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(raw).digest()
 origins[str(target.relative_to(out))]=dict(source=str(relative),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
manifest=dict(format_version=1,created_utc=datetime.now(timezone.utc).isoformat(),source_checkout=str(root),
 qualification='NO ACCEPTED BINARY INITIAL DATA. All binary states remain physically unqualified. Native weighted convergence is not physical validation.',
 included_completed_stages=names,excluded=['all raw .bin N12 arrays','N12 compiled executable','Python bytecode','other continuing or future stages'],
 stage_test_record=dict(path='tests/2026-11-07-stage-04-106-tests.log',tests=106,status='passed',qualification='dated pre-analytic-product-PC stage only; not the future final suite count'),
 files=origins)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(output=str(out),files=len(origins),bytes=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())),indent=2))
