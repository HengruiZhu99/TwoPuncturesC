from pathlib import Path
import hashlib,json,os,signal,subprocess,time
here=Path(__file__).resolve().parent
context=json.loads((here/'context.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(context['archive'])==context['archive_sha256']
report=json.loads((Path(context['archive']).parent/'report.json').read_text())
for name,h in report['implementation_sha256'].items():assert sha(here/'source_snapshot/python'/name)==h,name
for name,h in context['snapshot_sha256'].items():assert sha(here/'source_snapshot'/name)==h,name
python='/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python'
command=[python,'-m','hyperboloidal_fastflow','--solution',context['archive'],'--output',str(Path(context['archive']).parent/'fastflow-diagnostic-01'),'--lmax','8','--ntheta','12','--iterations','300','--seconds','240','--flow-alpha','.02']
env=dict(os.environ,PYTHONPATH=str(here/'source_snapshot/python'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
(here/'command.json').write_text(json.dumps(dict(command=command,environment={k:env[k]for k in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}),indent=2)+'\n')
start=time.monotonic();process=None
try:
 with (here/'run.log').open('w')as log:
  process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  code=process.wait(timeout=context['external_timeout_seconds'])
 stable=all(sha(here/'source_snapshot'/name)==h for name,h in context['snapshot_sha256'].items())
 assert stable
 receipt=dict(status='completed'if code==0 else'failed',returncode=code,seconds=time.monotonic()-start,command=command,frozen_source_unchanged=stable)
except Exception as error:
 if process is not None and process.poll()is None:os.killpg(process.pid,signal.SIGKILL);process.wait()
 receipt=dict(status='failed',error=str(error),seconds=time.monotonic()-start,command=command)
(here/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
