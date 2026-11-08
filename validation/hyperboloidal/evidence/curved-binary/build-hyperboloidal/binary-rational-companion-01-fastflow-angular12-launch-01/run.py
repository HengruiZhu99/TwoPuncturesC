from pathlib import Path
import hashlib,json,os,signal,subprocess,time
here=Path(__file__).resolve().parent
frozen=here.parent/'binary-rational-companion-01-fastflow-launch-01/source_snapshot/python'
python='/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python'
command=[python,str(here/'worker.py')]
env=dict(os.environ,PYTHONPATH=str(frozen),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
(here/'command.json').write_text(json.dumps(dict(command=command,worker_sha256=hashlib.sha256((here/'worker.py').read_bytes()).hexdigest(),environment={k:env[k]for k in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},external_timeout_seconds=480),indent=2)+'\n')
start=time.monotonic();process=None
try:
 with (here/'run.log').open('w')as log:
  process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  code=process.wait(timeout=480)
 receipt=dict(status='completed'if code==0 else'failed',returncode=code,seconds=time.monotonic()-start)
except Exception as error:
 if process is not None and process.poll()is None:os.killpg(process.pid,signal.SIGKILL);process.wait()
 receipt=dict(status='failed',error=str(error),seconds=time.monotonic()-start)
(here/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
