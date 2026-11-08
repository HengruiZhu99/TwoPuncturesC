from pathlib import Path
import json,os,subprocess,time
here=Path(__file__).resolve().parent
python="/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python"
command=[python,"-m","hyperboloidal_fastflow","--solution",str(here.parent/"binary-scalar-window-01/solution.npz"),"--output",str(here.parent/"binary-scalar-window-01/fastflow-diagnostic-01"),"--lmax","8","--ntheta","12","--iterations","300","--seconds","120"]
env=dict(os.environ,PYTHONPATH=str(here/"source_snapshot/python"),PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
start=time.monotonic()
try:
 with (here/"run.log").open("w") as log:result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=330)
 receipt=dict(status="completed" if result.returncode==0 else "failed",returncode=result.returncode,seconds=time.monotonic()-start,command=command)
except Exception as error:receipt=dict(status="failed",error=str(error),seconds=time.monotonic()-start,command=command)
(here/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt),flush=True)
