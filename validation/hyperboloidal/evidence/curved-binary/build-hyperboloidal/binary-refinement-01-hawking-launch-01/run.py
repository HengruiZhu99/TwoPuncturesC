from pathlib import Path
import json,os,subprocess,time
here=Path(__file__).resolve().parent
stage=here.parent/"binary-refinement-01"
python="/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python"
cmd=[python,str(here/"source_snapshot/validation/hyperboloidal/diagnose_hawking_mass.py"),"--archive",str(stage/"solution.npz"),"--output",str(stage/"hawking-diagnostic-01"),"--radii",".94",".97",".99","--orders","12","24","36"]
env=dict(os.environ,PYTHONPATH=str(here/"source_snapshot/python"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
start=time.monotonic()
try:
 with (here/"run.log").open("w") as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=120)
 receipt=dict(status="completed" if r.returncode==0 else "failed",returncode=r.returncode,seconds=time.monotonic()-start,command=cmd)
except Exception as e:receipt=dict(status="failed",error=str(e),seconds=time.monotonic()-start,command=cmd)
(here/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt),flush=True)
