from pathlib import Path
import json,os,subprocess,time
root=Path(__file__).resolve().parent
python="/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python"
snapshot=root/"source_snapshot"
command=[python,str(snapshot/"validation/hyperboloidal/audit_coupled_initial.py"),"--solution",str(root.parent/"binary-core-zero-pilot/solution.npz"),"--output",str(root/"run"),"--sampler-factory","hyperboloidal_evolution_export:binary_archive_exporter"]
env=dict(os.environ,PYTHONPATH=str(snapshot/"python"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
(root/"launch-command.json").write_text(json.dumps(dict(command=command,environment={k:env[k] for k in ["PYTHONPATH","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]}),indent=2)+"\n")
start=time.monotonic()
try:
    with (root/"launch.log").open("w") as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    receipt=dict(status="completed" if result.returncode==0 else "failed",returncode=result.returncode,seconds=time.monotonic()-start)
except Exception as error:
    receipt=dict(status="failed",error=str(error),seconds=time.monotonic()-start)
(root/"launch-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt),flush=True)
