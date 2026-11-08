"""Verify/reuse the exact saved N12 probe; --run is an explicit separate action.

No production edits or evolution. Uses the unchanged audit's two complete RHS
calls, current frozen exporter, and instrumented launch/export/RHS timings.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path('/Users/hz0693/.codex/worktrees/hyperboloidal-initial-data/TwoPuncturesC-trumpet')
OLD_REL = Path('build-hyperboloidal/binary-core-zero-pilot-coupled-n12-01')
PYTHON = Path('/Users/hz0693/research/lazarus/.hispid-worktrees/TwoPuncturesC-trumpet/tmp/single-hole-venv/bin/python')
FACTORY = 'hyperboloidal_evolution_export:binary_archive_exporter'
NATIVE = Path('/Users/hz0693/.codex/worktrees/scri-ko01/hyperboloidal')
KB = Path('/Users/hz0693/.codex/worktrees/spherical-gauge-optimization/hyperboloidal/build-spherical-v26')
KS = Path('/Users/hz0693/research/hyperboloidal/kokkos')
BRIDGE_NAMES = ['src/hyperboloidal_hispid_bridge.cpp','src/HiSpID_geometry_kernels.hpp',
 'src/HiSpID_geometry_types.hpp','src/HiSpID_jets.hpp','src/HiSpID_trumpet.hpp','include/HiSpID.h']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def check_cache(root):
    old=root/OLD_REL
    prov=json.loads((old/'run/build-provenance.json').read_text())
    checks={name:sha(name)==value for name,value in prov['dependencies'].items()}
    for name in ('export_coupled_initial.cpp','audit_coupled_initial.py','audit_evolution_scri.py'):
        checks['current:'+name]=sha(root/'validation/hyperboloidal'/name)==sha(old/'source_snapshot/validation/hyperboloidal'/name)
    binary=old/'run/coupled-initial-probe'
    checks['binary']=sha(binary)==prov['binary_sha256']
    checks['configuration']=sha(old/'run/input.cfg')==prov['configuration_sha256']
    checks['current_configuration']=sha(prov['configuration_source'])==prov['configuration_sha256']
    checks['kokkos_library']=sha(KB/'kokkos/core/src/libkokkoscore.a')==prov['kokkos_library_sha256']
    checks['kokkos_config']=sha(KB/'kokkos/KokkosCore_config.h')==prov['kokkos_config_sha256']
    checks['production_HEAD']=subprocess.check_output(['git','-C',str(NATIVE),'rev-parse','HEAD'],text=True).strip()==prov['production_git_head']
    compiler=prov['command'][0]
    wrapper=Path(shutil.which(compiler)).resolve()
    backend_name=subprocess.check_output([compiler,'--showme:command'],text=True).strip()
    backend=Path(shutil.which(backend_name)).resolve()
    receipt=dict(status='cache-eligible' if all(checks.values()) else 'cache-rejected',checks=checks,
        source_provenance=str(old/'run/build-provenance.json'),source_provenance_sha256=sha(old/'run/build-provenance.json'),
        cached_binary=str(binary),binary_sha256=sha(binary),cached_configuration=str(old/'run/input.cfg'),
        configuration_sha256=prov['configuration_sha256'],historical_build_command=prov['command'],
        current_compiler=dict(command=compiler,resolved_wrapper=str(wrapper),wrapper_sha256=sha(wrapper),
            backend_name=backend_name,resolved_backend=str(backend),backend_sha256=sha(backend),
            version=subprocess.check_output([compiler,'--version'],text=True)),
        compiler_comparison='Historical receipt did not record compiler executable hashes/version. Current command/flags and builder bytes match, but historical compiler-byte identity is unproven. Reuse executes the exact recorded binary; no rebuild is performed.',
        scope='Two complete CPU shared-operator RHS calls, N12 SMR+shell; no timestep, resident GPU/MPI, symmetry projection or binary physical qualification.')
    if not all(checks.values()):raise RuntimeError('Cached artifact/source mismatch: '+str([k for k,v in checks.items()if not v]))
    return receipt,prov

def freeze(root,out,solution,reuse):
    snapshot=out/'source_snapshot'
    files=list((root/'python').glob('hyperboloidal*.py'))
    files += [root/'validation/hyperboloidal'/name for name in ('audit_coupled_initial.py','audit_evolution_scri.py','export_coupled_initial.cpp')]
    files += [root/name for name in BRIDGE_NAMES]
    hashes={name:sha(root/name) for name in BRIDGE_NAMES}
    compiler=os.environ.get('CXX','c++')
    identity=hashlib.sha256(json.dumps([hashes,compiler],sort_keys=True).encode()).hexdigest()[:16]
    library=root/f'build-hyperboloidal/hispid-bridge/libhispid-hyperboloidal-{identity}.so'
    native_receipt=root/f'build-hyperboloidal/hispid-bridge/{identity}.json'
    if not library.exists() or not native_receipt.exists():raise RuntimeError('Current HiSpID bridge cache is unavailable; prepare it separately before this audit')
    assert json.loads(native_receipt.read_text())['sources']==hashes
    files += [library,native_receipt]
    recorded={}
    for source in files:
        relative=source.relative_to(root);dest=snapshot/relative
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);recorded[str(relative)]=sha(dest)
    shutil.copy2(solution,out/'solution.npz')
    shutil.copy2(root/OLD_REL/'run/input.cfg',out/'input.cfg')
    shutil.copy2(Path(__file__),out/'launch_cached.py')
    analyzer=Path(__file__).with_name('analyze.py')
    if analyzer.exists():shutil.copy2(analyzer,out/'analyze.py')
    context=dict(qualification='Export and scri compatibility diagnostic only on an independently unqualified binary candidate; no evolution, stability, convergence or physical-constraint acceptance.',
        solution=str(solution),solution_sha256=sha(solution),factory=FACTORY,gauge='precollapsed-core',
        source_snapshot_sha256=recorded,cache_reuse=reuse,bound_seconds=600,
        hispid_bridge_identity=identity,hispid_bridge_library_sha256=sha(library),
        source_snapshot_policy='Current source frozen at launch; original candidate and previous pilot are untouched.',
        execution='CPU complete shared SphericalTransfer3D operator, not resident GPU/MPI')
    write(out/'context.json',context)
    return context

def worker(root,out):
    sys.path[:0]=[str(out/'source_snapshot/validation/hyperboloidal'),str(out/'source_snapshot/python')]
    import audit_coupled_initial as audit
    reuse,original=check_cache(root)
    start=time.monotonic();events=[];fills=[];processes=[]
    def event(kind,**kw):events.append(dict(kind=kind,seconds=time.monotonic()-start,**kw))
    def cached_build(destination,**kw):
        assert Path(kw['root'])==NATIVE and Path(kw['kokkos_source'])==KS and Path(kw['kokkos_build'])==KB
        assert kw['compiler']==original['command'][0]
        assert sha(kw['source_file'])==sha(root/'validation/hyperboloidal/export_coupled_initial.cpp')
        shutil.copy2(reuse['cached_binary'],destination)
        assert sha(destination)==original['binary_sha256']
        event('cached_binary_copied')
        answer=dict(original);answer['cached_reuse']=reuse;answer['current_binary_path']=str(destination)
        return answer
    audit.build_probe=cached_build
    original_fill=audit.fill
    def fill(sampler,points,native):
        t=time.monotonic();event('export_started',points=len(points))
        result=original_fill(sampler,points,native)
        fills.append(dict(points=len(points),seconds=time.monotonic()-t))
        event('export_completed',points=len(points))
        return result
    audit.fill=fill
    class ObservedStream:
        def __init__(self,stream):self.stream=stream
        def __getattr__(self,name):return getattr(self.stream,name)
        def fileno(self):return self.stream.fileno()
        def record(self,line):
            for prefix,label in [('Constructing','mesh_construction_started'),('READY ','mesh_ready'),
                ('native RHS complete','native_rhs_completed'),('solved RHS complete','candidate_rhs_completed')]:
                if line.startswith(prefix):event(label,line=line.strip())
        def readline(self,*a):
            line=self.stream.readline(*a);self.record(line);return line
        def read(self,*a):
            text=self.stream.read(*a)
            for line in text.splitlines():self.record(line)
            return text
        def write(self,value):
            if value=='RUN\n':event('rhs_pair_released')
            return self.stream.write(value)
    real_popen=subprocess.Popen
    def popen(*a,**kw):
        p=real_popen(*a,**kw);processes.append(p)
        event('native_process_started');p.stdout=ObservedStream(p.stdout);p.stdin=ObservedStream(p.stdin)
        return p
    audit.subprocess=SimpleNamespace(**dict(vars(subprocess),Popen=popen))
    sys.argv=[str(out/'source_snapshot/validation/hyperboloidal/audit_coupled_initial.py'),
        '--solution',str(out/'solution.npz'),'--output',str(out/'run'),
        '--configuration',str(out/'input.cfg'),'--sampler-factory',FACTORY]
    try:
        event('audit_started');audit.main();event('audit_completed')
    finally:
        for p in processes:
            if p.poll() is None:p.kill();p.wait()
        times={q['kind']:q['seconds']for q in events}
        intervals={}
        for name,a,b in [('sampler_setup','cached_binary_copied','native_process_started'),
                        ('mesh_setup','native_process_started','mesh_ready'),
                        ('native_rhs_diagnostics_io','rhs_pair_released','native_rhs_completed'),
                        ('candidate_rhs_diagnostics_io','native_rhs_completed','candidate_rhs_completed')]:
            if a in times and b in times:intervals[name]=times[b]-times[a]
        intervals['batched_field_export']=sum(q['seconds']for q in fills)
        write(out/'timing.json',dict(events=events,fill_calls=fills,phase_seconds=intervals,
            qualification='Wall-clock event timing; each RHS interval includes boundary audit and binary output, not a pure kernel benchmark. No pointwise Python geometry callback is used.'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository-root',type=Path,default=ROOT)
    parser.add_argument('--solution',type=Path)
    parser.add_argument('--output',type=Path)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-only',action='store_true')
    modes.add_argument('--run',action='store_true')
    modes.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();root=args.repository_root.resolve()
    if args.worker:worker(root,args.output.resolve());return
    reuse,_=check_cache(root)
    if args.check_only:
        dest=Path(__file__).with_name('reuse-check.json');write(dest,reuse)
        print(json.dumps(dict(status=reuse['status'],checks=len(reuse['checks']),report=str(dest))));return
    if args.solution is None or args.output is None:parser.error('--run requires --solution and --output')
    solution=args.solution.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();process=None;receipt={}
    try:
        freeze(root,out,solution,reuse)
        command=[str(PYTHON),str(out/'launch_cached.py'),'--worker','--repository-root',str(root),'--output',str(out)]
        env=dict(os.environ,PYTHONPATH=str(out/'source_snapshot/python'),PYTHONDONTWRITEBYTECODE='1',
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        write(out/'launch-command.json',dict(command=command,environment={k:env[k]for k in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}))
        with (out/'launch.log').open('w')as log:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            code=process.wait(timeout=max(1,600-(time.monotonic()-started)))
        if code:raise RuntimeError(f'Audit worker exited {code}')
        with (out/'analyze.log').open('w') as log:
            subprocess.run([str(PYTHON),str(out/'analyze.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,600-(time.monotonic()-started)))
        context=json.loads((out/'context.json').read_text())
        assert all(sha(out/'source_snapshot'/p)==h for p,h in context['source_snapshot_sha256'].items())
        check_cache(root)
        receipt=dict(status='completed',returncode=code,source_snapshot_unchanged=True)
    except Exception as error:
        if process is not None and process.poll()is None:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
        receipt=dict(status='failed',error=str(error))
    finally:
        receipt['seconds']=time.monotonic()-started;write(out/'launch-receipt.json',receipt)
    print(json.dumps(receipt),flush=True)
    if receipt['status']!='completed':raise SystemExit(1)

if __name__=='__main__':main()
