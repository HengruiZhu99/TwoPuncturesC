"""Bounded built-in FastFlow measurement of each hole in a frozen CTT archive.

The saved sampler/source and matching native seed ABI are selected from the
parent solve receipt. Finder changes are hashed separately. No solve, symmetry
averaging, parameter adjustment, or evolution is performed here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def measure(archive, output, **settings):
    """Measure in an isolated process so different frozen source ABIs cannot mix.

    Settings use the CLI names with underscores. A completed report is returned
    even when the finder did not converge; inspect every horizon's ``found``.
    Output directories are immutable and must not already exist.
    """
    command=[sys.executable,str(Path(__file__).resolve()),'--solution',str(archive),
             '--output',str(output)]
    for key,value in settings.items():
        if value is None:continue
        option='--'+key.replace('_','-')
        if isinstance(value,bool):
            if value:command.append(option)
        else:command.extend((option,str(value)))
    subprocess.run(command,check=True)
    return json.loads((Path(output)/'horizons.json').read_text())


def combine_workers(args, records, elapsed):
    """Merge independent searches; never infer the second hole by symmetry."""
    reports = []
    failures = []
    for record in records:
        path = Path(record['output'])/'horizons.json'
        if record['returncode'] != 0 or not path.is_file():
            failures.append(record)
            continue
        report = json.loads(path.read_text())
        if len(report['horizons']) != 1 or report['horizons'][0]['hole_index'] != record['hole']:
            raise ValueError('worker returned a different horizon')
        if report.get('source_changes'):
            raise ValueError('worker sources changed during measurement')
        if reports:
            for key in ('archive_sha256','source_sha256','native_seed_library_sha256','finder_provenance'):
                if report[key] != reports[0][key]:
                    raise ValueError('workers used different geometry/finder identities: '+key)
        reports.append(report)
        for source in path.parent.glob(f'hole-{record["hole"]}.*'):
            target = args.output/source.name
            # Same filesystem: retain the standalone worker receipts without
            # duplicating gigabytes of native spherical-harmonic diagnostics.
            try: os.link(source,target)
            except OSError: shutil.copy2(source,target)
    report = dict(reports[0]) if reports else dict(horizons=[],source_changes={})
    report['options']={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    report['horizons']=sorted([r['horizons'][0] for r in reports],key=lambda h:h['hole_index'])
    report['valid']=(not failures and len(report['horizons'])==2
                     and {h['hole_index'] for h in report['horizons']}=={0,1}
                     and all(h['found'] and h['complete_surface'] for h in report['horizons']))
    report.update(seconds=elapsed,worker_processes=records,worker_failures=failures,
                  execution='independent subprocesses; no shared native FastFlow/Kokkos state')
    (args.output/'horizons.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def parallel_measure(args, holes):
    """Spawn, rather than fork an initialized OpenMP/Kokkos process."""
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'python'))
    from hyperboloidal_fastflow import build_fastflow
    args.output.mkdir(parents=True,exist_ok=False)
    build_fastflow()  # Compile once before concurrent workers can see the cache.
    total=int(os.environ.get('OMP_NUM_THREADS','4').split(',')[0])
    threads=args.threads_per_worker or max(1,total//min(args.workers,len(holes)))
    started=time.monotonic()
    def run(hole):
        output=args.output/'workers'/f'hole-{hole}'
        output.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,str(Path(__file__).resolve()),'--solution',str(args.solution),
                 '--output',str(output),'--holes',str(hole),'--workers','1',
                 '--threads-per-worker',str(threads)]
        for key in ('lmax','ntheta','iterations','seconds','maximum_samples','flow_alpha',
                    'expansion_tolerance','mass_tolerance','radius_factor','source_snapshot','flow'):
            value=getattr(args,key)
            if value is not None:command.extend(('--'+key.replace('_','-'),str(value)))
        if args.no_batch:command.append('--no-batch')
        environment=dict(os.environ,OMP_NUM_THREADS=str(threads))
        log=output.parent/f'hole-{hole}.log'
        record=dict(hole=hole,output=str(output.resolve()),command=command,
                    omp_num_threads=threads,log=str(log.resolve()),start_unix=time.time())
        with log.open('w') as stream:
            try:
                result=subprocess.run(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,
                                      timeout=args.seconds+120)
                record['returncode']=result.returncode
            except subprocess.TimeoutExpired:
                record.update(returncode=-1,error='worker walltime exceeded finder budget plus setup margin')
        record['end_unix']=time.time()
        return record
    with ThreadPoolExecutor(max_workers=min(args.workers,len(holes))) as pool:
        records=list(pool.map(run,holes))
    report=combine_workers(args,records,time.monotonic()-started)
    print(json.dumps(dict(valid=report['valid'],seconds=report['seconds'],
                          workers=len(records),threads_per_worker=threads)),flush=True)
    if report['worker_failures']:raise RuntimeError('horizon worker failed; see retained worker logs/report')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--source-snapshot',type=Path)
    parser.add_argument('--holes',default='0,1')
    parser.add_argument('--lmax',type=int,default=12)
    parser.add_argument('--ntheta',type=int,default=16)
    parser.add_argument('--iterations',type=int,default=200)
    parser.add_argument('--seconds',type=float,default=180)
    parser.add_argument('--maximum-samples',type=int,default=300000)
    parser.add_argument('--flow-alpha',type=float,default=.02)
    parser.add_argument('--flow',choices=('standard','shear','expansion'),default='standard',
                        help='native weight: standard=C, shear=N, expansion=H; alpha is weighting-dependent')
    parser.add_argument('--expansion-tolerance',type=float,default=1e-8)
    parser.add_argument('--mass-tolerance',type=float,default=1e-10)
    parser.add_argument('--no-batch',action='store_true')
    parser.add_argument('--radius-factor',type=float,default=1.)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2,
                        help='independent hole processes; 1 preserves sequential execution')
    parser.add_argument('--threads-per-worker',type=int,
                        help='OpenMP threads per process; default splits OMP_NUM_THREADS (or 4) across workers')
    args=parser.parse_args()
    try:holes=list(map(int,args.holes.split(',')))
    except ValueError:parser.error('holes must be comma-separated indices')
    if not holes or len(set(holes))!=len(holes) or any(i not in (0,1) for i in holes):
        parser.error('select unique binary hole indices 0 and/or 1')
    if args.threads_per_worker is not None and args.threads_per_worker<1:
        parser.error('threads per worker must be positive')
    if args.workers>1 and len(holes)>1:
        parallel_measure(args,holes)
        return
    if args.threads_per_worker is not None:
        os.environ['OMP_NUM_THREADS']=str(args.threads_per_worker)
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'python'))
    # Select the CURRENT diagnostic adapter before adding frozen geometry.
    from hyperboloidal_fastflow import BuiltinFastFlow, NATIVE_ROOT
    archive=args.solution.resolve();parent=archive.parent
    if (parent/'export-receipt.json').exists():
        export=json.loads((parent/'export-receipt.json').read_text())
        parent=Path(export['parent_archive']).parent
    snapshot=args.source_snapshot or parent/'source_snapshot'
    if not snapshot.is_dir():raise FileNotFoundError('frozen sampler source snapshot required')
    metadata=json.loads((parent/'report.json').read_text())
    sys.path.insert(0,str(snapshot))
    # The current adapter imports only NATIVE_ROOT from the reference module.
    # Geometry must load its own frozen reference, even if source bytes happen
    # to match today; do not let Python's module cache bypass the snapshot.
    sys.modules.pop('hyperboloidal_reference',None)
    import hyperboloidal_hispid as hispid
    for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
        if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
            candidate=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so')
            if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest()==metadata['native_bridge_sha256']:
                native=candidate;break
    else:raise RuntimeError('No cached native seed ABI matches the frozen solve receipt')
    hispid.build_bridge=lambda **kwargs:(native,metadata['bridge_source_sha256'])
    if 'cpu_backend' in metadata:
        import hyperboloidal_cpu as cpu
        cpu.bind(metadata['cpu_backend'])
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    args.output.mkdir(parents=True,exist_ok=False)
    sampler=BinaryCTTSampler.from_archive(archive)
    finder=BuiltinFastFlow(sampler.physical)
    files=[Path(__file__),root/'python/hyperboloidal_fastflow.py',
           root/'src/hyperboloidal_fastflow_bridge.cpp',NATIVE_ROOT/'src/z4c/fastflow.hpp',
           NATIVE_ROOT/'src/z4c/fastflow.cpp']
    files+=sorted(snapshot.glob('*.py'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    geometry_modules={name:{'path':str(Path(module.__file__).resolve()),
        'sha256':hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
        for name,module in sys.modules.items() if name.startswith('hyperboloidal_')
        and name!='hyperboloidal_fastflow' and getattr(module,'__file__',None)}
    outside=[name for name,item in geometry_modules.items()
             if Path(item['path']).parent!=snapshot.resolve()]
    if outside:raise RuntimeError('geometry modules escaped frozen snapshot: '+str(outside))
    copied=args.output/'finder_source_snapshot';copied.mkdir()
    for p in files[:5]:shutil.copy2(p,copied/p.name)
    report=dict(solution=str(archive),solution_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        configuration=sampler.archive_config,source_snapshot=str(snapshot),source_sha256=hashes,
        actual_geometry_modules=geometry_modules,
        native_seed_library=str(native),native_seed_library_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
        finder_provenance=finder.provenance,options=vars(args).copy(),horizons=[],
        qualification='Built-in full nonspherical FastFlow. Coordinate-rotation angular momentum about each fixed puncture center; Christodoulou mass formed from that spin. No AKV solve, no evolution, no symmetry averaging.')
    report['options']={k:str(v) if isinstance(v,Path) else v for k,v in report['options'].items()}
    (args.output/'context.json').write_text(json.dumps(report,indent=2)+'\n')
    started=time.monotonic()
    for i in holes:
        hole=sampler.free_data.holes[i]
        result=finder.find(np.array(hole.center)*sampler.free_data.k,
            args.radius_factor*hole.liu_coefficient*sampler.free_data.k,args.output/f'hole-{i}',
            lmax=args.lmax,ntheta=args.ntheta,iterations=args.iterations,seconds=args.seconds,
            maximum_samples=args.maximum_samples,flow_alpha=args.flow_alpha,
            expansion_tolerance=args.expansion_tolerance,mass_tolerance=args.mass_tolerance,
            batch=not args.no_batch,diagnostics=True,flow=args.flow)
        result['hole_index']=i;report['horizons'].append(result)
        report['valid']=(len(report['horizons'])==len(sampler.free_data.holes)
                         and {h['hole_index'] for h in report['horizons']}==set(range(len(sampler.free_data.holes)))
                         and all(h['found'] for h in report['horizons']))
        report['accuracy_estimates']=None  # Require a matched angular-resolution comparison.
        print(json.dumps({k:result.get(k) for k in ('hole_index','status','iterations','mass',
            'spin','dimensionless_spin','last_expansion_rms','geometry_samples','seconds')}),flush=True)
        report['seconds']=time.monotonic()-started
        report['source_changes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files
                                 if hashes[str(p)]!=hashlib.sha256(p.read_bytes()).hexdigest()}
        (args.output/'horizons.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
