"""One native and one solved full N12 CPU RHS, including actual boundary rows."""
from pathlib import Path
import argparse
import hashlib
import json
import importlib
import inspect
import os
import selectors
import subprocess
import time
import numpy as np
from audit_evolution_scri import build_probe,KOKKOS_SOURCE,KOKKOS_BUILD
from hyperboloidal_reference import SchwarzschildReference,NATIVE_ROOT
from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_solver import Puncture
from hyperboloidal_verify import FlatCTTSampler
import hyperboloidal_verify

DEFAULT_CFG_RELATIVE=Path('docs/scri-ko01/constant-20M/analysis/raw-ray/segment-02-configuration.cfg')

def fill(sampler,positions,native):
    out=np.array(native,copy=True)
    ti,tj=np.triu_indices(3)
    for start in range(0,len(positions),4096):
        stop=min(start+4096,len(positions))
        if hasattr(sampler,'evolution_fields'):
            out[start:stop]=sampler.evolution_fields(positions[start:stop],native[start:stop])
            continue
        f=sampler.conformal(positions[start:stop])
        out[start:stop,0]=f['bar_chi']
        out[start:stop,1:7]=0
        out[start:stop,7:13]=f['bar_A'][:,ti,tj]
        out[start:stop,13]=f['K']+3
        out[start:stop,14:18]=0
        out[start:stop,19:22]=0
        out[start:stop,25:31]=0
    if not np.all(np.isfinite(out)) or np.min(out[:,0])<=0:
        raise ValueError('exported evolution state is nonfinite or nonpositive')
    return out


def parse_arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native-root',type=Path,default=NATIVE_ROOT,
                        help='production hyperboloidal source checkout')
    parser.add_argument('--kokkos-source',type=Path,default=KOKKOS_SOURCE)
    parser.add_argument('--kokkos-build',type=Path,default=KOKKOS_BUILD)
    parser.add_argument('--compiler',default='mpicxx')
    parser.add_argument('--sampler-factory',
                        help='optional module:callable(solution_path) returning a general evolution exporter')
    parser.add_argument('--configuration',type=Path,
                        help='actual key=value .cfg input, not the emitted configuration.txt identity')
    args=parser.parse_args(argv)
    if args.configuration is None:
        args.configuration=args.native_root/DEFAULT_CFG_RELATIVE
    return args


def main():
    args=parse_arguments();args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();process=None
    try:
        # Snapshot and execute the actual input bytes, preserving comments and
        # whitespace. configuration.txt is an output identity, not parser input.
        configuration_bytes=args.configuration.read_bytes()
        copied_configuration=args.output/'input.cfg'
        copied_configuration.write_bytes(configuration_bytes)
        binary=args.output/'coupled-initial-probe'
        provenance=build_probe(binary,root=args.native_root,
            kokkos_source=args.kokkos_source,kokkos_build=args.kokkos_build,
            source_file=Path(__file__).with_name('export_coupled_initial.cpp'),
            compiler=args.compiler,extra_includes=[args.native_root/'tst/hyperbolic_shift_3d'])
        provenance.update(solution_sha256=hashlib.sha256(args.solution.read_bytes()).hexdigest(),
            configuration_sha256=hashlib.sha256(configuration_bytes).hexdigest(),
            configuration_source=str(args.configuration.resolve()),
            copied_configuration=str(copied_configuration.resolve()),
            audit_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            sampler_sha256=hashlib.sha256(Path(hyperboloidal_verify.__file__).read_bytes()).hexdigest())
        (args.output/'build-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        if args.sampler_factory:
            module_name,function_name=args.sampler_factory.split(':',1)
            module=importlib.import_module(module_name)
            sampler=getattr(module,function_name)(args.solution)
            if not hasattr(sampler,'evolution_fields'):
                raise TypeError('general sampler factory must return an evolution_fields exporter')
            provenance.update(sampler_factory=args.sampler_factory,
                factory_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                exporter_sha256=hashlib.sha256(Path(inspect.getfile(type(sampler))).read_bytes()).hexdigest())
            (args.output/'build-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        else:
            data=np.load(args.solution);ref=SchwarzschildReference()
            grid=SphericalChebyshevGrid(data['bounds'],int(data['n']),int(data['lmax']))
            sampler=FlatCTTSampler(grid,data['solution'],[Puncture(ref.c)],ref.free_data,
                                  outer_chart=bool(data['outer_chart']))
        process=subprocess.Popen([str(binary),str(copied_configuration),str(args.output)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        selector=selectors.DefaultSelector();selector.register(process.stdout,selectors.EVENT_READ)
        ready=False
        with (args.output/'run.log').open('w') as log:
            while True:
                remaining=600-(time.monotonic()-started)
                if remaining<=0:raise TimeoutError('600-second setup/export/RHS cap reached')
                events=selector.select(min(1.,remaining))
                for key,_ in events:
                    line=key.fileobj.readline()
                    if not line:continue
                    print(line.rstrip(),flush=True);log.write(line);log.flush()
                    if line.startswith('READY '):
                        ready=True
                        points=np.fromfile(args.output/'coordinates.bin').reshape(-1,3)
                        surface=np.fromfile(args.output/'surface-coordinates.bin').reshape(-1,3)
                        native=np.fromfile(args.output/'native-fields.bin').reshape(-1,31)
                        edge=np.fromfile(args.output/'native-boundary.bin').reshape(-1,31)
                        solved=fill(sampler,points,native);solved_edge=fill(sampler,surface,edge)
                        solved.tofile(args.output/'solved-fields.bin');solved_edge.tofile(args.output/'solved-boundary.bin')
                        export_metadata=dict(geometry_fields='chi,Abar[6],K+3 from all-m solution; determinant-one flat metric; Theta/Lambda/B/D/J zero',
                            gauge='native lapse and shift retained at identical actual grid nodes; no spherical projection of solved data')
                        export_metadata.update(getattr(sampler,'export_metadata',{}))
                        (args.output/'export.json').write_text(json.dumps(dict(minimum_chi=float(solved[:,0].min()),
                            max_field_absolute_difference=float(np.max(abs(solved-native))),
                            max_surface_absolute_difference=float(np.max(abs(solved_edge-edge))),
                            **export_metadata),indent=2)+'\n')
                        process.stdin.write('RUN\n');process.stdin.flush()
                if process.poll() is not None:
                    rest=process.stdout.read();log.write(rest)
                    if rest:print(rest,end='',flush=True)
                    if process.returncode:raise RuntimeError(f'CPU adapter exited {process.returncode}')
                    break
        if not ready:raise RuntimeError('adapter did not export mesh nodes')
        topology=json.loads((args.output/'topology.json').read_text())
        metrics=json.loads((args.output/'coupled-result.json').read_text())
        meta=np.fromfile(args.output/'metadata.bin').reshape(-1,5)
        baseline=np.fromfile(args.output/'native-rhs.bin').reshape(-1,31)
        actual=np.fromfile(args.output/'solved-rhs.bin').reshape(-1,31)
        # Last six actual volume donors in the outermost shell are the rows
        # sharing the seven-node endpoint derivative reconstruction.
        adjacent=(meta[:,1]>=0)&(meta[:,4]>.94)&(meta[:,3]>=6)
        groups={'full_volume':np.ones(len(meta),dtype=bool),'adjacent_outer_volume':adjacent,
                'cartesian_core':meta[:,1]<0,'shell_volume':meta[:,1]>=0}
        comparisons={}
        for name,mask in groups.items():
            difference=actual[mask]-baseline[mask]
            comparisons[name]=dict(points=int(np.count_nonzero(mask)),
                max_absolute=float(np.max(abs(difference))),
                max_normalized=float(np.max(abs(difference)/(1+abs(baseline[mask])))),
                rms_by_field=np.sqrt(np.mean(difference*difference,axis=0)).tolist(),
                max_by_field=np.max(abs(difference),axis=0).tolist())
        a=np.fromfile(args.output/'native-boundary-rhs.bin').reshape(-1,31)
        b=np.fromfile(args.output/'solved-boundary-rhs.bin').reshape(-1,31)
        comparisons['surface']=dict(points=len(a),max_absolute=float(np.max(abs(a-b))),
            max_normalized=float(np.max(abs(a-b)/(1+abs(a)))),max_by_field=np.max(abs(a-b),axis=0).tolist())
        result=dict(status='completed',seconds=time.monotonic()-started,topology=topology,
            metrics=metrics,rhs_comparison=comparisons,
            qualification='Two complete current CPU SphericalTransfer3D RHS evaluations on actual N12 SMR+shell nodes, including surface reconstruction, adjacent rows, angular/mixed derivatives, interface interpolation, shift-normal closure and KO=.1. No time evolution and no resident-device/MPI execution qualification. Native Schwarzschild RHS differences are comparisons, not binary truncation-error estimates. A Schwarzschild fixture does not qualify generic binary disturbances.')
        (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status='completed',seconds=result['seconds'],metrics=metrics),indent=2),flush=True)
    except Exception as error:
        if process is not None and process.poll() is None:process.kill();process.wait()
        (args.output/'failure.json').write_text(json.dumps(dict(status='failed',error=str(error),seconds=time.monotonic()-started),indent=2)+'\n')
        raise


if __name__=='__main__':main()
