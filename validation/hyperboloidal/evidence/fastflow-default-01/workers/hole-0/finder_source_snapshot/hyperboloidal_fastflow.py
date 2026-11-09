"""Bounded direct access to the built-in production FastFlow horizon finder.

No symmetry assumptions or substitute horizon equation. Physical Cartesian
gamma/K/dgamma come from the caller. Optional surface batches change only
callback dispatch, preserving the native angular grid and flow; timings and
sample counts are reported. The native spin uses coordinate rotational fields,
not a separate approximate-Killing-vector spin solve.
"""
from pathlib import Path
import atexit
import ctypes
import hashlib
import json
import os
import re
import subprocess
import time

import numpy as np

from hyperboloidal_reference import NATIVE_ROOT

KOKKOS_SOURCE=Path('/Users/hz0693/research/hyperboloidal/kokkos')
KOKKOS_BUILD=Path('/Users/hz0693/.codex/worktrees/spherical-gauge-optimization/hyperboloidal/build-spherical-v26')


def build_fastflow(root=NATIVE_ROOT,kokkos_source=KOKKOS_SOURCE,kokkos_build=KOKKOS_BUILD,
                   build_dir=None,compiler='c++'):
    root,kokkos_source,kokkos_build=map(Path,(root,kokkos_source,kokkos_build))
    ownroot=Path(__file__).resolve().parents[1]
    sources=[ownroot/'src/hyperboloidal_fastflow_bridge.cpp']+[root/name for name in
        ('src/z4c/fastflow.cpp','src/geodesic-grid/gauss_legendre.cpp','src/parameter_input.cpp',
         'src/outputs/io_wrapper.cpp','src/globals.cpp')]
    includes=[root/'src',kokkos_build,kokkos_build/'kokkos']
    for component in ('core','containers','algorithms','simd'):
        includes.extend([kokkos_build/'kokkos'/component/'src',kokkos_source/component/'src'])
    includes.extend([kokkos_source/'tpls/desul/include',kokkos_source/'tpls/mdspan/include'])
    # Hash actual quoted-header closure, including current production files.
    pending=list(sources);hashes={}
    while pending:
        path=pending.pop().resolve()
        if str(path) in hashes:continue
        contents=path.read_bytes();hashes[str(path)]=hashlib.sha256(contents).hexdigest()
        for name in re.findall(r'^\s*#include\s+"([^"]+)"',contents.decode(),re.M):
            candidates=[path.parent/name]+[include/name for include in includes]
            found=next((candidate for candidate in candidates if candidate.is_file()),None)
            if found is not None:pending.append(found)
    core=kokkos_build/'kokkos/core/src/libkokkoscore.a'
    hashes[str(core)]=hashlib.sha256(core.read_bytes()).hexdigest()
    config=kokkos_build/'kokkos/KokkosCore_config.h'
    hashes[str(config)]=hashlib.sha256(config.read_bytes()).hexdigest()
    identity=hashlib.sha256(json.dumps([hashes,compiler],sort_keys=True).encode()).hexdigest()[:16]
    directory=Path(build_dir or ownroot/'build-hyperboloidal/fastflow-bridge')
    directory.mkdir(parents=True,exist_ok=True)
    library=directory/f'libhyperboloidal-fastflow-{identity}.so'
    command=[compiler,'-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC']
    command+=['-I'+str(include) for include in includes]
    command+=list(map(str,sources))+[str(core),'-o',str(library)]
    if not library.exists():
        result=subprocess.run(command,text=True,capture_output=True)
        (directory/f'{identity}.build.log').write_text(result.stdout+result.stderr)
        result.check_returncode()
    provenance=dict(command=command,dependencies=hashes,
                    native_git_head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
                    library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    receipt=directory/f'{identity}.json'
    temporary=receipt.with_suffix(f'.{os.getpid()}.tmp.json')
    temporary.write_text(json.dumps(provenance,indent=2)+'\n')
    temporary.replace(receipt)
    return library,provenance


_LIBRARIES={}
_NAMES=('found','complete_surface','iterations','area','areal_radius','irreducible_mass','mass',
        'mean_radius','min_radius','expansion_rms','expansion_mean','last_expansion_rms',
        'last_mean_radius','last_max_radius','geometry_samples','seconds')


class BuiltinFastFlow:
    """Geometry callback sample(points)->gamma,K_cov,dgamma, derivative-last.

    The callable receives (n,3) points and returns (n,3,3),(n,3,3),(n,3,3,3).
    Without explicit batch=True, n remains one for compatibility.
    """
    def __init__(self,geometry,library=None,**build_options):
        self.geometry=geometry
        if library is None:
            library,self.provenance=build_fastflow(**build_options)
        else:self.provenance={'library':str(library)}
        path=str(Path(library).resolve())
        if path not in _LIBRARIES:
            _LIBRARIES[path]=ctypes.CDLL(path)
            atexit.register(_LIBRARIES[path].hyperboloidal_fastflow_finalize)
        self._lib=_LIBRARIES[path]
        dp=ctypes.POINTER(ctypes.c_double)
        self._callback_type=ctypes.CFUNCTYPE(ctypes.c_int,dp,dp,ctypes.c_void_p)
        self._batch_type=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_int,dp,dp,ctypes.c_void_p)
        self._version2=hasattr(self._lib,'hyperboloidal_fastflow_find_v2')
        self._version3=hasattr(self._lib,'hyperboloidal_fastflow_find_v3')
        self._find=(self._lib.hyperboloidal_fastflow_find_v3 if self._version3 else
                    self._lib.hyperboloidal_fastflow_find_v2 if self._version2
                    else self._lib.hyperboloidal_fastflow_find)
        self._find.argtypes=[dp,ctypes.c_double,ctypes.c_int,ctypes.c_int,ctypes.c_int,
            ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_longlong,
            ctypes.c_char_p,self._callback_type,ctypes.c_void_p]
        if self._version2:self._find.argtypes += [self._batch_type,ctypes.c_int]
        if self._version3:self._find.argtypes += [ctypes.c_char_p]
        self._find.argtypes += [dp,ctypes.c_char_p,ctypes.c_int]
        self._find.restype=ctypes.c_int

    def find(self,center,radius,output_prefix,lmax=6,ntheta=12,iterations=300,
             flow_alpha=1.,expansion_tolerance=1e-8,mass_tolerance=1e-10,
             seconds=120.,maximum_samples=200000,batch=False,diagnostics=True,
             flow='shear'):
        if batch and not self._version2:raise ValueError('batch dispatch requires bridge ABI2')
        if flow not in ('standard','shear','expansion'):raise ValueError('unknown flow weighting')
        if flow!='standard' and not self._version3:raise ValueError('flow selection requires bridge ABI3')
        if not np.isfinite(flow_alpha) or flow_alpha<=0:raise ValueError('flow alpha must be positive and finite')
        prefix=Path(output_prefix).resolve()
        if '\n' in str(prefix) or '\r' in str(prefix):raise ValueError('invalid output prefix')
        prefix.parent.mkdir(parents=True,exist_ok=True)
        if list(prefix.parent.glob(prefix.name+'.*')):
            raise FileExistsError('finder output prefix already exists')
        center=np.ascontiguousarray(center,dtype=float)
        if center.shape!=(3,) or not np.all(np.isfinite(center)):raise ValueError('invalid center')
        errors=[];sample_count=0;callback_count=0
        def batch_callback(n,xptr,outptr,unused):
            nonlocal sample_count,callback_count
            sample_count+=n;callback_count+=1
            try:
                point=np.ctypeslib.as_array(xptr,shape=(3*n,)).copy().reshape(n,3)
                f=self.geometry(point)
                g,K,dg=(np.asarray(f[name]) for name in ('gamma','K_cov','dgamma'))
                if g.shape!=(n,3,3) or K.shape!=(n,3,3) or dg.shape!=(n,3,3,3):
                    raise ValueError('physical geometry callback returned wrong tensor shapes')
                packed=np.concatenate((g.reshape(n,9),K.reshape(n,9),dg.reshape(n,27)),axis=1)
                if not np.all(np.isfinite(packed)):raise ValueError('nonfinite physical horizon jet')
                np.ctypeslib.as_array(outptr,shape=(45*n,))[:]=packed.ravel()
                return 0
            except Exception as error:
                errors.append(str(error));return 1
        native_callback=self._callback_type(lambda x,out,user:batch_callback(1,x,out,user))
        native_batch=self._batch_type(batch_callback) if batch else self._batch_type()
        out=np.full(16,np.nan);error=ctypes.create_string_buffer(2048)
        dp=ctypes.POINTER(ctypes.c_double)
        started=time.monotonic()
        arguments=[center.ctypes.data_as(dp),radius,lmax,ntheta,iterations,flow_alpha,
             expansion_tolerance,mass_tolerance,seconds,maximum_samples,os.fsencode(prefix),
             native_callback,None]
        if self._version2:arguments += [native_batch,int(diagnostics)]
        if self._version3:arguments += [flow.encode('ascii')]
        status=self._find(*arguments,out.ctypes.data_as(dp),error,len(error))
        result={name:(float(value) if np.isfinite(value) else None) for name,value in zip(_NAMES,out)}
        if result['geometry_samples'] is None:result['geometry_samples']=sample_count
        if result['seconds'] is None:result['seconds']=time.monotonic()-started
        result.update(status='failed' if status else ('found' if result['found'] else 'not_found'),
                      center=center.tolist(),initial_radius=float(radius),lmax=lmax,ntheta=ntheta,
                      error=error.value.decode() if status else None,callback_errors=errors,
                      batch_geometry=bool(batch),geometry_callback_calls=callback_count,
                      diagnostics=bool(diagnostics and self._version2),
                      flow=flow,flow_alpha=float(flow_alpha),flow_beta=float(.5*flow_alpha),
                      qualification='built-in FastFlow, arbitrary physical Cartesian first jets; coordinate-rotation spin, no symmetry assumption',
                      provenance=self.provenance)
        for name in ('found','complete_surface'):
            result[name]=bool(result[name]) if result[name] is not None else False
        summary=Path(str(prefix)+'.horizon_summary_0.txt')
        if result['found'] and summary.exists():
            rows=np.loadtxt(summary,ndmin=2)
            spin=rows[-1,3:6]
            result.update(spin=spin.tolist(),spin_magnitude=float(rows[-1,6]),
                          dimensionless_spin=float(rows[-1,6]/result['mass']**2))
            # Diagnostic native values retain full precision; the legacy text
            # summary may print fewer digits. These are the same integral.
            trial=Path(str(prefix)+'.last_trial.json')
            if diagnostics and trial.exists():
                spin=np.array(json.loads(trial.read_text())['spin'])
                result.update(spin=spin.tolist(),spin_magnitude=float(np.linalg.norm(spin)),
                              dimensionless_spin=float(np.linalg.norm(spin)/result['mass']**2))
        Path(str(prefix)+'.result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return result


def main():
    """Find each individual horizon in a saved solved binary; no evolution."""
    import argparse
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native-root',type=Path,default=NATIVE_ROOT)
    parser.add_argument('--kokkos-source',type=Path,default=KOKKOS_SOURCE)
    parser.add_argument('--kokkos-build',type=Path,default=KOKKOS_BUILD)
    parser.add_argument('--compiler',default='c++')
    parser.add_argument('--lmax',type=int,default=8)
    parser.add_argument('--ntheta',type=int,default=12)
    parser.add_argument('--iterations',type=int,default=300)
    parser.add_argument('--seconds',type=float,default=120.)
    parser.add_argument('--radius',type=float,help='compact initial radius; default is each Liu seed horizon radius')
    parser.add_argument('--flow-alpha',type=float,default=1.)
    parser.add_argument('--flow',choices=('standard','shear','expansion'),default='shear')
    parser.add_argument('--expansion-tolerance',type=float,default=1e-8)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    sampler=BinaryCTTSampler.from_archive(args.solution)
    finder=BuiltinFastFlow(sampler.physical,root=args.native_root,kokkos_source=args.kokkos_source,
                          kokkos_build=args.kokkos_build,compiler=args.compiler)
    results=[]
    for i,hole in enumerate(sampler.free_data.holes):
        center=np.array(hole.center)*sampler.free_data.k
        radius=args.radius or hole.liu_coefficient*sampler.free_data.k
        result=finder.find(center,radius,args.output/f'hole-{i}',lmax=args.lmax,ntheta=args.ntheta,
             iterations=args.iterations,seconds=args.seconds,flow_alpha=args.flow_alpha,flow=args.flow,
             expansion_tolerance=args.expansion_tolerance)
        results.append(result)
        print(json.dumps({key:result[key] for key in ('status','mass','expansion_rms','geometry_samples','seconds')}),flush=True)
    report=dict(solution=str(args.solution.resolve()),
        solution_sha256=hashlib.sha256(args.solution.read_bytes()).hexdigest(),horizons=results,
        qualification='Individual apparent horizons from the built-in FastFlow on solved nonspherical data. Coordinate-rotation spins; no eccentricity measurement or time evolution.')
    (args.output/'horizons.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
