"""Bounded Cook-Whiting observation of already accepted native FastFlow surfaces.

No horizon iteration, elliptic solve, symmetry projection, or evolution.
The native coordinate-spin report remains an immutable input. Geometry is
loaded from the archive's frozen source and exact native seed-library bytes.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def load_current(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution',required=True,type=Path)
    parser.add_argument('--native-horizons',required=True,type=Path)
    parser.add_argument('--settings',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--source-snapshot',type=Path)
    parser.add_argument('--mass-unit',type=float,default=1.0,
                        help='fixed reference mass in native code units (default 1.0)')
    parser.add_argument('--walltime',type=float,default=300.)
    args=parser.parse_args()
    if not np.isfinite(args.walltime) or args.walltime<=0:parser.error('positive finite walltime required')
    root=Path(__file__).resolve().parents[2]
    archive=args.solution.resolve();native_path=args.native_horizons.resolve()
    native_report=json.loads(native_path.read_text());settings=json.loads(args.settings.read_text())
    if native_report.get('archive_sha256')!=digest(archive):
        raise ValueError('native horizon report is bound to a different archive')
    if native_report.get('spin_definition') not in (None,'coordinate-rotation'):
        raise ValueError('provide the original native coordinate-spin report')
    if native_report.get('source_changes'):
        raise ValueError('native measurement sources changed')
    holes=native_report.get('horizons',[])
    if len(holes)!=2 or sorted(h.get('hole_index') for h in holes)!=[0,1]:
        raise ValueError('two complete independent native component horizons required')
    tolerance=float(native_report['options']['expansion_tolerance'])
    for hole in holes:
        rms=hole.get('expansion_rms')
        if (not hole.get('found') or not hole.get('complete_surface') or hole.get('status')!='found'
                or rms is None or not np.isfinite(rms) or not 0<=rms<=tolerance):
            raise ValueError('unconverged native surface cannot receive an accepted AKV charge')
        if not (native_path.parent/f'hole-{hole["hole_index"]}.last_trial.json').is_file():
            raise FileNotFoundError('native accepted trial coefficients must accompany the report')
    parent=archive.parent
    if (parent/'export-receipt.json').exists():
        parent=Path(json.loads((parent/'export-receipt.json').read_text())['parent_archive']).parent
    snapshot=(args.source_snapshot or parent/'source_snapshot').resolve()
    metadata=json.loads((parent/'report.json').read_text())
    for name,expected in metadata['implementation_sha256'].items():
        if digest(snapshot/name)!=expected:raise ValueError('frozen geometry source mismatch: '+name)
    native=Path(native_report['native_seed_library'])
    expected_native=metadata['native_bridge_sha256']
    if not native.is_file() or digest(native)!=expected_native:
        matches=[p for p in (root/'build-hyperboloidal/hispid-bridge').glob('*.so')
                 if digest(p)==expected_native]
        if len(matches)!=1:raise ValueError('exact archived native seed-library bytes unavailable')
        native=matches[0]
    if expected_native!=native_report['native_seed_library_sha256']:
        raise ValueError('native horizon and archive seed-library identities differ')
    sys.path.insert(0,str(snapshot))
    import hyperboloidal_hispid as hispid
    hispid.build_bridge=lambda **kwargs:(native,metadata['bridge_source_sha256'])
    if 'cpu_backend' in metadata:
        import hyperboloidal_cpu as cpu
        cpu.bind(metadata['cpu_backend'])
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    sampler=BinaryCTTSampler.from_archive(archive)
    # Explicit diagnostic names keep current observer imports separate from
    # canonical frozen geometry modules, including historical control modules.
    diagnostic=load_current('current_akv_observer',root/'python/hyperboloidal_akv.py')
    controls=load_current('current_akv_reporting',root/'python/hyperboloidal_parameter_control.py')
    units=controls.fixed_reporting_units(args.mass_unit)
    if not np.isclose(sampler.archive_config.get('binary',{}).get('total_mass',1.0),
                      args.mass_unit,rtol=0,atol=1e-15):
        raise ValueError('reporting unit must equal the fixed binary reference mass')
    args.output.mkdir(parents=True,exist_ok=False)
    observed=[Path(__file__),root/'python/hyperboloidal_akv.py',
              root/'python/hyperboloidal_parameter_control.py',args.settings.resolve(),
              native_path,archive,native]+sorted(snapshot.glob('*.py'))
    before={str(p):digest(p) for p in observed}
    copied=args.output/'akv_source_snapshot';copied.mkdir()
    for p in observed[:3]:shutil.copy2(p,copied/p.name)
    report=deepcopy(native_report)
    report.update(spin_definition='cook-whiting-akv',units=units,horizons=[],valid=False,
        status='running',native_report=str(native_path),native_report_sha256=digest(native_path),
        akv_settings=settings,akv_settings_sha256=digest(args.settings),
        akv_source_sha256={str(p):digest(p) for p in observed[:3]},
        akv_source_changes={},evolution_steps=0,rhs_calls=0,
        qualification='Cook-Whiting signed scalar spin and its own Christodoulou mass. Pole axis is a separate embedding convention; no symmetry projection, evolution or eccentricity claim.')
    started=time.monotonic()
    def save():
        report['akv_seconds']=time.monotonic()-started
        report['akv_source_changes']={name:digest(name) for name,old in before.items() if digest(name)!=old}
        write(args.output/'horizons.json',report)
    def timeout(signum,frame):raise TimeoutError('bounded AKV measurement walltime exceeded')
    previous=signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,args.walltime)
    save()
    try:
        for original in sorted(holes,key=lambda h:h['hole_index']):
            index=original['hole_index'];trial_path=native_path.parent/f'hole-{index}.last_trial.json'
            surface=json.loads(trial_path.read_text());surface['center']=original['center']
            shutil.copy2(trial_path,args.output/f'hole-{index}.native-trial.json')
            result=diagnostic.measure_akv(surface,
                lambda points:diagnostic.physical_geometry_from_conformal(sampler.conformal(points)),**settings)
            hole=deepcopy(original)
            hole.update(native_coordinate=deepcopy(original),akv=result,
                native_trial_sha256=digest(trial_path),spin_definition='cook-whiting-akv',
                mass=None,area=None,irreducible_mass=None,spin=None,spin_magnitude=None,
                signed_spin=None,dimensionless_spin=None)
            if result.get('qualified'):
                mass=result['christodoulou_mass'];area=result['area'];spin=result['signed_spin']
                hole.update(mass=mass,area=area,irreducible_mass=float(np.sqrt(area/(16*np.pi))),
                    signed_spin=spin,spin_magnitude=abs(spin),dimensionless_spin=spin/mass**2,
                    reported=dict(mass=mass/args.mass_unit,area=area/args.mass_unit**2,
                        signed_spin=spin/args.mass_unit**2,dimensionless_spin=spin/mass**2))
            report['horizons'].append(hole);save()
            print(json.dumps(dict(hole=index,qualified=result.get('qualified'),
                mass=hole['mass'],signed_spin=hole['signed_spin'],chi=hole['dimensionless_spin'])),flush=True)
        report['valid']=all(h['akv'].get('qualified') for h in report['horizons'])
        report['status']='complete' if report['valid'] else 'unqualified'
    except Exception as error:
        report.update(status='failed',valid=False,error=repr(error));raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        report['akv_geometry_modules']={name:dict(path=module.__file__,sha256=digest(module.__file__))
            for name,module in sys.modules.items() if name.startswith('hyperboloidal_')
            and getattr(module,'__file__',None)}
        escaped=[name for name,item in report['akv_geometry_modules'].items()
                 if Path(item['path']).parent!=snapshot]
        if escaped:report.update(status='geometry_source_mismatch',valid=False,escaped_modules=escaped)
        save()
        if report['akv_source_changes']:report.update(status='source_changed',valid=False);save()
    raise SystemExit(0 if report['valid'] else 1)


if __name__=='__main__':main()
