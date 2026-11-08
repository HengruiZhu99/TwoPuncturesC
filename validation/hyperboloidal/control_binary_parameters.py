"""Bounded horizon mass/spin control around unchanged hyperboloidal CTT solves.

No evolution or gauge adjustment. Every candidate is a new elliptic solve;
failed solves/finders and rejected control steps remain separate artifacts.
Bondi quantities are monitors on the fixed initial cut, never extra targets.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

from hyperboloidal_parameter_control import (aligned_parameters,
    aligned_configuration, SafeguardedBroyden, horizon_control_residual)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path=Path(path); temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def execute(command, log, seconds):
    started=time.monotonic()
    with Path(log).open('w') as stream:
        try:
            process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=seconds)
            result=dict(returncode=process.returncode,timeout=False)
        except subprocess.TimeoutExpired:
            result=dict(returncode=None,timeout=True)
    return dict(result,command=list(map(str,command)),seconds=time.monotonic()-started)


def finder_identity(report, expected=None):
    """Bind all measured holes to one native binary and dependency closure.

    Git HEAD is informational: unchanged source and library bytes may be
    measured after an unrelated commit. Missing or changed byte identities
    cannot enter a control secant.
    """
    provenance=report.get('finder_provenance',{})
    native_keys=('library_sha256','dependencies')
    identity={key:provenance.get(key) for key in native_keys}
    library=identity['library_sha256'];dependencies=identity['dependencies']
    def is_digest(value):
        return (isinstance(value,str) and len(value)==64 and
                all(c in '0123456789abcdef' for c in value))
    if (not is_digest(library) or not isinstance(dependencies,dict) or
            not dependencies or not all(is_digest(v) for v in dependencies.values())):
        raise ValueError('complete native finder library/dependency identity required')
    measurement_sources={}
    for suffix in ('validation/hyperboloidal/measure_binary_horizons.py',
                   'python/hyperboloidal_fastflow.py'):
        matches=[value for path,value in report.get('source_sha256',{}).items()
                 if str(path).endswith('/'+suffix)]
        if len(matches)!=1 or not is_digest(matches[0]):
            raise ValueError('unique finder adapter/measurement source identity required')
        measurement_sources[suffix]=matches[0]
    identity['measurement_sources']=measurement_sources
    if expected is not None and identity!=expected:
        raise ValueError('native finder identity changed from qualified baseline')
    for hole in report.get('horizons',[]):
        actual=hole.get('provenance',{})
        if any(actual.get(key)!=identity[key] for key in native_keys):
            raise ValueError('per-hole native finder identity differs from report')
    return identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial-archive',type=Path,required=True)
    p.add_argument('--initial-horizons',type=Path,required=True)
    p.add_argument('--finder-settings',type=Path,required=True)
    p.add_argument('--measurement-qualification',type=Path,required=True,
                   help='hash-bound angular/grid comparison and operational tolerance floor')
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--target-mass',type=float,default=1/6)
    p.add_argument('--target-spin',type=float,default=.7)
    p.add_argument('--control-tolerance',type=float,default=1e-5)
    p.add_argument('--transverse-tolerance',type=float,default=1e-5)
    p.add_argument('--solve-tolerance',type=float,default=1e-8)
    p.add_argument('--solve-seconds',type=float,default=900)
    p.add_argument('--max-evaluations',type=int,default=8)
    p.add_argument('--trust-radius',type=float,default=.15)
    args=p.parse_args()
    if args.max_evaluations<1 or args.control_tolerance<=0 or args.solve_seconds<=0:
        p.error('positive budgets/tolerances required')
    root=Path(__file__).resolve().parents[2]
    initial_archive=args.initial_archive.resolve()
    initial_horizons=json.loads(args.initial_horizons.read_text())
    if initial_horizons.get('archive_sha256')!=digest(initial_archive):
        raise ValueError('initial horizon measurement is bound to a different archive')
    with np.load(initial_archive,allow_pickle=False) as data:
        config=json.loads(str(data['configuration'].item()))
    if config.get('sampling',{}).get('blend_radii')!=[.41,.49]:
        raise ValueError('controller requires the explicit existing C6-export configuration')
    settings=json.loads(args.finder_settings.read_text())
    allowed={'lmax','ntheta','iterations','seconds','maximum_samples','flow_alpha',
             'expansion_tolerance','mass_tolerance','radius_factor'}
    if set(settings)!=allowed:
        raise ValueError('finder settings must explicitly specify every supported setting; no implicit defaults in control')
    qualification=json.loads(args.measurement_qualification.read_text())
    if (qualification.get('qualified') is not True or
            qualification.get('initial_archive_sha256')!=digest(initial_archive) or
            qualification.get('initial_horizons_sha256')!=digest(args.initial_horizons) or
            qualification.get('finder_settings')!=settings or
            qualification.get('mass_normalization')!=args.target_mass or
            qualification.get('spin_normalization')!='S/M_H^2'):
        raise ValueError('measurement qualification is not bound to this archive/report/settings')
    if any(initial_horizons.get('options',{}).get(k)!=v for k,v in settings.items()):
        raise ValueError('initial and subsequent finder settings must match')
    sensitivity=np.array([qualification.get(k,np.nan) for k in
        ('angular_mass_relative_linf','angular_spin_vector_linf',
         'grid_mass_relative_linf','grid_spin_vector_linf')],dtype=float)
    if np.any(~np.isfinite(sensitivity)) or np.any(sensitivity<0):
        raise ValueError('finite angular and grid charge sensitivities required')
    tolerance_floor=max(10*float(np.max(sensitivity)),1e-8)
    if args.control_tolerance<tolerance_floor:
        raise ValueError(f'control tolerance is below operational sensitivity floor {tolerance_floor:.8g}; differences are not rigorous error bounds')
    expansion_tolerance=settings.get('expansion_tolerance',1e-8)
    gate=dict(target_mass=args.target_mass,target_spin=args.target_spin,
              expansion_tolerance=expansion_tolerance,transverse_tolerance=args.transverse_tolerance)
    residual,measurements=horizon_control_residual(initial_horizons,**gate)
    native_identity=finder_identity(initial_horizons)
    x=aligned_parameters(config,args.target_mass)
    # Near isolated Kerr, normalized physical mass responds to normalized seed
    # mass and dimensionless spin to seed chi. Measured mass ratios improve
    # the initial scale; Broyden learns ALL cross couplings subsequently.
    jacobian=np.diag(np.r_[np.asarray(measurements['masses'])/(args.target_mass*x[:2]),[1.,1.]])
    controller=SafeguardedBroyden(x,residual,jacobian,[.25,.25,-.995,-.995],
                                 [2.,2.,.995,.995],trust_radius=args.trust_radius)
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    source_files=[Path(__file__),root/'validation/hyperboloidal/run_binary.py',
                  root/'validation/hyperboloidal/measure_binary_horizons.py']
    source_files+=sorted((root/'python').glob('hyperboloidal*.py'))
    hashes={str(f.relative_to(root)):digest(f) for f in source_files}
    report=dict(status='running',initial_archive=str(initial_archive),
        initial_archive_sha256=digest(initial_archive),initial_horizons=str(args.initial_horizons.resolve()),
        initial_horizons_sha256=digest(args.initial_horizons),finder_settings=settings,
        measurement_qualification=qualification,
        measurement_qualification_sha256=digest(args.measurement_qualification),
        finder_identity=native_identity,
        operational_tolerance_floor=tolerance_floor,
        configuration=config,target=dict(component_mass=args.target_mass,aligned_spin=args.target_spin),
        control_tolerance=args.control_tolerance,transverse_tolerance=args.transverse_tolerance,
        source_sha256=hashes,evolution_steps=0,attempts=[],
        accepted=[dict(iteration=0,archive=str(initial_archive),archive_sha256=digest(initial_archive),
                       measurements=measurements,controller=controller.record())],
        qualification='Controls built-in coordinate-rotation horizon charges at fixed numerical resolution; no AKV, eccentricity or evolution qualification.')
    accepted_archive=initial_archive;damping=1.
    write(args.output/'report.json',report)
    for evaluation in range(1,args.max_evaluations+1):
        if np.max(abs(controller.f))<=args.control_tolerance:
            report['status']='converged';break
        try:
            proposal=controller.propose(damping)
        except ValueError as error:
            report['status']='control_jacobian_failed'
            report['failure']=str(error)
            break
        trial=aligned_configuration(config,proposal['parameters'],args.target_mass)
        folder=args.output/f'evaluation-{evaluation:02d}';folder.mkdir()
        write(folder/'configuration.json',trial)
        attempt=dict(evaluation=evaluation,parameters=proposal['parameters'].tolist(),
            fraction=proposal['fraction'],condition_number=proposal['condition_number'],
            accepted=False,directory=str(folder.resolve()))
        report['attempts'].append(attempt);write(args.output/'report.json',report)
        command=[sys.executable,str(root/'validation/hyperboloidal/run_binary.py'),
            '--configuration',str(folder/'configuration.json'),'--output',str(folder/'solve'),
            '--library',str(args.library.resolve()),'--initial-archive',str(accepted_archive),
            '--parameter-warm-start','--stopping','native','--tolerance',str(args.solve_tolerance),
            '--walltime',str(args.solve_seconds)]
        attempt['solve']=execute(command,folder/'solve.log',args.solve_seconds+60)
        path=folder/'solve/report.json'
        solved=json.loads(path.read_text()) if path.exists() else {}
        if (attempt['solve']['returncode']!=0 or solved.get('status')!='converged'
                or solved.get('source_changes_during_run')):
            attempt['rejection']='elliptic solve did not complete with frozen sources'
            damping*=.5;write(args.output/'report.json',report);continue
        archive=(folder/'solve/solution.npz').resolve()
        command=[sys.executable,str(root/'validation/hyperboloidal/measure_binary_horizons.py'),
            '--solution',str(archive),'--output',str(folder/'horizons')]
        for key,value in settings.items():command.extend(('--'+key.replace('_','-'),str(value)))
        attempt['finder']=execute(command,folder/'horizons.log',2*settings.get('seconds',180)+120)
        path=folder/'horizons/horizons.json'
        measured=json.loads(path.read_text()) if path.exists() else {}
        try:
            if attempt['finder']['returncode']!=0 or measured.get('archive_sha256')!=digest(archive):
                raise ValueError('finder did not complete on the recorded candidate')
            finder_identity(measured,expected=native_identity)
            f,obs=horizon_control_residual(measured,**gate)
            attempt['residual']=f.tolist();attempt['measurements']=obs
            accepted=controller.accept(proposal['parameters'],f)
        except ValueError as error:
            accepted=False;attempt['rejection']=str(error)
        if accepted:
            accepted_archive=archive;damping=1.;attempt['accepted']=True
            entry=dict(iteration=controller.accepted_steps,archive=str(archive),
                       archive_sha256=digest(archive),measurements=obs,controller=controller.record())
            # Asymptotic monitors use the same frozen cut and do not enter F.
            command=[sys.executable,str(root/'validation/hyperboloidal/diagnose_bondi.py'),
                '--archive',str(archive),'--output',str(folder/'bondi'),
                '--orders','16','24','--radii','.97','.99']
            attempt['bondi']=execute(command,folder/'bondi.log',180)
            if attempt['bondi']['returncode']==0:
                entry['bondi']=json.loads((folder/'bondi/report.json').read_text())['charges'][-1]
            report['accepted'].append(entry)
        else:
            attempt.setdefault('rejection','normalized residual did not decrease')
            damping*=.5
        print(json.dumps(dict(evaluation=evaluation,accepted=accepted,
                              accepted_residual=controller.f.tolist(),damping=damping)),flush=True)
        write(args.output/'report.json',report)
    if report['status']=='running':
        report['status']='converged' if np.max(abs(controller.f))<=args.control_tolerance else 'evaluation_budget_exhausted'
    report.update(selected_archive=str(accepted_archive),selected_archive_sha256=digest(accepted_archive),
        final_controller=controller.record(),seconds=time.monotonic()-started,
        source_changes={str(f.relative_to(root)):digest(f) for f in source_files
                        if digest(f)!=hashes[str(f.relative_to(root))]})
    if report['source_changes']:report['status']='source_changed_unqualified'
    write(args.output/'report.json',report)
    print(json.dumps(dict(status=report['status'],residual=controller.f.tolist(),
                         selected_archive=str(accepted_archive)),indent=2),flush=True)
    raise SystemExit(0 if report['status']=='converged' else 1)


if __name__=='__main__':main()
