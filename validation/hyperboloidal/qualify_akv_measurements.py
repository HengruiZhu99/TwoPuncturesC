"""Hash-bound qualification of a fixed Cook--Whiting measurement functional.

Combines angular degree, quadrature, finder-surface and initial-data grid
comparisons. Target agreement is optional: an uncalibrated initial state can
qualify its measurement functional. Differences are sensitivities, not error
bounds. No new horizon search, elliptic solve or evolution is performed.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from hyperboloidal_parameter_control import akv_horizon_control_residual
from control_binary_parameters import finder_identity, akv_identity

FINDER_KEYS=('lmax','ntheta','iterations','seconds','maximum_samples','flow_alpha',
             'expansion_tolerance','mass_tolerance','radius_factor')
CORE_RESOLUTION_KEYS=('radial_points','polar_points','mmax','azimuth_points')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _changed_fields(a,b):
    return {k for k in set(a)|set(b) if a.get(k)!=b.get(k)}


def _same_physics(a,b):
    left,right=deepcopy(a),deepcopy(b)
    for config in (left,right):
        for key in CORE_RESOLUTION_KEYS:config.get('core',{}).pop(key,None)
    if left!=right:
        raise ValueError('grid comparison changes physics, layer, export or a non-core resolution setting')
    if a.get('core')==b.get('core'):
        raise ValueError('grid comparison must actually change the core resolution')


def validate_reports(reports, *, target_mass=1/6, target_spin=.7,
                     control_tolerance=1e-5, axis_tolerance=1e-3,
                     require_target=False):
    """Validate complete real report contents; file binding is done separately."""
    initial=reports['initial']; settings=initial['akv_settings'];units=initial['units']
    native_settings={k:initial['options'][k] for k in FINDER_KEYS}
    if 'flow' in initial['options']:
        native_settings['flow']=initial['options']['flow']
    native_identity=finder_identity(initial)
    observer_identity=akv_identity(initial,settings,units)
    metrics={};residuals={}
    for name,report in reports.items():
        if not report.get('valid') or report.get('status')!='complete':
            raise ValueError(name+': complete valid AKV measurement required')
        finder_identity(report,expected=native_identity)
        # Truncation/quadrature comparisons intentionally vary these settings,
        # but all use exactly the same observer source and per-hole settings.
        akv_identity(report,report['akv_settings'],units,expected=observer_identity)
        allowed=({'lmax','ntheta','nphi'} if name=='degree' else
                 {'ntheta','nphi'} if name=='quadrature' else set())
        if _changed_fields(settings,report['akv_settings'])-allowed:
            raise ValueError(name+': AKV definition/orientation/qualification settings changed')
        native_allowed={'lmax','ntheta','seconds','maximum_samples'} if name=='surface' else set()
        other_native={k:report['options'][k] for k in FINDER_KEYS}
        if 'flow' in native_settings:
            other_native['flow']=report['options'].get('flow','standard')
        elif report['options'].get('flow','standard')!='standard':
            raise ValueError(name+': native finder flow weighting changed')
        if _changed_fields(native_settings,other_native)-native_allowed:
            raise ValueError(name+': native finder settings changed outside intended comparison')
        if report['options'].get('no_batch')!=initial['options'].get('no_batch'):
            raise ValueError(name+': finder batching changed')
        if name in ('degree','quadrature','surface'):
            if report['archive_sha256']!=initial['archive_sha256'] or report['configuration']!=initial['configuration']:
                raise ValueError(name+': angular comparison requires the exact same archive and physics')
        if name in ('degree','quadrature'):
            left=[h['native_trial_sha256'] for h in sorted(initial['horizons'],key=lambda h:h['hole_index'])]
            right=[h['native_trial_sha256'] for h in sorted(report['horizons'],key=lambda h:h['hole_index'])]
            if left!=right:raise ValueError(name+': accepted native surface changed')
        if name=='grid':
            if report['archive_sha256']==initial['archive_sha256']:
                raise ValueError('grid comparison must use a different resolved state')
            _same_physics(initial['configuration'],report['configuration'])
        residual,metric=akv_horizon_control_residual(report,target_mass=target_mass,
            target_spin=target_spin,expansion_tolerance=native_settings['expansion_tolerance'],
            axis_tolerance=axis_tolerance,orientation=settings['orientation'],
            mass_unit=units['mass_unit_code'])
        metrics[name]=metric;residuals[name]=residual.tolist()
    if reports['degree']['akv_settings']['lmax']<=settings['lmax']:
        raise ValueError('degree comparison must increase AKV degree')
    if reports['quadrature']['akv_settings']['ntheta']<=settings['ntheta']:
        raise ValueError('quadrature comparison must increase angular order')
    if reports['surface']['options']['lmax']<=native_settings['lmax'] or reports['surface']['options']['ntheta']<=native_settings['ntheta']:
        raise ValueError('surface comparison must increase both native shape and quadrature order')
    differences={}
    for name in ('degree','quadrature','surface','grid'):
        differences[name]=dict(
            mass_relative_linf=float(np.max(abs(np.array(metrics[name]['masses'])-metrics['initial']['masses']))/target_mass),
            spin_linf=float(np.max(abs(np.array(metrics[name]['dimensionless_spins'])-metrics['initial']['dimensionless_spins']))))
    angular_mass=max(differences[n]['mass_relative_linf'] for n in ('degree','quadrature','surface'))
    angular_spin=max(differences[n]['spin_linf'] for n in ('degree','quadrature','surface'))
    grid_mass=differences['grid']['mass_relative_linf'];grid_spin=differences['grid']['spin_linf']
    floor=max(10*max(angular_mass,angular_spin,grid_mass,grid_spin),1e-8)
    if not np.isfinite(control_tolerance) or control_tolerance<floor:
        raise ValueError('control tolerance is below the measured operational sensitivity floor')
    target_error=float(np.max(np.abs(residuals['initial'])))
    if require_target and target_error>control_tolerance:
        raise ValueError('final AKV target agreement exceeds the declared control tolerance')
    return dict(finder_settings=native_settings,finder_identity=native_identity,
        akv_observer_identity=observer_identity,mass_normalization=target_mass,
        spin_normalization='S_AKV/M_AKV^2',units=units,spin_definition='cook-whiting-akv',
        akv_settings=settings,angular_mass_relative_linf=angular_mass,
        angular_spin_linf=angular_spin,grid_mass_relative_linf=grid_mass,
        grid_spin_linf=grid_spin,operational_tolerance_floor=floor,
        control_tolerance=control_tolerance,comparison_sensitivities=differences,
        initial_target_residual=residuals['initial'],initial_target_linf=target_error,
        targets_required=bool(require_target),targets_satisfied=target_error<=control_tolerance,
        target_mass=target_mass,target_spin=target_spin,axis_tolerance=axis_tolerance,
        axis_tilt_radians={name:metric['axis_tilt_radians'] for name,metric in metrics.items()})


def _bind_report(path,report):
    archive=Path(report['solution'])
    if digest(archive)!=report['archive_sha256']:raise ValueError('archive hash mismatch: '+str(path))
    native=Path(report['native_report'])
    if digest(native)!=report['native_report_sha256']:raise ValueError('native report hash mismatch')
    for hole in report['horizons']:
        trial=path.parent/f'hole-{hole["hole_index"]}.native-trial.json'
        if digest(trial)!=hole['native_trial_sha256']:raise ValueError('native surface coefficient hash mismatch')
    # Exact observer snapshots, rather than whichever source is currently on
    # disk, bind historical measurements to their implementation.
    for source,expected in report['akv_source_sha256'].items():
        copy=path.parent/'akv_source_snapshot'/Path(source).name
        if digest(copy)!=expected:raise ValueError('AKV observer snapshot hash mismatch')
    if digest(report['native_seed_library'])!=report['native_seed_library_sha256']:
        raise ValueError('native geometry library hash mismatch')
    return dict(path=str(path),sha256=digest(path),archive_sha256=report['archive_sha256'],
                native_report_sha256=report['native_report_sha256'])


def _validate_mode_audit(mode,paths,reports):
    if mode.get('status')!='complete' or mode.get('source_changes'):
        raise ValueError('completed source-stable common-mode observer required')
    if mode['archive_sha256']!=reports['initial']['archive_sha256']:
        raise ValueError('mode observer is bound to a different archive')
    if mode['input_reports']!=[str(paths['initial']),str(paths['degree'])]:
        raise ValueError('mode observer compares different measurement reports')
    for name in ('initial','degree'):
        if mode['source_sha256'].get(str(paths[name]))!=digest(paths[name]):
            raise ValueError('mode observer report hash mismatch')
    if len(mode['holes'])!=2 or sorted(h['hole_index'] for h in mode['holes'])!=[0,1]:
        raise ValueError('both independent modes must be audited')
    summary=[]
    for hole in mode['holes']:
        if hole['test_lmax']<=reports['degree']['akv_settings']['lmax'] or hole['ntheta']<=reports['degree']['akv_settings']['ntheta']:
            raise ValueError('mode audit must enlarge the test space and quadrature')
        if hole['curvature_min']<=0 or hole['gauss_bonnet_relative_error']>1e-5:
            raise ValueError('independent mode geometry check failed')
        if len(hole['pairs'])!=1 or hole['pairs'][0]['physical_vector_relative_L2']>1e-5:
            raise ValueError('AKV eigenfunction refinement disagreement is unresolved')
        for candidate in hole['candidates']:
            if (candidate['critical_points_found']!=2 or
                abs(candidate['normalization_relative_defect'])>1e-8 or
                max(abs(x) for x in candidate['exact_gradient_spin_shifts'])>1e-10 or
                candidate['weak_residual_over_saved_gap']>1e-5):
                raise ValueError('independent AKV weak/normalization/gauge check failed')
        residuals=[c['weak_residual_B_dual'] for c in hole['candidates']]
        if residuals[1]>residuals[0]+1e-12:raise ValueError('enlarged weak residual does not improve')
        summary.append(dict(hole_index=hole['hole_index'],
            physical_vector_relative_L2=hole['pairs'][0]['physical_vector_relative_L2'],
            weak_residual_B_dual=residuals,
            residual_over_gap=[c['weak_residual_over_saved_gap'] for c in hole['candidates']],
            retained_B_dual=[c['block_B_dual']['retained'] for c in hole['candidates']],
            unresolved_B_dual=[c['block_B_dual']['unresolved'] for c in hole['candidates']]))
    return summary


def _negative_controls(reports,options):
    trials=[]
    def reject(name,modify,extra=None):
        changed=deepcopy(reports);modify(changed)
        try:validate_reports(changed,**dict(options,**(extra or {})))
        except (ValueError,KeyError) as error:trials.append(dict(name=name,rejected=True,reason=str(error)))
        else:raise RuntimeError('negative qualification control was accepted: '+name)
    def source(r):
        p=next(p for p in r['degree']['akv_source_sha256'] if p.endswith('/python/hyperboloidal_akv.py'))
        r['degree']['akv_source_sha256'][p]='f'*64
    reject('changed AKV observer',source)
    reject('angular comparison on different archive',lambda r:r['degree'].update(archive_sha256='a'*64))
    reject('axis tilt discarded',lambda r:r['initial']['horizons'][0]['akv'].update(pole_axis=[1.,0.,0.]))
    reject('grid comparison changes layer',lambda r:r['grid']['configuration'].setdefault('reference',{}).update(unrequested_layer_change=True))
    reject('same-state grid comparison',lambda r:r['grid'].update(archive_sha256=r['initial']['archive_sha256']))
    reject('native dependency mismatch',lambda r:r['degree']['finder_provenance'].update(library_sha256='b'*64))
    return trials


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('initial','degree','quadrature','surface','grid','mode-audit','kerr-check','affine-kerr-check','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--target-mass',type=float,default=1/6)
    parser.add_argument('--target-spin',type=float,default=.7)
    parser.add_argument('--control-tolerance',type=float,default=1e-5)
    parser.add_argument('--axis-tolerance',type=float,default=1e-3)
    parser.add_argument('--require-target',action='store_true')
    args=parser.parse_args()
    paths={name:getattr(args,name).resolve() for name in ('initial','degree','quadrature','surface','grid')}
    reports={name:json.loads(path.read_text()) for name,path in paths.items()}
    options={key:getattr(args,key) for key in ('target_mass','target_spin','control_tolerance','axis_tolerance','require_target')}
    result=validate_reports(reports,**options)
    inputs={name:_bind_report(paths[name],report) for name,report in reports.items()}
    mode_path=args.mode_audit.resolve();mode=json.loads(mode_path.read_text())
    mode_summary=_validate_mode_audit(mode,paths,reports)
    module_hash=result['akv_observer_identity']['python/hyperboloidal_akv.py']
    kerr_receipts=[]
    for path,script in ((args.kerr_check,'check_module.py'),(args.affine_kerr_check,'check_affine_kerr.py')):
        path=path.resolve();record=json.loads(path.read_text())
        if (record.get('status')!='passed' or record.get('module_sha256_before')!=module_hash
                or record.get('module_sha256_after')!=module_hash or digest(path.parent/script)!=record['script_sha256']):
            raise ValueError('independent Kerr control is not passed and source-bound')
        kerr_receipts.append(dict(path=str(path),sha256=digest(path),module_sha256=module_hash))
    negative=_negative_controls(reports,options)
    if not result['targets_satisfied']:
        try:validate_reports(reports,**dict(options,require_target=True))
        except ValueError as error:negative.append(dict(name='uncalibrated state fails final target gate',rejected=True,reason=str(error)))
        else:raise RuntimeError('final target gate accepted the uncalibrated state')
    else:
        # A calibrated state must not qualify for a different target merely
        # because its measurement procedure passes. Keep the real reports
        # immutable and change only this negative-control target argument.
        probe=dict(options,require_target=True,target_spin=args.target_spin+10*args.control_tolerance)
        try:validate_reports(reports,**probe)
        except ValueError as error:negative.append(dict(name='different spin target fails final target gate',rejected=True,reason=str(error)))
        else:raise RuntimeError('final target gate accepted a deliberately different spin target')
    result.update(qualified=True,initial_archive_sha256=reports['initial']['archive_sha256'],
        initial_horizons_sha256=digest(paths['initial']),inputs=inputs,
        mode_audit=dict(path=str(mode_path),sha256=digest(mode_path),holes=mode_summary),
        independent_Kerr_checks=kerr_receipts,negative_controls=negative,
        qualifier_sha256=digest(__file__),
        caveats=['Finite angular/grid differences are sensitivities, not rigorous continuum error bounds.',
                 'The nonzero enlarged-space weak residual is retained. Its gap quotient is a field diagnostic, not a proven spin-error floor.',
                 'The lowest mode is qualified only over the finite tested harmonic and quadrature family.',
                 'No evolution, eccentricity control, symmetry averaging, or trial-dependent unit renormalization.'])
    output=args.output.resolve()
    if output.exists():raise FileExistsError('qualification receipts are immutable')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('qualified','operational_tolerance_floor',
        'initial_target_linf','targets_satisfied','angular_mass_relative_linf','angular_spin_linf',
        'grid_mass_relative_linf','grid_spin_linf')},indent=2))


if __name__=='__main__':main()
