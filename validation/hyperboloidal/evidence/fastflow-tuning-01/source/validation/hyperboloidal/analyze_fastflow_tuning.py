"""Compare retained FastFlow trials without resampling or evolving the data."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from hyperboloidal_akv import harmonic_jets, native_surface_coefficients


def read(path):
    return json.loads(path.read_text())


def history_lines(path):
    if path.exists():return path.read_text().splitlines()
    with gzip.open(str(path)+'.gz','rt') as stream:return stream.read().splitlines()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,help='write regenerated products here to preserve sealed input evidence')
    args=parser.parse_args();root=args.root;output_dir=args.output or root
    output_dir.mkdir(parents=True,exist_ok=True)
    cases=[('cflow-002-nodump','C flow, alpha=0.02'),
           ('alpha-004','C flow, alpha=0.04'),
           ('nflow-1-nodump','N flow, alpha=1'),
           ('nflow-15-rerun','N flow, alpha=1.5'),
           ('nflow-1-warm','N flow, alpha=1 (warm repeat)'),
           ('nflow-1-radius11','N flow, 10% larger seed')]
    baseline=read(root/cases[0][0]/'horizons.json')
    results={};history={};basis=None
    for name,label in cases:
        path=root/name;report=read(path/'horizons.json')
        assert report['valid'] and not report['source_changes'],name
        for key in ('archive_sha256','native_seed_library_sha256'):
            assert report[key]==baseline[key],(name,key)
        for key in ('lmax','ntheta','expansion_tolerance','mass_tolerance'):
            assert report['options'][key]==baseline['options'][key],(name,key)
        differences=[]
        for h,b in zip(report['horizons'],baseline['horizons']):
            assert h['hole_index']==b['hole_index']
            assert h['found'] and h['complete_surface'] and h['expansion_rms']<=1e-8
            i=h['hole_index'];trial=read(path/f'hole-{i}.last_trial.json')
            reference=read(root/cases[0][0]/f'hole-{i}.last_trial.json')
            if basis is None:
                basis=harmonic_jets(len(trial['a0'])-1,np.array(trial['theta']),np.array(trial['phi']))[0]
            delta=basis@(native_surface_coefficients(trial)-native_surface_coefficients(reference))
            differences.append(dict(hole=i,radial_linf=float(np.max(abs(delta))),
                relative_radial_linf=float(np.max(abs(delta))/b['mean_radius']),
                coordinate_mass_relative=abs(h['mass']/b['mass']-1),
                coordinate_spin_linf=float(np.max(abs(np.array(h['spin'])-b['spin']))),
                dimensionless_coordinate_spin=abs(h['dimensionless_spin']-b['dimensionless_spin'])))
            assert differences[-1]['relative_radial_linf']<1e-6,(name,differences[-1])
        logfile=root/(name+'.log')
        elapsed=[float(line.split()[1]) for line in logfile.read_text().splitlines() if line.startswith('real ')]
        results[name]=dict(label=label,iterations=[h['iterations'] for h in report['horizons']],
            expansion_rms=[h['expansion_rms'] for h in report['horizons']],
            full_process_seconds=elapsed[-1] if elapsed else None,
            finder_seconds=[h['seconds'] for h in report['horizons']],differences=differences,
            report_sha256=hashlib.sha256((path/'horizons.json').read_bytes()).hexdigest())
        history[name]=[[json.loads(line) for line in history_lines(path/f'hole-{i}.iterations.jsonl')] for i in (0,1)]
    exact=[]
    for i in (0,1):
        old=root.parent/'parallel-horizons-01/parallel'/f'hole-{i}.last_trial.json'
        new=root/'cflow-002-nodump'/f'hole-{i}.last_trial.json'
        exact.append(old.read_bytes()==new.read_bytes())
    assert all(exact),'default C flow changed when disabling basis dump / adding ABI3'
    output=dict(cases=results,old_C_flow_trial_byte_identical=exact,
                archive_sha256=baseline['archive_sha256'],
                note='Timings with disk-full pressure or cold compilation are not comparable; use warm C/N repeats. All comparisons use the same frozen numerical state. This is not a resolution study.')
    akv=read(root/'akv/horizons.json')
    prior=read(root.parent/'parallel-horizons-01/akv/horizons.json')
    assert akv['valid'] and akv['status']=='complete' and not akv['akv_source_changes']
    assert akv['akv_settings']==prior['akv_settings'] and akv['units']==prior['units']
    output['akv_comparison']=[]
    for h,b in zip(akv['horizons'],prior['horizons']):
        diff=dict(hole=h['hole_index'],mass_relative=abs(h['mass']/b['mass']-1),
                  signed_spin_relative=abs(h['signed_spin']/b['signed_spin']-1),
                  chi_absolute=abs(h['dimensionless_spin']-b['dimensionless_spin']),
                  reported=h['reported'])
        assert max(diff[k] for k in ('mass_relative','signed_spin_relative','chi_absolute'))<1e-10
        output['akv_comparison'].append(diff)
    output['sequential_parallel_trial_byte_identical']=[
        (root.parent/'parallel-horizons-01/sequential'/f'hole-{i}.last_trial.json').read_bytes()==
        (root.parent/'parallel-horizons-01/parallel'/f'hole-{i}.last_trial.json').read_bytes() for i in (0,1)]
    assert all(output['sequential_parallel_trial_byte_identical'])
    (output_dir/'comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4.3),layout='constrained')
    for name,label in cases[:4]:
        for i,hist in enumerate(history[name]):
            ax.semilogy([h['iteration'] for h in hist],[h['expansion_rms'] for h in hist],
                '-' if i==0 else '--',label=label if i==0 else None,
                color={'cflow-002-nodump':'C0','alpha-004':'C1','nflow-1-nodump':'C2','nflow-15-rerun':'C3'}[name])
    ax.axhline(1e-8,color='black',linestyle=':',linewidth=1,label='Unchanged acceptance threshold')
    ax.set(xlabel='FastFlow iteration',ylabel=r'Expansion RMS',
           title=r'Same binary data and angular grid ($l_{max}=32$); both holes shown')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output_dir/'convergence.png',dpi=180);fig.savefig(output_dir/'convergence.pdf')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
