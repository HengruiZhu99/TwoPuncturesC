"""Summarize saved failed-trial histories only; never calls the finder."""
from pathlib import Path
import hashlib,json,math,re
HERE=Path(__file__).resolve().parent
context=json.loads((HERE/'context.json').read_text())
OUT=Path(context['archive']).parent/'fastflow-diagnostic-01'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fields=['iteration','trial_area','trial_irreducible_mass','trial_mean_radius',
        'trial_min_radius','integrated_expansion','trial_spin_x','trial_spin_y',
        'trial_spin_z','trial_spin_magnitude']
holes=[]
for i in range(2):
    result_path=OUT/f'hole-{i}.result.json'
    result=json.loads(result_path.read_text())
    path=OUT/f'hole-{i}.horizon_verbose_0.txt'
    rows=[]
    for line in path.read_text().splitlines():
        if re.match(r'^\s*\d+\s+',line):
            values=list(map(float,line.split()))
            if len(values)==len(fields):rows.append(values)
    assert len(rows)>=100
    tail=rows[-100:]
    stats={}
    for field in ('trial_area','trial_mean_radius','trial_spin_x','trial_spin_y',
                  'trial_spin_z','trial_spin_magnitude'):
        column=fields.index(field);x=[row[column]for row in tail]
        variation=max(x)-min(x)
        resolution=10**(math.floor(math.log10(abs(x[-1])))-7) if x[-1] else None
        stats[field]=dict(first=x[0],last=x[-1],minimum=min(x),maximum=max(x),
            absolute_range=variation,last_minus_first=x[-1]-x[0],
            relative_range=(variation/abs(x[-1]) if abs(x[-1])>1e-12 else None),
            last_printed_increment=resolution,
            qualification='Trial-surface integral/coordinate diagnostic, not a found horizon charge; native printf uses seven digits after the exponent-format decimal. Zero printed variation is not proof of exactly constant values.')
    x=[row[0]for row in tail];y=[math.log(abs(row[5]))for row in tail]
    mx=sum(x)/len(x);my=sum(y)/len(y)
    slope=sum((a-mx)*(b-my)for a,b in zip(x,y))/sum((a-mx)**2 for a in x)
    final_mean=tail[-1][5]/tail[-1][1]
    rms=result.get('last_expansion_rms')
    holes.append(dict(hole=i,status=result['status'],found=result['found'],
        complete_surface_sampling=result['complete_surface'],iterations=result['iterations'],
        geometry_samples=result['geometry_samples'],seconds=result['seconds'],
        history_rows=len(rows),tail_first_iteration=int(tail[0][0]),tail_last_iteration=int(tail[-1][0]),
        tail_statistics=stats,integrated_expansion=dict(first=tail[0][5],last=tail[-1][5],
            last_over_first=tail[-1][5]/tail[0][5],log_absolute_slope_per_iteration=slope,
            average_multiplicative_factor_per_iteration=math.exp(slope)),
        final_area_mean_expansion_from_printed_history=final_mean,
        final_expansion_rms=rms,expansion_rms_target=context['parameters']['expansion_tolerance'],
        final_rms_over_target=rms/context['parameters']['expansion_tolerance'],
        final_nonuniform_expansion_rms=math.sqrt(max(0,rms*rms-final_mean*final_mean)),
        final_trial_global_radius_upper_bound=math.sqrt(sum(a*a for a in result['center']))+result['last_max_radius'],
        callback_errors=result['callback_errors'],
        input_sha256={str(result_path.name):sha(result_path),str(path.name):sha(path)}))
bridge_builds=list((HERE/'source_snapshot/build-hyperboloidal/fastflow-bridge').glob('*.json'))
assert len(bridge_builds)==1
native=json.loads(bridge_builds[0].read_text())
assert all(sha(name)==h for name,h in native['dependencies'].items())
assert all(sha(HERE/'source_snapshot'/name)==h for name,h in context['snapshot_sha256'].items())
report=dict(status='completed-trial-history-diagnostic',qualification='Both outputs remain unsuccessful horizon searches. Trial integrals are not measured black-hole masses or spins. No new search, evolution or physical acceptance.',
    archive=context['archive'],archive_sha256=context['archive_sha256'],parameters=context['parameters'],
    holes=holes,source_snapshot_unchanged=True,native_dependency_hashes_unchanged=True,
    causal_scope='A settled area/radius/spin-integral history and near-zero area-mean expansion coexist with a finite final RMS. This establishes a strongly nonuniform final expansion residual. The native log does not contain per-iteration RMS or angular residual spectra, so it does not by itself prove an RMS plateau or isolate angular truncation, sampler representation, or flow causes.',
    outer_overlap_scope='Final trial surfaces lie below the reported global-radius bounds. A future blend supported only at r=.41-.49 cannot change the geometry on those final trial surfaces.',
    native_build_provenance=str(bridge_builds[0]),analysis_sha256=sha(__file__))
(OUT/'history-analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({str(h['hole']):dict(status=h['status'],iterations=h['iterations'],seconds=h['seconds'],last_rms=h['final_expansion_rms'],area_mean=h['final_area_mean_expansion_from_printed_history'],area_range=h['tail_statistics']['trial_area']['absolute_range'],radius_range=h['tail_statistics']['trial_mean_radius']['absolute_range'],spin_range=h['tail_statistics']['trial_spin_magnitude']['absolute_range'],hmean_factor=h['integrated_expansion']['last_over_first']) for h in holes},indent=2))
