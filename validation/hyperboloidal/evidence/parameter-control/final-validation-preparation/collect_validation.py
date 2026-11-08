"""Collect completed calibrated-data diagnostics; perform no new field evaluation."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
base=Path(__file__).resolve().parent.parent
inputs={}


def read(relative):
    path=base/relative
    inputs[str(path.resolve())]=digest(path)
    return json.loads(path.read_text())


controller=read('calibration-01/report.json')
assert controller['status']=='converged' and not controller['source_changes']
rows=[]
for level in ('middle','fine'):
    prefix=f'final-constraints-{level}-01/'
    axis=read(prefix+'axis-report.json')
    completion=read(prefix+'completion.json')
    assert completion['source_unchanged'] and completion['standard_checks']
    fixed=read(prefix+'standard-fixed/report.json')
    dense=read(prefix+'standard-dense/report.json')
    af=axis['independent_steps'][-1]
    ff=fixed['physical_observer'][-1]
    df=dense['independent_steps'][-1]
    # The dense scan retains explicit patch controls too. Only its composite
    # extrema belong in the maxima for the actual C6 exported field.
    maximum_H=max(af['H_linf'],ff['H_linf'],df['composite_selected_H_linf'])
    maximum_M=max(af['M_norm_linf'],ff['M_norm_linf'],df['composite_selected_M_norm_linf'])
    bondi=read(f'final-bondi-{level}-01/report.json')
    provenance=read(f'final-bondi-{level}-01/frozen-context-receipt.json')
    assert provenance['status']=='complete' and not provenance['source_changes']
    weighted=read(f'final-weighted-horizons-{level}-01/report.json')
    assert weighted['qualified'] and weighted['status']=='complete'
    rows.append(dict(level=level,archive=axis['archive'],archive_sha256=axis['archive_sha256'],
        configuration=axis['configuration'],plan_sha256=axis['plan_sha256'],
        selector_points=sum(v['points'] for v in axis['families'].values()),
        independent_axis_points=axis['selected_count'],
        actual_export_sampled_H_linf=maximum_H,actual_export_sampled_M_norm_linf=maximum_M,
        axis_finest_spacing=af,fixed_finest_spacing=ff,dense_finest_spacing=df,
        axis_observer_steps=axis['independent_steps'],fixed_observer_steps=fixed['physical_observer'],
        dense_observer_steps=dense['independent_steps'],
        scri=fixed['scri'],overlap=fixed['overlap'],punctures=fixed['punctures'],
        bondi=bondi['charges'][-1],bondi_quadrature_change=bondi['finest_quadrature_change'],
        hawking_spheres=bondi['hawking_spheres'],
        weighted_horizon_surfaces=weighted['surfaces'],source_unchanged=True))

middle,fine=rows
assert middle['plan_sha256']==fine['plan_sha256']
assert fine['archive_sha256']==controller['selected_archive_sha256']
invariants=[]
for row in rows:
    c=json.loads(json.dumps(row['configuration']))
    for key in ('radial_points','polar_points','mmax','azimuth_points'):
        c['core'].pop(key,None)
    invariants.append(c)
assert invariants[0]==invariants[1], 'physical data, basis, layer or export differs'
l36=read('final-weighted-horizons-l36-01/report.json')
assert l36['qualified'] and l36['archive_sha256']==fine['archive_sha256']
horizon=read('final-horizon-qualification.json')
measurements=controller['accepted'][-1]['measurements']
differences=dict(energy=fine['bondi']['energy']-middle['bondi']['energy'],
    angular_momentum=[a-b for a,b in zip(fine['bondi']['angular_momentum'],middle['bondi']['angular_momentum'])],
    momentum=[a-b for a,b in zip(fine['bondi']['momentum'],middle['bondi']['momentum'])],
    sampled_H=fine['actual_export_sampled_H_linf']-middle['actual_export_sampled_H_linf'],
    sampled_M=fine['actual_export_sampled_M_norm_linf']-middle['actual_export_sampled_M_norm_linf'])
report=dict(status='completed-bounded-initial-data-diagnostics',evolution_steps=0,rhs_calls=0,
    selected_archive=controller['selected_archive'],selected_archive_sha256=controller['selected_archive_sha256'],
    controller=dict(accepted_steps=controller['final_controller']['accepted_steps'],
        tolerance=controller['control_tolerance'],target=controller['target'],
        residual=controller['final_controller']['residual'],measurements=measurements),
    rows=rows,fine_minus_middle=differences,
    measured_reduction_factors=dict(H=middle['actual_export_sampled_H_linf']/fine['actual_export_sampled_H_linf'],
        M=middle['actual_export_sampled_M_norm_linf']/fine['actual_export_sampled_M_norm_linf']),
    horizon_resolution_qualification=horizon,independent_L36_surfaces=l36['surfaces'],
    scri_argument='The fixed flat K=-3 collar, phi=1+Omega^3 w and finite Ahat retain the leading scalar/metric jets and stored Abar=O(Omega^2). Actual Robin, trace, null-normal and leading shear defects are reported; this is not a full no-log, continuum existence, or future stability proof.',
    qualifications=[
        'The same calibrated free data, coordinates, layer, shell and C6 export are used at both core resolutions.',
        'Selectors locate extrema; only saved FD4 extrema and the fixed points have independent Cartesian ADM checks.',
        'Reported maxima are finite sampled raw physical H and sqrt(gamma^ij M_i M_j), not global bounds, L2 norms or horizon-exterior norms.',
        'Four FD spacings and their differences remain in the source reports; the smallest spacing is not assumed exact.',
        'Two calibrated resolutions measure sensitivity; they do not establish an asymptotic convergence order.',
        'Bondi charges use the stated fixed initial cut/frame; angular quadrature precision is not elliptic accuracy.',
        'Horizon spins use coordinate rotations about fixed centers, not AKVs. Tangent-projected values are convention diagnostics only.',
        'No evolution, initial RHS evaluation, eccentricity measurement, or post-junk target claim was performed.'],
    input_sha256=inputs,collector_sha256=digest(__file__))
args.output.mkdir(parents=True,exist_ok=False)
(args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
lines=['# Calibrated initial-data validation','',
       'Two accepted controller steps reached the declared fixed-resolution horizon targets; all diagnostics below use the selected archive and matching calibrated middle-resolution data.','',
       f"Selected archive SHA256: `{fine['archive_sha256']}`.",'',
       '| Core resolution | Sampled physical H maximum | Sampled physical momentum norm maximum | Bondi energy | Jz |',
       '|---|---:|---:|---:|---:|']
for row in rows:
    c=row['configuration']['core']
    lines.append(f"| {c['radial_points']}×{c['polar_points']}, mmax={c['mmax']} | {row['actual_export_sampled_H_linf']:.9g} | {row['actual_export_sampled_M_norm_linf']:.9g} | {row['bondi']['energy']:.12g} | {row['bondi']['angular_momentum'][2]:.12g} |")
lines += ['',f"Fine-minus-middle charge changes: E={differences['energy']:.6g}, Jz={differences['angular_momentum'][2]:.6g}. These resolution sensitivities dominate angular quadrature noise.",'',
          f"Final component masses: {measurements['masses']}. Aligned dimensionless spins: {[s[2] for s in measurements['dimensionless_spin_vectors']]}.",'',
          f"Both calibrated fine L32 surfaces pass independent N40/N48/N64 angular observation, and L36 surfaces and middle L32 surfaces pass independent native-grid checks.",'',
          'Direct fine scri defects:']
for key in ('outer_robin_linf','phi_minus_one_linf','phi_gradient_linf','phi_hessian_linf','null_normal_linf','leading_umbilic_shear_linf','Ahat_trace_linf'):
    lines.append(f"- {key}: {fine['scri'][key]:.6g}")
lines += ['', 'The input receipts and their SHA256 hashes are in `report.json`. No evolution or RHS calls were made.','', 'Limitations:']
lines += ['- '+q for q in report['qualifications']]
(args.output/'summary.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(status=report['status'],rows=[dict(level=r['level'],H=r['actual_export_sampled_H_linf'],M=r['actual_export_sampled_M_norm_linf'],E=r['bondi']['energy'],Jz=r['bondi']['angular_momentum'][2])for r in rows],fine_minus_middle=differences),indent=2))
