"""Collect final saved AKV-calibrated constraint/charge evidence, without sampling."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    base = Path(__file__).resolve().parent.parent
    inputs = {}

    def read(path):
        path = Path(path); inputs[str(path)] = sha(path)
        return json.loads(path.read_text())

    control = read(base / 'calibration-01/report.json')
    assert control['status'] == 'converged' and not control['source_changes']
    assert control['spin_definition'] == 'cook-whiting-akv'
    unit = control['units']['mass_unit_code']
    prepared = read(base / 'final-validation-01/preparation-receipt.json')
    middle_identity = read(base / 'final-validation-01/middle-archive-identity.json')
    planning_clarification = read(base / 'final-validation-01/middle-planning-clarification.json')
    assert middle_identity['status'] == 'passed-identical-runtime-and-planned-configuration'
    rows = []
    for level in ('middle', 'fine'):
        folder = base / 'final-validation-01' / ('constraints-' + level)
        completion = read(folder / 'completion.json')
        assert completion['source_unchanged'] and completion['standard_checks']
        axis = read(folder / 'axis-report.json')
        fixed = read(folder / 'standard-fixed/report.json')
        dense = read(folder / 'standard-dense/report.json')
        af, ff, df = axis['independent_steps'][-1], fixed['physical_observer'][-1], dense['independent_steps'][-1]
        H = max(af['H_linf'], ff['H_linf'], df['composite_selected_H_linf'])
        M = max(af['M_norm_linf'], ff['M_norm_linf'], df['composite_selected_M_norm_linf'])
        profile = folder / 'standard-dense/profiles.npz'; inputs[str(profile)] = sha(profile)
        with np.load(profile, allow_pickle=False) as z:
            x, patches, chosen = z['scan_points'], z['scan_patches'], z['selected_indices']
            assert np.array_equal(np.unique(x, axis=0), np.unique(x[patches == 'auto'], axis=0))
            j = int(np.argmax(abs(z['independent_H'][-1]))); i = int(chosen[j])
            auto = np.flatnonzero(np.all(x == x[i], axis=1) & (patches == 'auto'))
            assert len(auto) == 1
            a = int(auto[0]); r = float(np.linalg.norm(x[i]))
            auto_ids = np.flatnonzero(patches == 'auto')
            mandatory_h = int(auto_ids[np.argmax(abs(z['selector_H'][auto_ids]))])
            mandatory_m = int(auto_ids[np.argmax(z['selector_M_norm'][auto_ids])])
            assert mandatory_h in chosen and mandatory_m in chosen
            routes = dict(patch_records=len(x), distinct_positions=len(np.unique(x, axis=0)),
                every_position_has_auto_selector=True, mandatory_auto_extrema_independently_observed=True,
                raw_independent_H_maximum=dict(xyz=x[i].tolist(), radius=r, patch=str(patches[i]),
                    H=float(z['independent_H'][-1, j]), actual_export_route=(
                        'core' if r <= .41 else 'shell' if r >= .49 else 'C6 blend'),
                    auto_selector_H=float(z['selector_H'][a]), auto_independently_observed=bool(a in chosen)),
                qualification='The actual-export maxima include selected auto routes only; explicit patch controls remain saved. Auto values not independently selected retain their selector status.')
        bondi_folder = base / ('final-bondi-' + level + '-01')
        bondi = read(bondi_folder / 'report.json')
        provenance = read(bondi_folder / 'frozen-context-receipt.json')
        assert provenance['status'] == 'complete' and not provenance['source_changes']
        assert bondi['archive_sha256'] == axis['archive_sha256']
        charge = bondi['charges'][-1]
        rows.append(dict(level=level, archive=axis['archive'], archive_sha256=axis['archive_sha256'],
            configuration=axis['configuration'], plan_sha256=axis['plan_sha256'],
            selector_points=sum(f['points'] for f in axis['families'].values()),
            sampled_H_code=H, sampled_M_norm_code=M,
            sampled_H_reported=H*unit**2, sampled_M_norm_reported=M*unit**2,
            axis_observer_steps=axis['independent_steps'], fixed_observer_steps=fixed['physical_observer'],
            dense_observer_steps=dense['independent_steps'], dense_route_explanation=routes,
            scri=fixed['scri'], overlap=fixed['overlap'], punctures=fixed['punctures'],
            bondi_code=charge,
            bondi_reported=dict(energy=charge['energy']/unit,
                momentum=(np.asarray(charge['momentum'])/unit).tolist(),
                angular_momentum=(np.asarray(charge['angular_momentum'])/unit**2).tolist()),
            bondi_angular_changes_code=bondi['finest_quadrature_change'],
            hawking_spheres_code=bondi['hawking_spheres']))
    middle, fine = rows
    assert middle['plan_sha256'] == fine['plan_sha256'] == prepared['shared_point_archive_sha256']
    assert fine['archive_sha256'] == control['selected_archive_sha256']
    assert middle['archive_sha256'] == middle_identity['archive_sha256']
    differences = dict(energy_code=fine['bondi_code']['energy']-middle['bondi_code']['energy'],
        angular_momentum_code=(np.asarray(fine['bondi_code']['angular_momentum'])-middle['bondi_code']['angular_momentum']).tolist(),
        momentum_code=(np.asarray(fine['bondi_code']['momentum'])-middle['bondi_code']['momentum']).tolist())
    limits = [
        'The same final calibrated free data, momenta, coordinates, slicing, shell and C6 export are used; only core resolution changes.',
        'The fresh seed-bound plan has exactly the same 32,353 Cartesian positions and labels as the coordinate-spin baseline plan.',
        'Elliptic selectors locate extrema. Independent Cartesian ADM FD4 checks use four spacings at selected extrema and the fixed probes.',
        'Actual-export maxima exclude intentionally forced separate-patch controls; every distinct dense location still has an auto-route selector.',
        'Finite sampled maxima are not global bounds, volume L2 norms, or horizon-exterior norms. The smallest FD spacing is not presumed exact.',
        'Two calibrated resolutions give sensitivity, not an asymptotic convergence order or rigorous error bound.',
        'Direct scri checks do not prove full no-log regularity, continuum existence, or future evolution stability.',
        'Bondi E/P/J are conditional fixed-cut/frame monitors. Quadrature sensitivity is distinct from elliptic accuracy; no CoM/rest-frame transformation is claimed.',
        'Native MOTS and AKV angular/grid qualification is separately recorded by the horizon task; this receipt does not replace it.',
        'No evolution, initial RHS, eccentricity measurement, or post-relaxation target claim is made.']
    report = dict(status='completed-bounded-AKV-calibrated-initial-data-diagnostics',
        evolution_steps=0, rhs_calls=0, selected_archive=control['selected_archive'],
        selected_archive_sha256=control['selected_archive_sha256'],
        units=dict(control['units'], inverse_length_factor=unit, physical_constraint_scalar_factor=unit**2),
        controller=dict(accepted_steps=control['final_controller']['accepted_steps'],
            target=control['target'], tolerance=control['control_tolerance'],
            residual=control['final_controller']['residual'], measurements=control['accepted'][-1]['measurements']),
        rows=rows, fine_minus_middle=differences,
        measured_reduction_factors=dict(H=middle['sampled_H_code']/fine['sampled_H_code'],
            M=middle['sampled_M_norm_code']/fine['sampled_M_norm_code']),
        baseline_summary=str(base.parent / 'parameter-control/final-independent-validation-summary-01/report.json'),
        qualifications=limits, input_sha256=inputs, collector_sha256=sha(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    lines = ['# AKV-calibrated initial-data validation', '',
        'All physical quantities below use the fixed M0=1/3 reporting unit. Raw internal values and all four FD spacings remain in the JSON receipt.', '',
        '| Core resolution | Sampled M0² H maximum | Sampled M0² momentum-norm maximum | Bondi E/M0 | Jz/M0² |',
        '|---|---:|---:|---:|---:|']
    for row in rows:
        c = row['configuration']['core']; b = row['bondi_reported']
        lines.append(f"| {c['radial_points']}×{c['polar_points']} | {row['sampled_H_reported']:.9g} | {row['sampled_M_norm_reported']:.9g} | {b['energy']:.12g} | {b['angular_momentum'][2]:.12g} |")
    m = report['controller']['measurements']
    lines += ['', f"Reported component masses: {m['reported_masses']}; signed dimensionless AKV spins: {m['dimensionless_spins']}.",
        f"Measured normalized mass sum: {m['reported_total_horizon_mass']:.15g}; it is not reset to one.", '',
        f"Fine-minus-middle: E/M0={differences['energy_code']/unit:.9g}; Jz/M0²={differences['angular_momentum_code'][2]/unit**2:.9g}.", '',
        'Fine direct scri defects:']
    for key in ('outer_robin_linf','phi_minus_one_linf','phi_gradient_linf','phi_hessian_linf','null_normal_linf','leading_umbilic_shear_linf','Ahat_trace_linf'):
        lines.append(f"- {key}: {fine['scri'][key]:.6g}")
    lines += ['', 'Limitations:', ''] + ['- ' + q for q in limits]
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')
    compact_rows = []
    for row in rows:
        compact_rows.append({k: row[k] for k in (
            'level', 'archive', 'archive_sha256', 'plan_sha256', 'selector_points',
            'sampled_H_code', 'sampled_M_norm_code', 'sampled_H_reported',
            'sampled_M_norm_reported', 'scri', 'dense_route_explanation', 'bondi_reported')})
        compact_rows[-1].update(
            bondi_code={k: row['bondi_code'][k] for k in ('energy','momentum','angular_momentum')},
            bondi_quadrature_changes_code=row['bondi_angular_changes_code'],
            hawking_spheres_code=[dict(radius=h['radius'],
                mass=h['quadratures'][-1]['hawking_mass'],
                energy_difference=h['energy_difference'],
                angular_quadrature_change=h['angular_quadrature_change'])
                for h in row['hawking_spheres_code']])
    compact = dict(status=report['status'], evolution_steps=0, rhs_calls=0,
        gates=dict(controller_converged=True, controller_source_unchanged=True,
            fine_and_middle_audits_complete=True, observer_source_unchanged=True,
            actual_middle_matches_recorded_final_configuration=True,
            angular_plan_assumption_corrected_explicitly=True,
            same_final_free_data_and_implementation=True,
            baseline_32353_positions_and_families_identical=True,
            bondi_frozen_contexts_verified=True),
        selected_archive_sha256=report['selected_archive_sha256'],
        middle_archive_sha256=middle['archive_sha256'], units=report['units'],
        controller=report['controller'], rows=compact_rows,
        middle_planning_clarification=planning_clarification,
        fine_minus_middle=differences, measured_reduction_factors=report['measured_reduction_factors'],
        qualifications=limits, detailed_report=str((args.output / 'report.json').resolve()),
        detailed_report_sha256=sha(args.output / 'report.json'), input_sha256=inputs,
        collector_sha256=sha(__file__))
    compact_path = base / 'final-validation-01/report.json'
    if compact_path.exists():
        raise FileExistsError(compact_path)
    compact_path.write_text(json.dumps(compact, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=report['status'], rows=[dict(level=r['level'], H=r['sampled_H_code'], M=r['sampled_M_norm_code'], E=r['bondi_code']['energy'], Jz=r['bondi_code']['angular_momentum'][2]) for r in rows], differences=differences), indent=2))


if __name__ == '__main__':
    main()
