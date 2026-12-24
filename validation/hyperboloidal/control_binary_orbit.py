#!/usr/bin/env python3
"""Evolution-in-the-loop orbital eccentricity reduction driver for hyperboloidal BBHs.

Subcommands:
  init          Initialize an isolated work directory and controller state.
  analyze-trial Evaluate gates, initial AH/AKV charges, eccentricity, and Bondi news.
  propose       Emit the next (P_t, P_r) proposal and configuration JSON offline.
  prepare-id    Run warm-started CTT solve, log interior shear S_nn, and export fields.bin.
  submit-slurm  Submit an isolated Della gpu-test evolution leg for a trial directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hyperboloidal_eccentricity import (
    OMEGA_R_ANCHOR_MODES,
    estimate_bondi_news_eccentricity,
    estimate_eccentricity_ensemble,
)
from hyperboloidal_evolution_diagnostics import (
    evaluate_evolution_gates,
    load_ah_akv_csv,
    load_ah_csv,
    load_bondi_news,
    load_diag_csv,
    load_trajectory_csv,
    measure_interior_shear_diagnostic,
)
from hyperboloidal_orbit_control import (
    OrbitEccentricityController,
    apply_orbital_momenta,
    compute_analytic_response_jacobian,
    extract_binary_momentum_frame,
    recommended_pilot_end_time,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_campaign(path: Path) -> dict:
    return json.loads(path.read_text())


def _resolve_base_cfg(campaign: dict, campaign_path: Path) -> dict:
    ref = Path(campaign['base_id_configuration'])
    if not ref.is_absolute():
        ref = (campaign_path.parent / ref).resolve()
    return json.loads(ref.read_text())


def _json_default(obj):
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    if hasattr(obj, 'item'):
        return obj.item()
    raise TypeError(f'Not JSON serializable: {type(obj).__name__}')


def _state_path(work_dir: Path) -> Path:
    return work_dir / 'controller_state.json'


def _measure_estimator_locks(est_traj: dict, est_bondi: dict | None) -> dict:
    """Nuisance parameters to freeze for the campaign, taken from its first accepted trial.

    The retarded lag and the ratio of ``omega_r`` to its 3.5PN value depend on ``D0`` and the
    compactification, not on ``(P_t, P_r)``, and are resolvable only while ``e`` is still large.
    The lag is locked only if its joint fixed point with the clock rate was reached.
    """
    locks: dict = {}
    if est_bondi is not None and 'primary' in est_bondi:
        lag = est_bondi['lag_diagnostics']
        if lag['lag_source'] in ('cli_override', 'campaign'):
            locks['locked_bondi_lag_M'] = float(lag['lag_M'])
            locks['locked_bondi_lag_source'] = lag['lag_source']
        elif lag.get('lag_converged') and (lag.get('xcorr_peak') or 0.0) >= 0.95:
            locks['locked_bondi_lag_M'] = float(lag['lag_M'])
            locks['locked_bondi_lag_source'] = lag['lag_source']
    anchor = (est_bondi or {}).get('omega_r_anchor') or est_traj.get('omega_r_anchor')
    if anchor is not None:
        locks['locked_omega_r_scale'] = float(anchor['scale'])
        locks['locked_omega_r_source'] = anchor['source']
    return locks


def cmd_init(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    campaign = _load_campaign(args.campaign)
    # Bondi news is the default control observable. It is written into the manifest so that a running
    # campaign never changes observable; manifests without the key predate this and used the trajectory.
    campaign.setdefault('observable', 'bondi-news')
    base_cfg = _resolve_base_cfg(campaign, args.campaign)
    target_masses = campaign.get('target_masses')
    frame = extract_binary_momentum_frame(base_cfg, target_masses=target_masses)

    manifest = {
        'campaign_file': str(args.campaign.resolve()),
        'campaign': campaign,
        'base_configuration': base_cfg,
        'frame': frame,
        'trials': {},
        'accepted_trial_id': None,
        'baseline_charges': None,
        'last_proposal': None,
        'controller_initialized': False,
    }
    (work_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (work_dir / 'base_configuration.json').write_text(json.dumps(base_cfg, indent=2) + '\n')
    print(f'[init] initialized {work_dir} (P_t={frame["P_t"]:.6f}, P_r={frame["P_r"]:.6f}, M={frame["M"]:.6f}, mu={frame["mu"]:.6f})')
    return 0


def cmd_analyze_trial(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.resolve()
    manifest_path = work_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    campaign = manifest['campaign']
    target_masses = campaign.get('target_masses')

    trial_dir = args.trial_dir.resolve()
    cfg_path = args.configuration.resolve() if args.configuration else (trial_dir / 'configuration.json')
    cfg = json.loads(cfg_path.read_text())
    frame = extract_binary_momentum_frame(cfg, target_masses=target_masses)

    diag = load_diag_csv(trial_dir / 'diag.csv')
    traj = load_trajectory_csv(trial_dir / 'traj.csv', diag=diag)
    ah = load_ah_csv(trial_dir / 'ah.csv') if (trial_dir / 'ah.csv').is_file() else None
    akv = load_ah_akv_csv(trial_dir / 'ah_akv.csv') if (trial_dir / 'ah_akv.csv').is_file() else None
    bondi = load_bondi_news(args.bondi_dir) if args.bondi_dir is not None else None

    gates = evaluate_evolution_gates(
        diag, traj, ah_tables=ah, ah_akv_tables=akv,
        baseline_charges=manifest.get('baseline_charges'),
        min_alpha_floor=float(campaign.get('min_alpha_floor', 1.0e-4)),
        max_H_out=float(campaign.get('max_H_out', 0.2)),
        max_charge_drift=float(campaign.get('max_charge_drift', 5.0e-3)),
        require_akv=bool(args.require_akv),
    )

    obs = str(args.observable or campaign.get('observable', 'trajectory'))
    if obs == 'bondi-news' and bondi is None:
        raise ValueError('--observable bondi-news requires --bondi-dir')

    # Nuisance parameters frozen by earlier trials of this campaign; an explicit CLI lag wins.
    ctrl = (
        OrbitEccentricityController.from_dict(json.loads(_state_path(work_dir).read_text()))
        if manifest['controller_initialized'] else None
    )
    locks = dict(ctrl.estimator_locks) if ctrl is not None else {}
    if args.bondi_lag_M is not None:
        lag_M, lag_source = float(args.bondi_lag_M), 'cli_override'
    elif locks.get('locked_bondi_lag_M') is not None:
        lag_M, lag_source = float(locks['locked_bondi_lag_M']), 'locked'
    elif campaign.get('bondi_lag_M') is not None:
        lag_M, lag_source = float(campaign['bondi_lag_M']), 'campaign'
    else:
        lag_M, lag_source = None, 'user_override'
    anchor_mode = str(args.omega_r_anchor or campaign.get('omega_r_anchor', 'auto'))
    anchor_kw = {
        'omega_r_anchor': anchor_mode,
        'omega_r_anchor_scale': locks.get('locked_omega_r_scale') if anchor_mode == 'auto' else None,
        'omega_r_anchor_rel_sigma': float(campaign.get('omega_r_anchor_rel_sigma', 0.01)),
    }

    est_traj = estimate_eccentricity_ensemble(
        traj,
        M=frame['M'],
        eta=frame['eta'],
        spins=frame['chi_ref_lab'],
        masses=frame['masses_ref'],
        t_min=args.t_min,
        t_max=args.t_max,
        t_prefix_end=args.prefix_t_end,
        trim_right_M=float(campaign.get('trim_right_M', 60.0)),
        bondi_data=bondi,
        resolution_error_floor=float(campaign.get('resolution_error_floor', 0.0)),
        **anchor_kw,
    )
    est_bondi = None
    if bondi is not None:
        est_bondi = estimate_bondi_news_eccentricity(
            bondi,
            traj=traj,
            M=frame['M'],
            eta=frame['eta'],
            t_prefix_end=args.prefix_t_end,
            trim_right_M=float(campaign.get('trim_right_M', 60.0)),
            resolution_error_floor=float(campaign.get('resolution_error_floor', 0.0)),
            lag_M=lag_M,
            lag_source=lag_source,
            masses=frame['masses_ref'],
            spins=frame['chi_ref_triad'],
            **anchor_kw,
        )
    est = est_bondi if obs == 'bondi-news' else est_traj

    obs_comparison = None
    if est_bondi is not None and 'primary' in est_traj and 'primary' in est_bondi:
        pt_p = est_traj['primary']
        pb_p = est_bondi['primary']
        prior_cmp = compute_analytic_response_jacobian(
            str(campaign.get('prior', 'adm-3p5pn')),
            frame,
            omega_star=pt_p['omega_scale'],
            omega_r_star=pt_p['omega_r_scale'],
            omega_mode=str(campaign.get('omega_mode', 'hamiltonian')),
            omega_measured=pt_p['omega_r'],
        )
        J_cmp = np.asarray(prior_cmp['J0'], dtype=np.float64)
        p_star_cmp = float(prior_cmp['P_star'])
        damp_cmp = float(campaign.get('initial_damping', 0.85))
        dx_t = np.linalg.solve(J_cmp, -np.asarray(pt_p['residual_vec'], dtype=np.float64)) * damp_cmp
        # Refit Bondi residual on trajectory scale for apples-to-apples shadow step comparison.
        b_res_scaled = np.array([
            -pb_p['C_s'] / (2.0 * pt_p['omega_scale'] * pt_p['omega_r_scale']),
            -pb_p['C_c'] / (2.0 * pt_p['omega_scale'] * pt_p['omega_r_scale']),
        ], dtype=np.float64)
        dx_b = np.linalg.solve(J_cmp, -b_res_scaled) * damp_cmp
        obs_comparison = {
            'trajectory': {
                'e_omega': pt_p['e_omega'],
                'sigma_eff': est_traj['uncertainty']['sigma_eff'],
                'omega_r': pt_p['omega_r'],
                'omega_dot': pt_p['omega_dot'],
                'phi_ref': pt_p['phi_ref'],
                'res_over_amp': pt_p['res_over_amp'],
                'cavity_to_orbital_rms': est_traj['preprocessing']['cavity_to_orbital_rms'],
                'shadow_dP_t': float(dx_t[0] * p_star_cmp),
                'shadow_dP_r': float(dx_t[1] * p_star_cmp),
            },
            'bondi_news': {
                'e_omega': pb_p['e_omega'],
                'sigma_eff': est_bondi['uncertainty']['sigma_eff'],
                'omega_r': pb_p['omega_r'],
                'omega_dot': pb_p['omega_dot'],
                'phi_ref': pb_p['phi_ref'],
                'res_over_amp': pb_p['res_over_amp'],
                'cavity_to_orbital_rms': est_bondi['preprocessing']['cavity_to_orbital_rms'],
                'lag_M': est_bondi['lag_diagnostics']['lag_M'],
                'lag_source': est_bondi['lag_diagnostics'].get('lag_source'),
                'lag_measured_M': est_bondi['lag_diagnostics'].get('lag_measured_M'),
                'omega_r_anchor_source': (est_bondi.get('omega_r_anchor') or {}).get('source'),
                'omega_r_anchor_scale': (est_bondi.get('omega_r_anchor') or {}).get('scale'),
                'clock_rate': est_bondi['lag_diagnostics'].get('clock_rate'),
                'clock_source': est_bondi['lag_diagnostics'].get('clock_source'),
                'dc_offset_rel': est_bondi['lag_diagnostics'].get('dc_offset_rel'),
                'xcorr_peak': est_bondi['lag_diagnostics']['xcorr_peak'],
                'shaikh_e_gw_news': est_bondi.get('shaikh_e_gw_news'),
                'shadow_dP_t': float(dx_b[0] * p_star_cmp),
                'shadow_dP_r': float(dx_b[1] * p_star_cmp),
            },
        }

    trial_id = args.trial_id
    report = {
        'trial_id': trial_id,
        'trial_dir': str(trial_dir),
        'configuration_path': str(cfg_path),
        'observable': obs,
        'bondi_dir': str(args.bondi_dir.resolve()) if args.bondi_dir is not None else None,
        'frame': frame,
        'gates': gates,
        'eccentricity': est_traj,
        'bondi_eccentricity': est_bondi,
        'active_eccentricity': est,
        'observable_comparison': obs_comparison,
    }
    report_path = trial_dir / 'eccentricity_report.json'
    report_path.write_text(json.dumps(report, indent=2, default=_json_default) + '\n')

    manifest['trials'][trial_id] = {
        'trial_dir': str(trial_dir),
        'configuration_path': str(cfg_path),
        'bondi_dir': str(args.bondi_dir.resolve()) if args.bondi_dir is not None else None,
        'report_path': str(report_path),
        'observable': obs,
        'P_t': frame['P_t'],
        'P_r': frame['P_r'],
        'gates_passed': gates['passed'],
        'terminal_status': gates['terminal_status'],
        'ecc_status': est['status'],
        'e_omega': est['primary']['e_omega'] if 'primary' in est else None,
        'sigma_eff': est.get('uncertainty', {}).get('sigma_eff'),
        'e_omega_trajectory': est_traj['primary']['e_omega'] if 'primary' in est_traj else None,
        'e_omega_bondi': est_bondi['primary']['e_omega'] if (est_bondi is not None and 'primary' in est_bondi) else None,
    }

    if not gates['passed']:
        manifest_path.write_text(json.dumps(manifest, indent=2, default=_json_default) + '\n')
        print(f'[analyze-trial] {trial_id}: GATES FAILED ({gates["terminal_status"]}): {gates["reasons"]}')
        return 2

    if est['status'] not in ('ok', 'measurement_floor'):
        manifest_path.write_text(json.dumps(manifest, indent=2, default=_json_default) + '\n')
        print(f'[analyze-trial] {trial_id}: estimator status={est["status"]} ({est.get("reason", est.get("flags"))})')
        return 0

    prim = est['primary']
    sigma_eff = float(est['uncertainty']['sigma_eff'])
    if not manifest['controller_initialized']:
        prior_res = compute_analytic_response_jacobian(
            str(campaign.get('prior', 'adm-3p5pn')),
            frame,
            omega_star=prim['omega_scale'],
            omega_r_star=prim['omega_r_scale'],
            omega_mode=str(campaign.get('omega_mode', 'hamiltonian')),
            omega_measured=prim['omega_r'],
        )
        ctrl = OrbitEccentricityController(
            P_t=frame['P_t'],
            P_r=frame['P_r'],
            P_star=prior_res['P_star'],
            omega_star=prior_res['Omega_star'],
            omega_r_star=prior_res['omega_r_star'],
            jacobian=prior_res['J0'],
            residual=prim['residual_vec'],
            e_est=prim['e_omega'],
            sigma_eff=sigma_eff,
            target_eccentricity=float(campaign.get('target_eccentricity', 1.0e-3)),
            mode=str(campaign.get('mode', 'analytic-broyden')),
            prior_info=prior_res,
            basis_spec=est['basis_spec'],
            initial_damping=float(campaign.get('initial_damping', 0.85)),
            max_accepted=int(campaign.get('max_accepted', 4)),
            max_trials=int(campaign.get('max_trials', 7)),
            estimator_locks=_measure_estimator_locks(est_traj, est_bondi),
        )
        manifest['controller_initialized'] = True
        manifest['estimator_locks'] = ctrl.estimator_locks
        manifest['accepted_trial_id'] = trial_id
        if gates.get('initial_charges') and gates['initial_charges'].get('passed'):
            manifest['baseline_charges'] = gates['initial_charges']
        _state_path(work_dir).write_text(json.dumps(ctrl.to_dict(), indent=2, default=_json_default) + '\n')
        manifest_path.write_text(json.dumps(manifest, indent=2, default=_json_default) + '\n')
        print(f'[analyze-trial] {trial_id}: initialized controller (e={prim["e_omega"]:.5f}, sigma_eff={sigma_eff:.2e}, status={ctrl.terminal_status})')
        return 0

    # Existing controller: enforce fixed-basis secant against previous accepted trial!
    prev_id = manifest['accepted_trial_id']
    prev_entry = manifest['trials'][prev_id]
    prev_dir = Path(prev_entry['trial_dir'])
    prev_diag = load_diag_csv(prev_dir / 'diag.csv')
    prev_traj = load_trajectory_csv(prev_dir / 'traj.csv', diag=prev_diag)
    prev_cfg = json.loads(Path(prev_entry['configuration_path']).read_text())
    prev_frame = extract_binary_momentum_frame(prev_cfg, target_masses=target_masses)
    trim_r = float(campaign.get('trim_right_M', 60.0))

    if obs == 'bondi-news':
        prev_bondi_path = prev_entry.get('bondi_dir')
        if not prev_bondi_path:
            raise ValueError(f'previous accepted trial {prev_id} has no recorded bondi_dir for fixed-basis refit')
        prev_bondi = load_bondi_news(Path(prev_bondi_path))
        common_u_end = min(float(prev_bondi['u_B'][-1]), float(bondi['u_B'][-1]))
        if args.prefix_t_end is not None:
            common_u_end = min(common_u_end, float(args.prefix_t_end))
        common_spec = dict(est['basis_spec'])
        c_clk = float(common_spec.get('bondi_clock_rate', 1.0))
        lag_c = float(common_spec['bondi_lag_M'])
        common_spec['u_prefix_end'] = common_u_end
        common_spec['t_prefix_end'] = common_u_end / c_clk
        common_spec['t_max'] = min(float(common_spec['t_max']), common_u_end / c_clk - trim_r - lag_c)
        common_spec['omega_scale'] = float(ctrl.omega_star)
        common_spec['omega_r_scale'] = float(ctrl.omega_r_star)
        prev_refit = estimate_bondi_news_eccentricity(
            prev_bondi, prev_traj, M=prev_frame['M'], eta=prev_frame['eta'],
            t_prefix_end=common_u_end, basis_spec=common_spec,
        )
        curr_refit = estimate_bondi_news_eccentricity(
            bondi, traj, M=frame['M'], eta=frame['eta'],
            t_prefix_end=common_u_end, basis_spec=common_spec,
        )
    else:
        # Common basis: overlapping prefix, frozen omega_scale/omega_r_scale from controller!
        # omega_r stays free in these two refits: the secant (hence J) of the validated trajectory
        # pipeline is left as is, and only the re-anchored residual below uses the anchored fit.
        common_t_end = min(float(prev_traj['t'][-1]), float(traj['t'][-1]))
        if args.prefix_t_end is not None:
            common_t_end = min(common_t_end, float(args.prefix_t_end))
        common_spec = dict(est['basis_spec'])
        common_spec['t_prefix_end'] = common_t_end
        common_spec['t_max'] = min(float(common_spec['t_max']), common_t_end - trim_r)
        common_spec['omega_scale'] = float(ctrl.omega_star)
        common_spec['omega_r_scale'] = float(ctrl.omega_r_star)

        prev_refit = estimate_eccentricity_ensemble(
            prev_traj, M=prev_frame['M'], eta=prev_frame['eta'],
            spins=prev_frame['chi_ref_lab'], masses=prev_frame['masses_ref'],
            t_prefix_end=common_t_end, basis_spec=common_spec,
        )
        curr_refit = estimate_eccentricity_ensemble(
            traj, M=frame['M'], eta=frame['eta'],
            spins=frame['chi_ref_lab'], masses=frame['masses_ref'],
            t_prefix_end=common_t_end, basis_spec=common_spec,
        )
    last_prop = manifest.get('last_proposal') or {}
    df_pred = last_prop.get('df_predicted') if last_prop.get('trial_id') == trial_id else None
    ev = ctrl.update_from_trial(
        trial_id=trial_id,
        P_t=frame['P_t'],
        P_r=frame['P_r'],
        e_est=prim['e_omega'],
        sigma_eff=sigma_eff,
        f_prev_common=prev_refit['primary']['residual_vec'],
        f_curr_common=curr_refit['primary']['residual_vec'],
        basis_spec_prev=common_spec,
        basis_spec_curr=common_spec,
        df_predicted=df_pred,
        res_over_amp=prim['res_over_amp'],
        # Full-window residual that drives the next step. For the trajectory this is the anchored
        # refit: its free-omega_r primary sets e_est but carries the t_ref lever-arm rotation.
        f_curr_primary=(est.get('control_fit') or prim)['residual_vec'],
        basis_spec_primary=est.get('control_basis_spec') or est['basis_spec'],
        t_min_used=float(common_spec['t_min']),
        T_r_used=2.0 * np.pi / float(prim['omega_r']),
    )
    if ev['accepted']:
        manifest['accepted_trial_id'] = trial_id
        # Fill locks that no earlier trial could provide; an explicit lag replaces the locked one.
        new_locks = _measure_estimator_locks(est_traj, est_bondi)
        if lag_source == 'cli_override':
            ctrl.estimator_locks.update({k: v for k, v in new_locks.items() if 'lag' in k})
        ctrl.estimator_locks = {**new_locks, **ctrl.estimator_locks}
        manifest['estimator_locks'] = ctrl.estimator_locks
    manifest['trials'][trial_id]['update_event'] = ev
    _state_path(work_dir).write_text(json.dumps(ctrl.to_dict(), indent=2, default=_json_default) + '\n')
    manifest_path.write_text(json.dumps(manifest, indent=2, default=_json_default) + '\n')
    print(json.dumps(ev, indent=2, default=_json_default))
    return 0


def cmd_propose(args: argparse.Namespace) -> int:
    work_dir = args.work_dir.resolve()
    manifest = json.loads((work_dir / 'manifest.json').read_text())
    campaign = manifest['campaign']
    target_masses = campaign.get('target_masses')
    ctrl = OrbitEccentricityController.from_dict(json.loads(_state_path(work_dir).read_text()))

    if args.override_report is not None:
        # Bootstrap a proposal from an external validated report (e.g., MID baseline -> G10 Iter 1).
        rep = json.loads(args.override_report.read_text())
        prim = rep['eccentricity']['primary']
        base_cfg = manifest['base_configuration']
        frame = extract_binary_momentum_frame(base_cfg, target_masses=target_masses)
        prior_res = compute_analytic_response_jacobian(
            str(campaign.get('prior', 'adm-3p5pn')), frame,
            omega_star=prim['omega_scale'], omega_r_star=prim['omega_r_scale'],
            omega_mode=str(campaign.get('omega_mode', 'hamiltonian')),
            omega_measured=prim['omega_r'],
        )
        J0 = np.asarray(prior_res['J0'], dtype=np.float64)
        f0 = np.asarray(prim['residual_vec'], dtype=np.float64)
        damp = float(args.damping if args.damping is not None else campaign.get('initial_damping', 0.85))
        step_x = np.linalg.solve(J0, -f0) * damp
        p_star = float(prior_res['P_star'])
        pt_new = frame['P_t'] + float(step_x[0]) * p_star
        pr_new = frame['P_r'] + float(step_x[1]) * p_star
        prop = {
            'status': 'ok',
            'P_t': pt_new, 'P_r': pr_new,
            'dP_t': float(step_x[0]) * p_star, 'dP_r': float(step_x[1]) * p_star,
            'df_predicted': (J0 @ step_x).tolist(),
            'damping': damp,
            'source_report': str(args.override_report),
            'prior': prior_res,
            'recommended_t_end': recommended_pilot_end_time(
                prim['e_omega'], float(prim['t_min']), 2.0 * np.pi / float(prim['omega_r']),
            ),
        }
    else:
        prop = ctrl.propose(damping=args.damping)
        if prop['status'] != 'ok':
            print(json.dumps(prop, indent=2))
            return 2

    trial_id = args.trial_id
    tdir = work_dir / trial_id
    tdir.mkdir(parents=True, exist_ok=True)
    prev_cfg_path = (
        Path(manifest['trials'][manifest['accepted_trial_id']]['configuration_path'])
        if manifest.get('accepted_trial_id') in manifest.get('trials', {})
        else (work_dir / 'base_configuration.json')
    )
    next_cfg = apply_orbital_momenta(
        json.loads(prev_cfg_path.read_text()), prop['P_t'], prop['P_r'], target_masses=target_masses,
    )
    cfg_out = tdir / 'configuration.json'
    cfg_out.write_text(json.dumps(next_cfg, indent=2) + '\n')
    prop_out = dict(prop, trial_id=trial_id, configuration_path=str(cfg_out))
    (tdir / 'proposal.json').write_text(json.dumps(prop_out, indent=2, default=_json_default) + '\n')
    manifest['last_proposal'] = prop_out
    (work_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=_json_default) + '\n')
    print(json.dumps(prop_out, indent=2, default=_json_default))
    return 0


def cmd_prepare_id(args: argparse.Namespace) -> int:
    trial_dir = args.trial_dir.resolve()
    cfg_path = trial_dir / 'configuration.json'
    solve_dir = trial_dir / 'id_solve'
    run_bin = ROOT / 'validation' / 'hyperboloidal' / 'run_binary.py'
    exp_bin = ROOT / 'validation' / 'hyperboloidal' / 'export_bbhk_initial_data.py'

    if args.existing_archive is not None:
        archive_path = args.existing_archive.resolve()
        if not archive_path.is_file():
            raise FileNotFoundError(f'missing --existing-archive: {archive_path}')
        rep_path = archive_path.parent / 'report.json'
        rep = json.loads(rep_path.read_text()) if rep_path.is_file() else {'status': 'converged', 'physical_residuals': None}
        if rep.get('status') not in (None, 'converged'):
            raise RuntimeError(f'existing archive report status={rep.get("status")} is not converged')
        print(f'[prepare-id] reusing existing converged archive: {archive_path}', flush=True)
    else:
        if not (solve_dir / 'solution.npz').is_file():
            cmd = [
                sys.executable, str(run_bin),
                '--configuration', str(cfg_path),
                '--output', str(solve_dir),
                '--library', str(args.krylov_library),
                '--stopping', 'physical',
                '--tolerance', str(args.tolerance),
                '--max-newton', str(args.max_newton),
                '--walltime', str(args.walltime),
            ]
            if args.initial_archive is not None:
                cmd.extend(['--initial-archive', str(args.initial_archive), '--parameter-warm-start'])
            print('[prepare-id] running:', ' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        archive_path = solve_dir / 'solution.npz'
        rep = json.loads((solve_dir / 'report.json').read_text())
        if rep.get('status') != 'converged':
            raise RuntimeError(f'CTT solve did not converge: status={rep.get("status")} failure={rep.get("failure")}')

    # Measure and record hyperboloidal interior shear diagnostic S_nn (diagnostic only).
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    sampler = BinaryCTTSampler.from_archive(archive_path)
    shear = measure_interior_shear_diagnostic(sampler)
    (trial_dir / 'interior_shear.json').write_text(json.dumps(shear, indent=2) + '\n')
    print(f"[prepare-id] S_nn_mean={shear['S_nn_mean']:+.3e}, S_nn_rms={shear['S_nn_rms']:.3e}", flush=True)

    if args.coords_in is not None and args.fields_out is not None:
        cmd_exp = [
            sys.executable, str(exp_bin),
            '--archive', str(archive_path),
            '--coords-in', str(args.coords_in),
            '--fields-out', str(args.fields_out),
            '--gauge', str(args.gauge),
        ]
        print('[prepare-id] exporting:', ' '.join(cmd_exp), flush=True)
        subprocess.run(cmd_exp, check=True)
        receipt = {
            'archive': str(archive_path),
            'archive_sha256': _sha256(archive_path),
            'coords_in': str(args.coords_in),
            'fields_out': str(args.fields_out),
            'physical_residuals': rep.get('physical_residuals'),
            'interior_shear': shear,
        }
        (trial_dir / 'export_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return 0


def cmd_submit_slurm(args: argparse.Namespace) -> int:
    template = ROOT / 'validation' / 'hyperboloidal' / 'hpc' / 'della_ecc_evolve_leg.slurm'
    trial_dir = args.trial_dir.resolve()
    work_dir = args.work_dir.resolve()
    manifest = json.loads((work_dir / 'manifest.json').read_text())
    campaign = manifest['campaign']
    cmd = [
        'sbatch',
        f'--job-name={args.job_name}',
        f'--export=ALL,RUN_DIR={trial_dir},FIELDS_FILE={args.fields_file},T_END={args.t_end},'
        f'BIN={campaign["bbhk_executable"]},MIN_ALPHA_FLOOR={campaign.get("min_alpha_floor", 1.0e-4)},'
        f'MAX_LEGS={args.max_legs},SCRIPT_PATH={template}',
        str(template),
    ]
    if args.dry_run:
        print(' '.join(cmd))
        return 0
    out = subprocess.check_output(cmd, text=True).strip()
    print(out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_init = sub.add_parser('init')
    p_init.add_argument('--campaign', type=Path, required=True)
    p_init.add_argument('--work-dir', type=Path, required=True)
    p_init.set_defaults(func=cmd_init)

    p_an = sub.add_parser('analyze-trial')
    p_an.add_argument('--work-dir', type=Path, required=True)
    p_an.add_argument('--trial-id', type=str, required=True)
    p_an.add_argument('--trial-dir', type=Path, required=True)
    p_an.add_argument('--configuration', type=Path, default=None)
    p_an.add_argument('--bondi-dir', type=Path, default=None)
    p_an.add_argument('--t-min', type=float, default=None)
    p_an.add_argument('--t-max', type=float, default=None)
    p_an.add_argument('--prefix-t-end', type=float, default=None)
    p_an.add_argument('--observable', choices=('bondi-news', 'trajectory'), default=None,
                      help="Control observable (default: the campaign's, which init sets to bondi-news)")
    p_an.add_argument('--bondi-lag-M', type=float, default=None,
                      help='Override the retarded lag u_B - t_orb in M (replaces the lag locked on the first trial)')
    p_an.add_argument('--omega-r-anchor', choices=OMEGA_R_ANCHOR_MODES, default=None,
                      help="Radial-frequency anchor (default: campaign 'omega_r_anchor' or auto)")
    p_an.add_argument('--require-akv', action='store_true')
    p_an.set_defaults(func=cmd_analyze_trial)

    p_pr = sub.add_parser('propose')
    p_pr.add_argument('--work-dir', type=Path, required=True)
    p_pr.add_argument('--trial-id', type=str, required=True)
    p_pr.add_argument('--damping', type=float, default=None)
    p_pr.add_argument('--override-report', type=Path, default=None)
    p_pr.set_defaults(func=cmd_propose)

    p_id = sub.add_parser('prepare-id')
    p_id.add_argument('--trial-dir', type=Path, required=True)
    p_id.add_argument('--krylov-library', type=Path, required=True)
    p_id.add_argument('--initial-archive', type=Path, default=None)
    p_id.add_argument('--existing-archive', type=Path, default=None, help='Reuse an already-converged solution.npz without re-running Newton')
    p_id.add_argument('--coords-in', type=Path, default=None)
    p_id.add_argument('--fields-out', type=Path, default=None)
    p_id.add_argument('--gauge', type=str, default='precollapsed-core')
    p_id.add_argument('--tolerance', type=float, default=1.0e-7)
    p_id.add_argument('--max-newton', type=int, default=20)
    p_id.add_argument('--walltime', type=float, default=900.0)
    p_id.set_defaults(func=cmd_prepare_id)

    p_sb = sub.add_parser('submit-slurm')
    p_sb.add_argument('--work-dir', type=Path, required=True)
    p_sb.add_argument('--trial-dir', type=Path, required=True)
    p_sb.add_argument('--fields-file', type=Path, required=True)
    p_sb.add_argument('--job-name', type=str, required=True)
    p_sb.add_argument('--t-end', type=float, default=800.0)
    p_sb.add_argument('--max-legs', type=int, default=16)
    p_sb.add_argument('--dry-run', action='store_true')
    p_sb.set_defaults(func=cmd_submit_slurm)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
