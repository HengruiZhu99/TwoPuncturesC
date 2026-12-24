#!/usr/bin/env python3
"""Offline replay of the SXS:BBH:0305 (D0 = 11.5 M) trajectory vs. Bondi-news campaigns.

Drives ``control_binary_orbit.py`` through ``init`` / ``analyze-trial`` / ``propose`` on cached
evolution output in a temporary workspace. The cached dataset is only read (inputs are symlinked,
because ``analyze-trial`` writes its report next to them), and nothing is submitted anywhere.

    python validation/hyperboloidal/replay_sxs0305_head2head.py --data-root .../sxs0305_head2head
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / 'validation' / 'hyperboloidal' / 'control_binary_orbit.py'

# Campaign end point reached independently by the trajectory pipeline.
P_CONVERGED = np.array([0.08705856422974462, -4.1428652868330117e-4])

# trial name -> directory; both campaigns share iter0, whose news was only cached under traj/.
RUNS = {
    'iter0': 'traj/trial_000_iter0',
    'bondi_iter1': 'bondi/trial_001_iter1',
    'bondi_iter2': 'bondi/trial_002_iter2',
    'traj_iter1': 'traj/trial_001_iter1',
    'traj_iter2': 'traj/trial_002_iter2',
}
INPUTS = ('traj.csv', 'diag.csv', 'ah.csv', 'ah_akv.csv', 'configuration.json')


def _cli(*args: str) -> str:
    out = subprocess.run([sys.executable, '-W', 'ignore', str(CLI), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'{args[0]} failed (rc={out.returncode}):\n{out.stdout}\n{out.stderr}')
    return out.stdout


def replay(data_root: Path, tmp: Path, name: str, observable: str, trials: list[str]) -> list[dict]:
    """Analyze ``trials`` in order as one campaign, recording the proposal after each."""
    src = json.loads((data_root / 'traj' / 'manifest.json').read_text())
    tmp = tmp / name
    tmp.mkdir()
    base = tmp / 'base.json'
    base.write_text(json.dumps(src['base_configuration']))
    campaign = tmp / 'campaign.json'
    campaign.write_text(json.dumps({**src['campaign'], 'base_id_configuration': str(base), 'observable': observable}))
    work = tmp / 'work'
    _cli('init', '--campaign', str(campaign), '--work-dir', str(work))
    rows = []
    for k, trial in enumerate(trials):
        cached, local = data_root / RUNS[trial], tmp / trial
        local.mkdir()
        for f in INPUTS:
            if (cached / f).is_file():
                (local / f).symlink_to(cached / f)
        _cli('analyze-trial', '--work-dir', str(work), '--trial-id', trial, '--trial-dir', str(local),
             '--bondi-dir', str(cached / 'bondi'), '--require-akv', '--observable', observable)
        rep = json.loads((local / 'eccentricity_report.json').read_text())
        state = json.loads((work / 'controller_state.json').read_text())
        # A distinct trial id keeps this proposal from being mistaken for the cached next trial.
        prop = json.loads(_cli('propose', '--work-dir', str(work), '--trial-id', f'proposal_{k + 1}'))
        est = rep['active_eccentricity']
        ev = state['history'][-1] if k > 0 else {}
        rows.append({
            'trial': trial,
            'P': np.array([rep['frame']['P_t'], rep['frame']['P_r']]),
            'e': est['primary']['e_omega'],
            'sigma': est['uncertainty']['sigma_eff'],
            'omega_r': est['primary']['omega_r'],
            'phi_deg': math.degrees(est['primary']['phi_ref']),
            'cav': est['preprocessing']['cavity_to_orbital_rms'],
            'omega_r_traj': rep['eccentricity']['primary']['omega_r'],
            'cav_traj': rep['eccentricity']['preprocessing']['cavity_to_orbital_rms'],
            'lag': rep['bondi_eccentricity']['lag_diagnostics'],
            'accepted': ev.get('accepted', True),
            'event': ev,
            'status': state['terminal_status'],
            'J': np.array(state['broyden']['jacobian']),
            'J0': np.array(state['prior_info']['J0']),
            'f': np.array(state['broyden']['residual']),
            'locks': state['estimator_locks'],
            'base': np.array(state['broyden']['parameters']) * state['P_star'],
            'prop': prop,
        })
    return rows


def report(title: str, rows: list[dict]) -> None:
    print(f'\n## {title}')
    print('| trial | e | sigma_eff | omega_r | (traj) | phi_ref | cav/orb | (traj) | lag used/meas | verdict |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        lag = r['lag']
        meas = lag['lag_measured_M']
        print(f"| {r['trial']} | {r['e']:.3e} | {r['sigma']:.1e} | {r['omega_r']:.5f} | {r['omega_r_traj']:.5f} "
              f"| {r['phi_deg']:+.1f} | {r['cav']:.3f} | {r['cav_traj']:.3f} "
              f"| {lag['lag_M']:.1f}/{'-' if meas is None else f'{meas:.1f}'} "
              f"| {'accepted' if r['accepted'] else 'rejected'}, {r['status']} |")
    print('\n| after | from (P_t, P_r) | dP_t | dP_r | proposal (P_t, P_r) | needed (dP_t, dP_r) | Jacobian | guard angle |')
    print('|---|---|---|---|---|---|---|---|')
    for r in rows:
        p, need = r['prop'], P_CONVERGED - r['base']
        ang = p['directional_guard']['angle_deg']
        print(f"| {r['trial']} | ({r['base'][0]:.6f}, {r['base'][1]:.3e}) | {p['dP_t']:+.3e} | {p['dP_r']:+.3e} "
              f"| ({p['P_t']:.6f}, {p['P_r']:.3e}) | ({need[0]:+.2e}, {need[1]:+.2e}) "
              f"| {p['jacobian_source']} | {ang:.1f} |")


def check(rows: dict[str, list[dict]]) -> list[tuple[str, bool]]:
    b, t, s = rows['bondi'], rows['traj'], rows['bondi_on_traj']
    b0, b1 = b[0], b[1]
    low = s[2]
    hist = {'iter1': (0.08715173382569219, -4.743219078988929e-4), 'iter2': tuple(P_CONVERGED)}

    def closer(r: dict) -> bool:
        new = np.array([r['prop']['P_t'], r['prop']['P_r']])
        return bool(np.all(np.abs(new - P_CONVERGED) < np.abs(r['base'] - P_CONVERGED)))

    return [
        ('Bondi iter0 omega_r within 0.5% of trajectory', abs(b0['omega_r'] / b0['omega_r_traj'] - 1.0) < 5.0e-3),
        ('Bondi iter0 phi_ref in (-90, 0) deg', -90.0 < b0['phi_deg'] < 0.0),
        ('Bondi iter0 step has dP_r > 0 and approaches the converged point', b0['prop']['dP_r'] > 0.0 and closer(b0)),
        ('Bondi iter1 re-anchored to the full window', b1['event']['anchor_source'] == 'full_window_primary'),
        ('Bondi iter1 step has dP_r > 0 and approaches the converged point', b1['prop']['dP_r'] > 0.0 and closer(b1)),
        ('Bondi lag frozen after iter0', len({r['lag']['lag_M'] for r in b + s}) == 1),
        ('Low-e floor: e < 1e-3 on traj_iter2', low['e'] < 1.0e-3),
        ('Low-e floor: cavity ratio at least 3x below trajectory', low['cav'] * 3.0 < low['cav_traj']),
        ('Trajectory e unchanged', np.allclose([r['e'] for r in t], [1.2775684e-2, 4.3888202e-3, 9.0108250e-4], rtol=1.0e-4)),
        ('Trajectory iter0 step identical', np.allclose([t[0]['prop']['P_t'], t[0]['prop']['P_r']], hist['iter1'], rtol=1.0e-6)),
        ('Trajectory iter1 step within 3e-5 of history',
         max(abs(t[1]['prop']['P_t'] - hist['iter2'][0]), abs(t[1]['prop']['P_r'] - hist['iter2'][1])) < 3.0e-5),
        ('Trajectory terminates at the target', t[2]['status'] in ('converged', 'measurement_floor')),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', type=Path, required=True, help='Directory holding bondi/ and traj/ campaigns')
    args = ap.parse_args()
    root = args.data_root.resolve()
    with tempfile.TemporaryDirectory() as td:
        rows = {
            'bondi': replay(root, Path(td), 'bondi', 'bondi-news', ['iter0', 'bondi_iter1', 'bondi_iter2']),
            'bondi_on_traj': replay(root, Path(td), 'bondi_on_traj', 'bondi-news', ['iter0', 'traj_iter1', 'traj_iter2']),
            'traj': replay(root, Path(td), 'traj', 'trajectory', ['iter0', 'traj_iter1', 'traj_iter2']),
        }
    report('Bondi-news controller on the Bondi campaign runs', rows['bondi'])
    report('Bondi-news controller on the trajectory campaign runs', rows['bondi_on_traj'])
    report('Trajectory controller on the trajectory campaign runs', rows['traj'])
    print(f"\nlocks: {rows['bondi'][0]['locks']}")
    for k, r in rows.items():
        print(f"J/J0 diagonal and relative off-diagonal after iter1 [{k}]:",
              np.round(r[1]['J'] / np.diag(r[1]['J0'])[None, :], 3).tolist())
    print()
    results = check(rows)
    for label, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
