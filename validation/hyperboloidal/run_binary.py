"""One recorded curved-CTT binary solve; never overwrites an earlier attempt."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import numpy as np

from hyperboloidal_binary_solver import build_binary_problem
from hyperboloidal_solver import PunctureKrylov, SolveFailure


def transfer_guess(problem, archive):
    """Interpolate modes and account for explicitly changed analytic splits.

    An analytic-split change preserves total phi/W at target nodes (up to
    angular projection); subsequent derivative accuracy still needs a solve
    and off-grid validation. It is not a claim of identical interpolants.
    """
    from scipy.interpolate import BarycentricInterpolator
    with np.load(archive, allow_pickle=False) as data:
        previous = build_binary_problem(json.loads(str(data['configuration'].item())))
        oldc, olds = data['core_coefficients'], data['shell_coefficients']
    if previous.free_data.background_vector != problem.free_data.background_vector:
        raise ValueError('changing the physical vector boundary data requires a fresh solve, not split continuation')
    # A continuation advertised as a representation/split control must not
    # silently change the physical CTT free data or orbital configuration.
    oldfree, newfree = previous.free_data, problem.free_data
    physical_changed = (oldfree.holes != newfree.holes or
        oldfree.orbital_source != newfree.orbital_source or
        not np.array_equal(oldfree.orbital_momenta, newfree.orbital_momenta) or
        oldfree.outer_window != newfree.outer_window or
        oldfree.companion_window != newfree.companion_window or
        getattr(oldfree, 'companion_profile', 'compact') != getattr(newfree, 'companion_profile', 'compact') or
        getattr(oldfree, 'boost_blend_radius', 0.0) != getattr(newfree, 'boost_blend_radius', 0.0) or
        getattr(oldfree, 'boost_blend_profile', None) != getattr(newfree, 'boost_blend_profile', None))
    if physical_changed:
        raise ValueError('changed physical binary free data require a fresh solve, not analytic-split continuation')
    if not np.array_equal(previous.exterior.radial_bounds, problem.exterior.radial_bounds):
        raise ValueError('modal continuation requires unchanged radial domain bounds')
    lam = previous.core.radial_stretch
    t = problem.core.t/previous.core.tmax
    source_s = t/(lam+(1-lam)*t)
    k = previous.core.polar_stretch
    source_z = np.arctanh(problem.core.eta*np.tanh(k))/k if k else problem.core.eta
    first = BarycentricInterpolator(previous.core.radial_coordinate, oldc, axis=0, wi=previous.core.tw)(source_s)
    second = BarycentricInterpolator(previous.core.polar_coordinate, first, axis=1, wi=previous.core.ew)(source_z)
    c = np.zeros(problem.core_shape); s = np.zeros(problem.shell_shape)
    for k, mode in enumerate(previous.core.modes):
        if mode in problem.core.modes:
            # Focus regularization changes only the basis, not the field.
            # Both coordinate maps give the same t,eta at these target nodes.
            new_index = problem.core.modes.index(mode)
            old_power = np.full(4, previous.core.focus_powers[k], dtype=int)
            new_power = np.full(4, problem.core.focus_powers[new_index], dtype=int)
            old_power[0] = getattr(previous.core, 'scalar_focus_powers', previous.core.focus_powers)[k]
            new_power[0] = getattr(problem.core, 'scalar_focus_powers', problem.core.focus_powers)[new_index]
            xi = (1+problem.core.t)/(1-problem.core.t)
            D = xi[:, None]**2-problem.core.eta[None, :]**2
            D_old = D/(1.+D) if getattr(previous.core, 'focus_denominator', 'raw') == 'rational' else D
            D_new = D/(1.+D) if getattr(problem.core, 'focus_denominator', 'raw') == 'rational' else D
            c[:, :, new_index] = second[:, :, k]*(D_new[..., None]**new_power)/(D_old[..., None]**old_power)
    for left, right in zip(previous.exterior.domains, problem.exterior.domains):
        weights = (-1.)**np.arange(len(previous.exterior.r[left])); weights[[0, -1]] *= .5
        source = olds[left]
        anchor = source[0]
        values = BarycentricInterpolator(previous.exterior.r[left], source-anchor, axis=0, wi=weights)(problem.exterior.r[right])+anchor
        for k, mode in enumerate(previous.exterior.modes):
            if mode in problem.exterior.modes:
                s[right, problem.exterior.modes.index(mode)] = values[:, k]
    def changed_splits(old, new):
        old_window = getattr(old, 'scalar_outer_window', None) or old.outer_window
        new_window = getattr(new, 'scalar_outer_window', None) or new.outer_window
        scalar_changed = old.scalar_seed != new.scalar_seed or tuple(old_window) != tuple(new_window)
        vector_changed = (tuple(getattr(old, 'log_window', (.005, .012))) !=
                          tuple(getattr(new, 'log_window', (.005, .012))) or
                          getattr(old, 'log_scale', .005) != getattr(new, 'log_scale', .005) or
                          getattr(old, 'log_profile', 'compact') != getattr(new, 'log_profile', 'compact') or
                          (tuple(old_window) != tuple(new_window) and
                           'global' in (getattr(old, 'log_profile', 'compact'),
                                        getattr(new, 'log_profile', 'compact'))))
        return scalar_changed, vector_changed
    scalar_changed, vector_changed = changed_splits(previous.core_free_data, problem.core_free_data)
    if scalar_changed or vector_changed:
        oldf = previous.core_free_data.sample(problem.core.xyz)
        delta = np.zeros((problem.core.npoints, 4))
        if scalar_changed:
            delta[:, 0] = oldf['phi0']-problem.cf['phi0']
        if vector_changed:
            delta[:, 1:] = oldf['W0']-problem.cf['W0']
        c += problem.core.fit_values(delta)
    scalar_changed, vector_changed = changed_splits(previous.free_data, problem.free_data)
    if scalar_changed or vector_changed:
        x = problem.exterior.xyz.reshape(-1, 3)
        oldf = previous.free_data.sample(x)
        delta = np.zeros((len(x), 4))
        if scalar_changed:
            delta[:, 0] = oldf['phi0']-problem.sf['phi0']
            delta[problem.outer_mask, 0] = 0  # the outer w chart is split-independent
        if vector_changed:
            delta[:, 1:] = oldf['W0']-problem.sf['W0']
        s += problem.exterior.project(delta.reshape(problem.exterior.nr, problem.exterior.na, 4))
    return problem.pack(c, s)


def parameter_guess(problem, archive, configuration):
    """Reuse regular correction coefficients for an explicit free-data trial.

    Only seed_parameters may differ. This is a numerical warm start for a new
    elliptic solve, not a claim to preserve physical fields when masses/spins
    change. In particular, the new analytic puncture terms are retained.
    """
    with np.load(archive, allow_pickle=False) as data:
        old_config = json.loads(str(data['configuration'].item()))
        c, s = np.array(data['core_coefficients']), np.array(data['shell_coefficients'])
    new_config = json.loads(json.dumps(configuration))
    new_config['shell'] = dict(new_config.get('shell', {}),
                              radial_bounds=problem.exterior.radial_bounds.tolist())
    for cfg in (old_config, new_config):
        cfg.pop('seed_parameters', None)
    if old_config != new_config:
        raise ValueError('parameter warm start requires identical grid, reference, splits, and export; only seed_parameters may change')
    if c.shape != problem.core_shape or s.shape != problem.shell_shape:
        raise ValueError('parameter warm-start coefficient shapes differ')
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(s)):
        raise ValueError('nonfinite parameter warm-start coefficients')
    return problem.pack(c, s)


def run(configuration, output, library, tolerance=1e-8, max_newton=20, max_krylov=500,
        stopping='physical', initial_archive=None, walltime=900., parameter_warm_start=False):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    (output/'configuration.json').write_text(json.dumps(configuration, indent=2)+'\n')
    started = time.monotonic()
    try:
        problem = build_binary_problem(configuration)
        if parameter_warm_start and initial_archive is None:
            raise ValueError('parameter warm start requires an initial archive')
        initial = (problem.initial_guess() if initial_archive is None else
                   parameter_guess(problem, initial_archive, configuration) if parameter_warm_start else
                   transfer_guess(problem, initial_archive))
    except Exception as failure:
        (output/'report.json').write_text(json.dumps(dict(status='setup_failed',
            configuration=configuration, error=repr(failure), seconds=time.monotonic()-started), indent=2)+'\n')
        raise
    config = dict(configuration)
    config['shell'] = dict(configuration.get('shell', {}), radial_bounds=problem.exterior.radial_bounds.tolist())
    import hyperboloidal_cpu as cpu
    is_boosted_blended = (problem.free_data.orbital_source == 'boosted-kerr-blended')
    is_bowen_york = (problem.free_data.orbital_source == 'bowen-york')
    metadata = dict(configuration=config, orbit=problem.free_data.orbit,
        cpu_backend=cpu.provenance(),
        unknowns=problem.size, core_points=problem.core.npoints,
        shell_points=problem.exterior.nr*problem.exterior.na,
        scalar_split=('exact Brill-Lindquist bare-puncture phi0 with analytic jets'
                      if is_bowen_york else
                      'horizon-interior blended Liu-Kerr phi0 with analytic jets'
                      if is_boosted_blended else 'full native unboosted Liu phi0 with analytic jets'),
        vector_split=('zero local logarithmic parametrix (conformal-flat Bowen-York free data) plus solved remainder'
                      if is_bowen_york else
                      'zero local logarithmic parametrix (regular boosted-kerr-blended free data) plus solved remainder'
                      if is_boosted_blended else 'analytic fixed local logarithmic parametrix plus solved remainder'),
        orbital_seed=('conformal-flat Bowen-York momentum + spin extrinsic curvature localized inside outer_window'
                      if is_bowen_york else
                      'horizon-interior smooth boosted-Kerr free data (unboosted at puncture, exact boosted Liu-Kerr outside horizon)'
                      if is_boosted_blended else 'unboosted Liu metric/spin seeds plus curved-trace-projected contravariant Bowen-York orbital momentum; reported PN velocity is not applied to the metric'),
        boost_blend=getattr(problem.free_data, 'boost_blend_metadata', None),
        equation='unmodified curved vacuum CTT; no inner source suppression or metric flattening',
        stopping=stopping, tolerance=tolerance, initial_archive=str(initial_archive) if initial_archive else None,
        initial_archive_sha256=hashlib.sha256(Path(initial_archive).read_bytes()).hexdigest() if initial_archive else None,
        initialization_kind=('new-free-data regular-coefficient warm start; new nonlinear solve required'
                             if parameter_warm_start else 'default or same-physics representation continuation'),
        native_krylov_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest(),
        native_bridge_sha256=hashlib.sha256(Path(problem.free_data.library_path).read_bytes()).hexdigest(),
        bridge_source_sha256=problem.free_data.source_hashes,
        implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).resolve().parents[2].joinpath('python').glob('hyperboloidal*.py'))})
    history = []
    snapshot = output/'source_snapshot'; snapshot.mkdir()
    source_root = Path(__file__).resolve().parents[2]
    for name in metadata['implementation_sha256']:
        (snapshot/name).write_bytes((source_root/'python'/name).read_bytes())
    # Hashes alone cannot reproduce an uncommitted native bridge after edits.
    # Keep all header inputs as well as the standalone Python module snapshot.
    native_sources = dict(metadata['bridge_source_sha256'] or {})
    native_sources.update(metadata['cpu_backend'].get('sources', {}))
    for name in native_sources:
        destination = snapshot/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_root/name).read_bytes())
    (snapshot/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    stop = [False]
    def signal_stop(signum, frame):
        stop[0] = True
    old_signals = {number: signal.signal(number, signal_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    def checkpoint(state, records):
        core, shell = problem.unpack(state)
        temporary = output/'checkpoint.tmp'
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, solution=state, initial=initial,
                core_coefficients=core, shell_coefficients=shell, configuration=json.dumps(config))
        temporary.replace(output/'checkpoint.npz')
        (output/'checkpoint-history.json').write_text(json.dumps(records, indent=2)+'\n')
    def monitor(row):
        row = dict(row, elapsed_seconds=time.monotonic()-started)
        history.append(row)
        print(json.dumps(row), flush=True)
    try:
        solution, final_history = problem.solve(initial, tolerance=tolerance,
            max_newton=max_newton, max_krylov=max_krylov, restart=80,
            linear_backend=PunctureKrylov(library), stopping=stopping, monitor=monitor,
            checkpoint=checkpoint, walltime=walltime, abort=lambda: stop[0],
            linear_monitor=lambda row: print(json.dumps(dict(event='linear_progress', **row)), flush=True))
        status = 'converged'
    except SolveFailure as failure:
        solution, final_history, status = failure.state, failure.history, 'failed'
        metadata['failure'] = str(failure)
    except Exception:
        np.savez_compressed(output/'initial.npz', solution=initial, initial=initial,
                            configuration=json.dumps(config))
        raise
    finally:
        for number, handler in old_signals.items():
            signal.signal(number, handler)
    core, shell = problem.unpack(solution)
    archive_name = 'solution.npz' if status == 'converged' else 'last_iterate.npz'
    archive_path = output / archive_name
    np.savez_compressed(archive_path, solution=solution, initial=initial,
        core_coefficients=core, shell_coefficients=shell, configuration=json.dumps(config))
    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    residual, fields = problem.residual(solution, return_fields=True)
    metadata.update(status=status, archive_file=archive_name, archive_sha256=archive_sha256,
        seconds=time.monotonic()-started, history=final_history,
        physical_residuals=problem.physical_residual_norms(solution, fields),
        native_weighted_linf=float(np.max(abs(residual))),
        minimum_phi=float(min(np.min(fields['cf']['phi']), np.min(fields['sf']['phi']))))
    metadata['source_changes_during_run'] = {name: hashlib.sha256((source_root/'python'/name).read_bytes()).hexdigest()
        for name, digest in metadata['implementation_sha256'].items()
        if hashlib.sha256((source_root/'python'/name).read_bytes()).hexdigest() != digest}
    metadata['vector_boundary'] = getattr(problem.free_data, 'vector_background_metadata', None)
    metadata['scalar_seed'] = getattr(problem.free_data, 'scalar_seed_metadata', None)
    metadata['scalar_outer_window'] = getattr(problem.free_data, 'scalar_outer_window', None)
    metadata['companion_free_data'] = getattr(problem.free_data, 'companion_metadata', None)
    metadata['vector_log_split'] = getattr(problem.free_data, 'vector_log_metadata',
        dict(window=getattr(problem.free_data, 'log_window', (.005, .012)),
             log_scale=getattr(problem.free_data, 'log_scale', .005)))
    if problem.core_free_data is not problem.free_data:
        metadata['core_vector_log_split'] = problem.core_free_data.vector_log_metadata
    if getattr(problem.core, 'constrained_low_modes', False):
        focus_rows = problem.core.apply_focus_rows(np.zeros_like(core), core)
        components = getattr(problem.core, 'constrained_components', (0, 1, 2, 3))
        metadata['puncture_regularity'] = dict(
            basis=('scalar retains the original focus-order-one basis; vector q^m/D^max(m-1,1)'
                   if components == (1, 2, 3) else 'q^m/D^max(m-1,1) for all fields'),
            constrained_component_names=[('u', 'W_x', 'W_y', 'W_z')[i] for i in components],
            condition_linf=float(np.max(abs(focus_rows[problem.core.constraint_row_mask]))),
            raw_conditions=problem.core.focus_constraint_values(core, scaled=False).tolist(),
            condition_metadata=problem.core.focus_constraint_metadata,
            qualification='homogeneous focus tau accuracy, not a physical constraint or puncture-limit error bound')
    metadata['physical_qualification'] = 'not established by nonlinear stopping; independent off-grid constraint, refinement, horizon, and evolution-boundary audits required'
    (output/'report.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k not in ('history','implementation_sha256','bridge_source_sha256')}, indent=2), flush=True)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--tolerance', default=1e-8, type=float)
    parser.add_argument('--max-newton', default=20, type=int)
    parser.add_argument('--max-krylov', default=500, type=int)
    parser.add_argument('--stopping', choices=('native', 'physical'), default='physical')
    parser.add_argument('--initial-archive', type=Path)
    parser.add_argument('--walltime', type=float, default=900.)
    parser.add_argument('--parameter-warm-start', action='store_true',
                        help='explicitly allow seed_parameters changes with identical discretization/reference')
    args = parser.parse_args()
    report = run(json.loads(args.configuration.read_text()), args.output, args.library,
                 args.tolerance, args.max_newton, args.max_krylov, args.stopping, args.initial_archive,
                 args.walltime, args.parameter_warm_start)
    raise SystemExit(0 if report['status']=='converged' else 1)
