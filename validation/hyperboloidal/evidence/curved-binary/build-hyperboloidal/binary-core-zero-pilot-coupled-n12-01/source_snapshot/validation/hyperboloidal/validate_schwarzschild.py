"""Reproduce the independent physical validation of saved Schwarzschild solves.

Run with the repository's ``python`` directory on PYTHONPATH.  This observer
does not rerun Newton, change saved coefficients, or evaluate an elliptic
residual.  The output directory must not already exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import hyperboloidal_grid
import hyperboloidal_reference
import hyperboloidal_verify
from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_reference import SchwarzschildReference
from hyperboloidal_solver import Puncture
from hyperboloidal_verify import FlatCTTSampler, cartesian_constraints, scri_compatibility, schwarzschild_probe_points


STEPS = (2e-4, 1e-4, 5e-5, 2.5e-5)
LIMITS = dict(fine_H_linf=2e-5, fine_M_component_linf=2e-5,
              fine_phi_relative_error=5e-8, fine_H_observer_change=1e-6,
              fine_M_observer_change=1e-7, scri_null_linf=1e-10,
              scri_tensor_linf=1e-10, scri_robin_linf=1e-8,
              minimum_resolution_reduction=10., fine_q_normalized_error=1e-5)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_level(path, reference, points, profiles):
    with np.load(path, allow_pickle=False) as archive:
        n, lmax = int(archive["n"]), int(archive["lmax"])
        bounds, solution = archive["bounds"], archive["solution"]
        outer_chart = bool(archive["outer_chart"])
    grid = SphericalChebyshevGrid(bounds, n, lmax)
    sampler = FlatCTTSampler(grid, solution, [Puncture(reference.c)], reference.free_data,
                             outer_chart=outer_chart)
    entry = dict(nodes_per_domain=n, lmax=lmax, radial_bounds=bounds.tolist(),
                 outer_chart=outer_chart, input_sha256=sha256(path), steps=[])
    previous = None
    for level, step in enumerate(STEPS):
        observed = cartesian_constraints(sampler, points, step)
        for key, value in observed.items():
            if key not in ("points", "step"):
                profiles[f"n{n}_h{level}_{key}"] = value
        item = dict(step=step, H_linf=float(np.max(abs(observed["H"]))),
                    M_component_linf=float(np.max(abs(observed["M"]))),
                    M_norm_linf=float(np.max(observed["M_norm"])))
        for field in ("H", "M"):
            index = np.unravel_index(np.argmax(abs(observed[field])), observed[field].shape)[0]
            item[field + "_worst_radius"] = float(np.linalg.norm(points[index]))
            item[field + "_worst_point"] = points[index].tolist()
            if previous is not None:
                item[field + "_observer_change"] = float(np.max(abs(observed[field] - previous[field])))
        entry["steps"].append(item)
        previous = observed

    endpoint = scri_compatibility(sampler)
    entry["scri"] = {key: value.tolist() if isinstance(value, np.ndarray) else value
                     for key, value in endpoint.items()}
    w = sampler.conformal(endpoint["directions"])["scalar_chart"]
    entry.update(scri_w_mean=float(np.mean(w)), scri_w_angular_spread=float(np.ptp(w)),
                 scri_w_target=reference.mass / 8,
                 scri_w_error=float(np.max(abs(w - reference.mass / 8))),
                 mass_from_w_mean=float(8 * np.mean(w)),
                 mass_from_w_absolute_error=float(np.max(abs(8 * w - reference.mass))))
    physical = sampler.physical(points)
    for key in ("phi", "grad_phi", "gamma", "K_cov", "Ahat", "bar_chi", "bar_A"):
        profiles[f"n{n}_{key}"] = physical[key]
    exact = reference.sample(np.linalg.norm(points, axis=1))
    entry["phi_relative_error_at_probes"] = float(np.max(abs(physical["phi"] / exact["phi"] - 1)))

    # Preserve the accepted 65 shifted points per block and the previously
    # problematic tail point.  There are three independent Cartesian directions.
    radius = np.unique(np.r_[np.concatenate([
        a + (b - a) * (np.arange(65) + .37) / 65
        for a, b in zip(bounds[:-1], bounds[1:])]), .9676365])
    directions = np.array([[1., 2., 3.], [-2., 1., .7], [.3, -1., 2.]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    qpoints = (radius[:, None, None] * directions[None, :, :]).reshape(-1, 3)
    radii = np.repeat(radius, 3)
    normals = qpoints / radii[:, None]
    Ahat = sampler.conformal(qpoints)["Ahat"]
    computed = np.einsum("pi,pij,pj->p", normals, Ahat, normals)
    target = reference.sample(radii)["q"]
    difference = abs(computed - target)
    normalized = difference / (1 + abs(target))
    worst = int(np.argmax(normalized))
    profiles[f"n{n}_q_points"] = qpoints
    profiles[f"n{n}_q_computed"] = computed
    profiles[f"n{n}_q_reference"] = target
    entry["q_check"] = dict(point_count=len(qpoints), absolute_linf=float(np.max(difference)),
                            normalized_linf=float(np.max(normalized)),
                            normalization="abs(q-q_reference)/(1+abs(q_reference))",
                            worst_normalized_radius=float(radii[worst]),
                            worst_normalized_direction=normals[worst].tolist())
    entry["observer_change_reduction_first"] = {
        field: entry["steps"][1][field + "_observer_change"] /
        entry["steps"][2][field + "_observer_change"] for field in ("H", "M")}
    return entry


def run(input_directory, output_directory, levels=(20, 30, 36), lmax=2):
    input_directory, output_directory = Path(input_directory), Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_directory}")
    archives = [input_directory / f"n{n}-l{lmax}.npz" for n in levels]
    for path in [input_directory / "report.json", *archives]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if len(levels) < 2 or any(a >= b for a, b in zip(levels[:-1], levels[1:])):
        raise ValueError("supply at least two increasing resolutions")
    source = json.loads((input_directory / "report.json").read_text())
    reference = SchwarzschildReference()
    points = schwarzschild_probe_points(reference)
    report = dict(
        qualification="Independent off-grid physical ADM observer of the full all-m four-field, flat-conformal single-hole solve; no elliptic residual or grid derivative matrix used.",
        newton_tolerance=source["newton_tolerance"], stopping_criterion=source["stopping_criterion"],
        tolerance_note=source["tolerance_note"],
        observer="Fourth-order Cartesian differences of physical psi,A^j_i,K with physical Christoffel contractions; R=-8 psi^-5 Delta_cartesian psi.",
        point_count=len(points), steps=list(STEPS),
        source_sha256={Path(module.__file__).name: sha256(module.__file__)
                       for module in (hyperboloidal_verify, hyperboloidal_grid, hyperboloidal_reference)},
        validation_driver_sha256=sha256(__file__),
        run_report_sha256=sha256(input_directory / "report.json"), levels=[],
        scri_note="The regular outer chart makes phi=1 and its first two normal jets exact identities. Numerical w Robin residual is evaluated independently; complete coupled production-boundary audit remains separate.",
        sampling_limitations="45 Cartesian FD points in three nonspherical directions spanning the core, reference horizon, joins, slicing transition and near scri; this is not a volume norm or binary/radiative convergence demonstration.",
        w_mass_note="For the exact current Schwarzschild C=0 outer slice, w_scri=M/8. The reported 8*w comparison is a coefficient-recovery diagnostic, not a generic Bondi-mass formula for arbitrary extrinsic curvature or nonspherical data.")
    profiles = dict(points=points, radii=np.linalg.norm(points, axis=1), steps=np.array(STEPS))
    for path in archives:
        report["levels"].append(check_level(path, reference, points, profiles))
    first, finest = report["levels"][0], report["levels"][-1]
    a, b = first["steps"][-1], finest["steps"][-1]
    reduction = {key: a[key] / b[key] for key in ("H_linf", "M_component_linf", "M_norm_linf")}
    report[f"refinement_reduction_{levels[0]}_to_{levels[-1]}"] = reduction
    checks = dict(
        fine_H_linf=b["H_linf"] < LIMITS["fine_H_linf"],
        fine_M_component_linf=b["M_component_linf"] < LIMITS["fine_M_component_linf"],
        fine_phi_relative_error=finest["phi_relative_error_at_probes"] < LIMITS["fine_phi_relative_error"],
        fine_H_observer_change=b["H_observer_change"] < LIMITS["fine_H_observer_change"],
        fine_M_observer_change=b["M_observer_change"] < LIMITS["fine_M_observer_change"],
        scri_null_linf=finest["scri"]["null_normal_linf"] < LIMITS["scri_null_linf"],
        scri_tensor_linf=finest["scri"]["tensor_linf"] < LIMITS["scri_tensor_linf"],
        scri_robin_linf=finest["scri"]["outer_robin_linf"] < LIMITS["scri_robin_linf"],
        resolution_reduction=min(reduction.values()) > LIMITS["minimum_resolution_reduction"],
        fine_q_normalized_error=finest["q_check"]["normalized_linf"] < LIMITS["fine_q_normalized_error"])
    report["physical_acceptance"] = dict(limits=LIMITS, checks=checks, passed=all(checks.values()),
        scope="Single-hole benchmark only. Same previous physical/observer/scri limits, plus the requested unchanged q-recovery gate.")
    report["observer_note"] = "At the finest solution some Hamiltonian values approach Cartesian finite-difference roundoff. Reported residuals and measured step changes are bounded observations; no order claim is made beyond the resolved first refinements."
    output_directory.mkdir(parents=True, exist_ok=False)
    (output_directory / "physical-constraints.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(output_directory / "physical-profiles.npz", **profiles)
    return report


def compare_metrics(actual, expected, rtol=1e-8, atol=1e-12):
    """Compare numerical level data; provenance and driver hashes are separate."""
    differences = []
    compared = 0
    maximum_absolute = 0.
    def visit(a, b, path):
        nonlocal compared, maximum_absolute
        if isinstance(a, dict) and isinstance(b, dict):
            for key in a.keys() & b.keys():
                visit(a[key], b[key], path + "." + key)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                differences.append(dict(metric=path, reason="length differs"))
            else:
                for index, (left, right) in enumerate(zip(a, b)):
                    visit(left, right, f"{path}[{index}]")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            compared += 1
            maximum_absolute = max(maximum_absolute, abs(a - b))
            if not np.isclose(a, b, rtol=rtol, atol=atol):
                differences.append(dict(metric=path, actual=a, expected=b, absolute_difference=abs(a-b)))
    visit(actual["levels"], expected["levels"], "levels")
    return dict(passed=not differences, numerical_values_compared=compared,
                maximum_absolute_difference=maximum_absolute, rtol=rtol, atol=atol, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="directory containing saved n*-l*.npz and report.json")
    parser.add_argument("--output", required=True, type=Path, help="new directory; existing paths are refused")
    parser.add_argument("--levels", nargs="+", type=int, default=[20, 30, 36])
    parser.add_argument("--lmax", type=int, default=2)
    parser.add_argument("--compare", type=Path, help="optional accepted physical-constraints.json to compare")
    args = parser.parse_args()
    report = run(args.input, args.output, tuple(args.levels), args.lmax)
    summary = dict(physical_acceptance=report["physical_acceptance"], output=str(args.output))
    passed = report["physical_acceptance"]["passed"]
    if args.compare:
        comparison = compare_metrics(report, json.loads(args.compare.read_text()))
        (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
        summary["comparison"] = comparison
        passed = passed and comparison["passed"]
    print(json.dumps(summary, indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
