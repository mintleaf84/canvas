"""Compare full and reduced CANVAS transport with an independent full mesh."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from canvas.anharmonic import ThreePhononScatteringEngine
from canvas.core.builder import StructureBuilder
from canvas.phonon.force_constants import StrictForceConstants
from real_space import cases, reference


def load(folder, name, source, mesh, temperature, sigma):
    """Construct both solvers on the same primitive and reorder supercell axes."""
    s, sizes, _ = cases()[name]
    data = np.load(folder / "ifcs" / name / "ifcs.npz")
    atom_order = np.argsort(data["ids"])
    cell, idx, shifts = StructureBuilder.make_supercell(s, np.diag(sizes))
    second = data[source + "2"][:, atom_order].transpose(0, 2, 1, 3)
    third = data[source + "3"][:, atom_order][:, :, atom_order].transpose(
        0, 3, 1, 4, 2, 5
    )
    fc = StrictForceConstants(s, cell, np.diag(sizes), idx, shifts, second)
    engine = ThreePhononScatteringEngine(
        fc,
        third,
        idx,
        shifts,
        cell,
        q_mesh=mesh,
        temperatures=temperature,
        smearing_width=sigma,
    )
    p = reference(s, sizes)
    p.fc2, p.fc3 = data["ref2"], data["ref3"]
    data.close()
    p.mesh_numbers = mesh
    return engine, p


def solve_reference(p, mesh, temperatures, sigma, masses=None, iterative=False):
    """Solve directly on all phono3py grid addresses, without star averaging."""
    p.sigmas = [sigma]
    p.init_phph_interaction(average_degenerate_weights=(sigma is None))
    p.run_thermal_conductivity(
        temperatures=temperatures,
        is_kappa_star=False,
        is_full_pp=True,
        is_isotope=masses is not None,
        mass_variances=masses,
        use_isotope_two_sided_weights=(sigma is None),
        is_LBTE=iterative,
        is_reducible_collision_matrix=iterative,
        pinv_cutoff=1e-14 if iterative else None,
    )
    t = p.thermal_conductivity
    addr = np.rint(t.qpoints * mesh).astype(int) % mesh
    keys = np.ravel_multi_index(addr.T, mesh)
    ids = np.argsort(keys)
    np.testing.assert_array_equal(keys[ids], np.arange(np.prod(mesh)))
    gamma = t.gamma[0][:, ids].copy()
    iso = np.zeros_like(gamma[0])
    if masses is not None:
        iso = t.gamma_isotope[0][ids]
        gamma += iso
    return dict(
        frequencies_thz=t.frequencies[ids],
        group_velocities_m_s=t.group_velocities[ids] * 100,
        linewidths_thz=gamma,
        isotope_linewidths_thz=iso,
        lifetimes_ps=np.divide(
            1, 4 * np.pi * gamma, where=gamma > 0, out=np.full_like(gamma, np.inf)
        ),
        kappa_tensors=t.kappa[0][:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(-1, 3, 3),
    )


def compare(left, right):
    """Summarize active modes, exact zero counts and whole conductivity tensors."""
    valid = right["frequencies_thz"] > 0.05
    np.testing.assert_array_equal(valid, left["frequencies_thz"] > 0.05)
    rows = {}
    for key in right:
        if key not in left:
            continue
        a, b = left[key], right[key]
        if key == "kappa_tensors":
            rows["tensor"] = [a.tolist(), b.tolist()]
        elif a.ndim == 2 or key == "group_velocities_m_s":
            a, b = a[valid], b[valid]
        else:
            a, b = a[:, valid], b[:, valid]
        finite = np.isfinite(a) & np.isfinite(b)
        af, bf = a[finite], b[finite]
        rows[key] = dict(
            peaks=[np.max(abs(x), initial=0.0) for x in [af, bf]],
            nonfinite=int(np.count_nonzero(~finite)),
            mismatched=int(np.count_nonzero(np.isfinite(a) != np.isfinite(b))),
            absolute=np.max(abs(af - bf), initial=0.0),
            relative=np.linalg.norm(af - bf) / max(np.linalg.norm(bf), 1e-30),
        )
    return rows


def run(folder, name, mesh, options):
    """Retain all numeric arrays including both independent FD results."""
    s, _, _ = cases()[name]
    shape = np.where(s.pbc, mesh, 1).tolist()
    chosen_width = {
        "Si": 0.3,
        "Ar": 0.08,
        "graphene": 1.5,
        "MoS2": 0.8,
        "distorted": 0.8,
        "Mg": 0.8,
        "ZnO": 0.8,
    }
    sigma = options.sigma or chosen_width[name]
    temp = [300.0]
    destination = folder / options.tag / name
    destination.mkdir(parents=True, exist_ok=True)
    setup = {}
    isotope = None
    if options.isotopes:
        isotope = [1.7e-4] * len(s.elements)
        setup.update(isotope_scattering=True, mass_variances=isotope)
    if options.natural:
        from phono3py.other.isotope import get_mass_variances

        from canvas.anharmonic.integration import mass_variance

        isotope = mass_variance(s.elements, None).tolist()
        setup.update(isotope_scattering=True)
    if options.tetra:
        setup.update(integration_method="tetrahedron")
    if options.iterative:
        setup.update(bte_solver="iterative", bte_tolerance=1e-10)
    summary = dict(mesh=shape, temperature=temp, sigma=sigma, options=setup)
    if options.natural:
        summary["natural_variances"] = isotope
        summary["reference_database"] = get_mass_variances(symbols=s.elements).tolist()
    if options.iterative:
        summary["pinv_cutoff"] = 1e-14
    arrays = {}
    engine, p = load(folder, name, "ref", shape, temp, sigma)
    start = perf_counter()
    ref = solve_reference(
        p, shape, temp, None if options.tetra else sigma, isotope, options.iterative
    )
    summary["external_seconds"] = perf_counter() - start
    print(
        "reference", name, ref["kappa_tensors"], ref["linewidths_thz"].max(), flush=True
    )
    keys = list(ref)
    arrays.update({"external_" + key: a for key, a in ref.items()})
    for variant, qs, ts in [
        ("full", False, False),
        ("reduced", True, True),
        ("q_only", True, False),
        ("triplets_only", False, True),
        ("native_full", False, False),
        ("native_reduced", True, True),
    ]:
        if options.quick and variant not in ("full", "reduced"):
            continue
        if variant.startswith("native"):
            engine, _ = load(folder, name, variant[7:], shape, temp, sigma)
        engine.configure_transport(qpoint_symmetry=qs, triplet_symmetry=ts, **setup)
        start = perf_counter()
        answer = engine.run()
        timing = perf_counter() - start
        if options.iterative:
            arrays[variant + "_residuals"] = answer["bte_residuals"]
            arrays[variant + "_iterations"] = answer["bte_iterations"]
            arrays[variant + "_rta"] = answer["rta_kappa_tensors"]
        compact = {
            key: answer[key]
            for key in keys + ["w_plus_thz_inv", "w_minus_thz_inv"]
            if key in answer
        }
        arrays.update({variant + "_" + key: a for key, a in compact.items()})
        if variant == "full":
            full = compact
        if variant == "native_full":
            native = compact
        checks = compare(compact, ref)
        relative = compare(compact, native if variant.startswith("native") else full)
        summary[variant] = dict(
            seconds=timing,
            stats=answer["symmetry_statistics"],
            external=checks,
            internal=relative,
        )
        print(
            name,
            variant,
            summary[variant]["stats"],
            "rel.k",
            checks["kappa_tensors"]["relative"],
            "v",
            checks["group_velocities_m_s"]["absolute"],
            "abs.g",
            checks["linewidths_thz"]["absolute"],
            "on-off",
            relative["kappa_tensors"]["relative"],
            flush=True,
        )
        np.savez_compressed(destination / "transport.npz", **arrays)
        (destination / "comparison.json").write_text(
            json.dumps(summary, indent=2, default=int) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("tag")
    parser.add_argument("systems", nargs="*")
    parser.add_argument("--mesh", type=int, default=3)
    parser.add_argument("--sigma", type=float)
    variances = parser.add_mutually_exclusive_group()
    variances.add_argument("--isotopes", action="store_true")
    variances.add_argument("--natural", action="store_true")
    for flag in ("tetra", "iterative", "quick"):
        parser.add_argument("--" + flag, action="store_true")
    options = parser.parse_args()
    failed = []
    for name in options.systems or cases():
        try:
            run(options.folder, name, options.mesh, options)
        except Exception:
            import traceback

            traceback.print_exc()
            failed.append(name)
    if failed:
        raise SystemExit(f"Failures {failed}")
