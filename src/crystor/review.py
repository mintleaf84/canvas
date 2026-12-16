"""Stage and collect fixed-geometry VASP checks for Crystor rankings."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import mkdtemp, TemporaryDirectory
from xml.etree import ElementTree

import numpy as np

from canvas.constants import COVALENT_RADII_MAP, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure
from canvas.io.checkpoint import atomic_dump_json
from canvas.workflow.artifacts import digest_file


SHORT_CONTACT_RATIO = 0.75
VOLUME_RATIO_RANGE = (0.75, 1.50)
MINIMUM_PEER_COUNT = 5
MINIMUM_ENERGY_GAP = 0.25
LOW_ENERGY_MAD_MULTIPLIER = 4.0 * 1.4826


def _short_contact(structure):
    """Find the most compressed known pair, including periodic self images."""
    from canvas.core.neighborlist import half_neighbors

    radii = np.array([
        COVALENT_RADII_MAP.get(element, 0.0) for element in structure.elements
    ])
    if not radii.any():
        return None
    i, j, _, _, distances = half_neighbors(
        structure.cartesian_coords, structure.lattice, structure.pbc,
        SHORT_CONTACT_RATIO * radii,
    )
    valid = (radii[i] > 0) & (radii[j] > 0)
    if not valid.any():
        return None
    i, j, distances = i[valid], j[valid], distances[valid]
    ratios = distances / (radii[i] + radii[j])
    k = int(np.argmin(ratios))
    return {
        "elements": sorted((structure.elements[i[k]], structure.elements[j[k]])),
        "distance_A": float(distances[k]),
        "radius_sum_ratio": float(ratios[k]),
        "periodic_self_image": bool(i[k] == j[k]),
    }


def audit_ranked_candidates(structures, *, pressure=0.0, use_peer_statistics=True):
    """Report heuristic review flags and a separate queue for bulk candidates."""
    metric = "enthalpy_per_atom" if pressure != 0.0 else "energy_per_atom"
    scores = np.array([s.info[metric] for s in structures], dtype=float)
    volumes = np.array([s.volume / s.num_atoms for s in structures], dtype=float)
    with_peers = use_peer_statistics and len(structures) >= MINIMUM_PEER_COUNT
    median_score = float(np.median(scores)) if with_peers else None
    median_volume = float(np.median(volumes)) if with_peers else None
    threshold = None
    if with_peers:
        deviation = float(np.median(abs(scores - median_score)))
        threshold = median_score - max(
            MINIMUM_ENERGY_GAP, LOW_ENERGY_MAD_MULTIPLIER * deviation
        )

    rows = []
    for rank, (structure, score, volume) in enumerate(
        zip(structures, scores, volumes), 1
    ):
        contact = _short_contact(structure)
        ratio = float(volume / median_volume) if with_peers else None
        flags = []
        if with_peers and score < threshold:
            flags.append("low_model_score")
        if contact is not None:
            flags.append("short_contact")
        if with_peers and not VOLUME_RATIO_RANGE[0] <= ratio <= VOLUME_RATIO_RANGE[1]:
            flags.append("unusual_volume")
        rows.append({
            "trial_id": structure.info.get("trial_id"),
            "model_rank": rank,
            "model_score_eV_per_atom": float(score),
            "volume_A3_per_atom": float(volume),
            "volume_to_median_ratio": ratio,
            "short_contact": contact,
            "review_flags": flags,
        })

    def priority(row):
        flags = row["review_flags"]
        eligible = not with_peers or row["model_score_eV_per_atom"] <= median_score
        return (
            row["model_rank"] != 1,
            not (eligible and bool(flags)),
            -len(flags) if eligible else 0,
            row["model_rank"],
        )

    for index, row in enumerate(sorted(rows, key=priority), 1):
        row["review_priority"] = index
    return {
        "ranking_metric": metric,
        "pressure_GPa": pressure,
        "peer_statistics_used": with_peers,
        "median_score_eV_per_atom": median_score,
        "low_score_threshold_eV_per_atom": threshold,
        "median_volume_A3_per_atom": median_volume,
        "short_contact_ratio_threshold": SHORT_CONTACT_RATIO,
        "volume_to_median_ratio_range": list(VOLUME_RATIO_RANGE),
        "candidates": rows,
    }


def _minimum_distance(structure):
    from canvas.core.geometry import minimum_image, reduced_basis

    reduced, _ = reduced_basis(structure.lattice)
    xyz = structure.cartesian_coords
    vectors = minimum_image(xyz[:, None] - xyz[None, :], reduced)
    distances = np.linalg.norm(vectors, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return float(min(distances.min(), np.linalg.norm(reduced, axis=1).min()))


def prepare_vasp_review(
    structures, output_directory, *, pressure=0.0, encut=600.0, kspacing=0.20
):
    """Write an immutable shortlist with consistent single-point settings."""

    structures = list(structures)
    if not structures:
        raise ValueError("VASP review requires at least one structure.")
    if (
        not np.isfinite([pressure, encut, kspacing]).all()
        or encut <= 0 or kspacing <= 0
    ):
        raise ValueError("Invalid VASP review pressure, ENCUT, or KSPACING.")
    if any(not all(s.pbc) for s in structures):
        raise ValueError("This VASP review supports fully periodic structures.")
    formulas = set()
    for structure in structures:
        counts = Counter(structure.elements)
        if not counts:
            raise ValueError("Review structures must be nonempty.")
        divisor = gcd(*counts.values())
        formulas.add(tuple(sorted((e, n // divisor) for e, n in counts.items())))
    if len(formulas) != 1:
        raise ValueError("Energy per atom review requires the same reduced formula.")

    parent = Path(output_directory)
    parent.mkdir(parents=True, exist_ok=True)
    incar = (
        f"ENCUT = {encut:g}\nKSPACING = {kspacing:g}\nKGAMMA = .TRUE.\n"
        "GGA = PE\nPREC = Accurate\nEDIFF = 1E-7\nNELM = 120\n"
        "ISMEAR = 0\nSIGMA = 0.05\nISYM = 0\nIBRION = -1\nNSW = 0\n"
        "LREAL = .FALSE.\nLWAVE = .FALSE.\nLCHARG = .FALSE.\n"
    )
    rows = []
    with TemporaryDirectory(dir=parent) as staging:
        stage = Path(staging) / "review"
        stage.mkdir()
        for index, structure in enumerate(structures, 1):
            folder = stage / f"candidate_{index:03d}"
            folder.mkdir()
            (folder / "INCAR").write_text(incar, encoding="ascii")
            order = np.argsort(structure.elements, kind="stable")
            ordered = Structure(
                structure.lattice, [structure.elements[i] for i in order],
                structure.frac_coords[order], pbc=True,
            )
            ordered.to_poscar(folder / "POSCAR")
            row = {
                "directory": folder.name,
                "trial_id": structure.info.get("trial_id"),
                "label": structure.info.get("review_label"),
                "raw_energy_eV_per_atom": structure.info.get("energy_per_atom"),
                "raw_enthalpy_eV_per_atom": structure.info.get("enthalpy_per_atom"),
                "volume_A3_per_atom": structure.volume / structure.num_atoms,
                "minimum_distance_A": _minimum_distance(structure),
                "poscar_sha256": digest_file(folder / "POSCAR"),
            }
            for key in ("model_rank", "review_flags", "review_priority"):
                if key in structure.info:
                    row[key] = structure.info[key]
            rows.append(row)
        manifest = {
            "pressure_GPa": pressure,
            "encut_eV": encut,
            "kspacing_inverse_A": kspacing,
            "potcar_element_order": sorted(set(structures[0].elements)),
            "incar_sha256": digest_file(folder / "INCAR"),
            "candidates": rows,
        }
        payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        (stage / "manifest.json").write_text(payload, encoding="utf-8")
        name = sha256(payload.encode()).hexdigest()[:16]
        destination = parent / name
        try:
            stage.rename(destination)
        except OSError:
            if not destination.is_dir() or (
                destination / "manifest.json"
            ).read_text(encoding="utf-8") != payload:
                raise
    return destination


def _folders(directory, manifest):
    for entry in manifest["candidates"]:
        folder = directory / entry["directory"]
        if (
            digest_file(folder / "POSCAR") != entry["poscar_sha256"]
            or digest_file(folder / "INCAR") != manifest["incar_sha256"]
            or (folder / "KPOINTS").exists()
        ):
            raise ValueError(f"VASP review settings or geometry changed in {folder}.")
        yield entry, folder


def _check_potcar(path, elements):
    titles = re.findall(
        rb"^\s*TITEL\s*=\s*PAW_PBE\s+(\S+)",
        path.read_bytes(), re.MULTILINE,
    )
    if [title.decode("ascii").split("_")[0] for title in titles] != elements:
        raise ValueError("Expected PBE PAW POTCAR datasets in the POSCAR element order.")
    return digest_file(path)


def _read_energy(folder):
    from canvas.core.geometry import minimum_image
    from canvas.geometry.io.output_frames import vasp_xml

    source = folder / "vasprun.xml"
    outcar = (folder / "OUTCAR").read_text(encoding="utf-8")
    if "EDIFF is reached" not in outcar or "General timing and accounting" not in outcar:
        raise ValueError("VASP did not report electronic convergence and completion.")
    root = ElementTree.parse(source).getroot()
    calculations = root.findall("calculation")
    if len(calculations) != 1 or not calculations[0].findall("scstep"):
        raise ValueError("Expected exactly one converged VASP single point.")
    incar = root.find("incar")
    if incar is None:
        raise ValueError("The VASP output does not report INCAR settings.")
    actual = {item.attrib.get("name"): item.text for item in incar.findall("i")}
    for line in (folder / "INCAR").read_text(encoding="ascii").splitlines():
        key, expected = (part.strip() for part in line.split("=", 1))
        observed = (actual.get(key) or "").strip()
        try:
            matches = float(expected) == float(observed)
        except ValueError:
            matches = observed.strip(".").upper() == expected.strip(".").upper()
            if expected in (".TRUE.", ".FALSE."):
                matches = observed.strip(".").upper() in (
                    expected[1], expected.strip(".")
                )
        if not matches:
            raise ValueError(f"VASP output used different {key} settings.")
    atoms = vasp_xml(root)[0]
    initial = Structure.from_poscar(folder / "POSCAR")
    if (
        list(initial.elements) != atoms.get_chemical_symbols()
        or not np.allclose(initial.lattice, atoms.cell, atol=2e-6, rtol=0)
        or np.max(np.linalg.norm(minimum_image(
            atoms.positions - initial.cartesian_coords, initial.lattice
        ), axis=1)) > 2e-6
    ):
        raise ValueError("Final VASP geometry does not match the review input.")
    value = float(atoms.calc.results["energy"]) / len(atoms)
    force = float(np.linalg.norm(atoms.calc.results["forces"], axis=1).max())
    if not np.isfinite([value, force]).all():
        raise ValueError("Nonfinite VASP energy or forces.")
    return value, force


def collect_vasp_review(directory):
    """Collect and rank a complete shortlist with a shared POTCAR."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    potcars = set()
    for entry, folder in _folders(directory, manifest):
        row = dict(entry)
        try:
            potcar_hash = _check_potcar(
                folder / "POTCAR", manifest["potcar_element_order"]
            )
            energy, force = _read_energy(folder)
        except (OSError, ElementTree.ParseError, RuntimeError, ValueError) as exc:
            row.update(status="pending_or_invalid", reason=str(exc))
        else:
            potcars.add(potcar_hash)
            enthalpy = energy + (
                manifest["pressure_GPa"] * row["volume_A3_per_atom"]
                / EV_PER_ANGSTROM_CUBED_TO_GPA
            )
            row.update(
                status="complete", dft_energy_eV_per_atom=energy,
                dft_enthalpy_eV_per_atom=enthalpy, dft_fmax_eV_A=force,
            )
        rows.append(row)
    complete = all(row["status"] == "complete" for row in rows) and len(potcars) == 1
    if complete:
        rows.sort(key=lambda row: row["dft_enthalpy_eV_per_atom"])
        for rank, row in enumerate(rows, 1):
            row["dft_single_point_rank"] = rank
    return {"complete": complete, "potcar_sha256": sorted(potcars), "candidates": rows}


def _run_review(directory, executable, potcar, resume):
    """Resume only against the identical executable and static inputs."""
    executable = executable.resolve(strict=True)
    potcar = potcar.resolve(strict=True)
    manifest_file = directory / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    identity = {
        "manifest_sha256": digest_file(manifest_file),
        "vasp_sha256": digest_file(executable),
        "potcar_sha256": _check_potcar(potcar, manifest["potcar_element_order"]),
    }
    lock = directory / ".vasp_review.lock"
    with lock.open("x"):
        pass
    try:
        state = directory / "run_identity.json"
        folders = list(_folders(directory, manifest))
        if state.exists():
            if not resume:
                raise FileExistsError("Use --resume for a previous review run.")
            if json.loads(state.read_text(encoding="utf-8")) != identity:
                raise ValueError("VASP review inputs differ from the previous run.")
        else:
            if any(
                child.is_file() and child.name not in ("POSCAR", "INCAR")
                for _, folder in folders for child in folder.iterdir()
            ):
                raise FileExistsError(
                    "Use collect for existing VASP results without a run identity."
                )
            atomic_dump_json(identity, state)
        for entry, folder in folders:
            if (folder / "vasprun.xml").exists():
                try:
                    matching_potcar = digest_file(folder / "POTCAR") == identity["potcar_sha256"]
                    if matching_potcar:
                        _read_energy(folder)
                        continue
                except (OSError, ElementTree.ParseError, RuntimeError, ValueError):
                    pass
            outputs = [
                path for path in folder.iterdir()
                if path.is_file() and path.name not in ("INCAR", "POSCAR")
            ]
            if outputs:
                if not resume:
                    raise FileExistsError(f"VASP output already exists in {folder}.")
                previous = Path(mkdtemp(prefix="attempt_", dir=folder))
                for path in outputs:
                    path.rename(previous / path.name)
            shutil.copyfile(potcar, folder / "POTCAR")
            with (folder / "vasp.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    [str(executable)], cwd=folder, check=True,
                    stdout=log, stderr=subprocess.STDOUT,
                )
            if (
                digest_file(folder / "POSCAR") != entry["poscar_sha256"]
                or digest_file(folder / "INCAR") != manifest["incar_sha256"]
                or digest_file(folder / "POTCAR") != identity["potcar_sha256"]
                or (folder / "KPOINTS").exists()
                or digest_file(executable) != identity["vasp_sha256"]
            ):
                raise ValueError(f"VASP input changed during execution in {folder}.")
            _read_energy(folder)
    finally:
        lock.unlink()


def main():
    """Prepare, run, or collect a VASP review without changing Crystor rankings."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("structures", nargs="+", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--pressure", type=float, default=0.0)
    prepare.add_argument("--encut", type=float, default=600.0)
    prepare.add_argument("--kspacing", type=float, default=0.20)
    collect = subparsers.add_parser("collect")
    collect.add_argument("directory", type=Path)
    run = subparsers.add_parser("run")
    run.add_argument("directory", type=Path)
    run.add_argument("--potcar", required=True, type=Path)
    run.add_argument("--vasp", required=True, type=Path)
    run.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        structures = [Structure.from_file(path, backend=None) for path in args.structures]
        print(prepare_vasp_review(
            structures, args.output, pressure=args.pressure, encut=args.encut,
            kspacing=args.kspacing,
        ))
        return
    if args.action == "run":
        _run_review(args.directory, args.vasp, args.potcar, args.resume)
    review = collect_vasp_review(args.directory)
    print(json.dumps(review, indent=2, allow_nan=False))
    if args.action == "run" and not review["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
