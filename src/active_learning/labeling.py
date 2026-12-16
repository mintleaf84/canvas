"""Verify external single-point labels and commit an immutable dataset version."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from canvas.core.structure import ExtXYZWriter, Structure
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest, digest_file
from canvas.workflow.schema import read_json


@dataclass
class ReferenceFrame:
    structure: Structure
    energy: float
    forces: np.ndarray
    stress: object = None


def structure_from_frame(frame):
    lattice = frame["lattice"]
    if not np.isfinite(lattice).all() or abs(np.linalg.det(lattice)) < 1e-12:
        raise ValueError("Reference geometry requires a finite nonsingular cell")
    return Structure._from_native(lattice, coords=frame["positions"],
                     coords_are_cartesian=True, elements=frame["elements"],
                     pbc=frame["pbc"],
                     selective_mask=frame["properties"].get("selective_mask"))


def _reference_frame(frame, *, external=False, require_stress=False):
    structure = structure_from_frame(frame)
    info, props = frame["info"], frame["properties"]
    energy = info.get("REF_energy" if external else "energy")
    forces = props.get("REF_forces" if external else "forces")
    if not external:
        energy = info.get("REF_energy", energy)
        forces = props.get("REF_forces", forces)
    try:
        energy = float(energy)
    except (TypeError, ValueError) as error:
        raise ValueError("Reference frame requires a numeric energy") from error
    forces = np.asarray(forces, dtype=float)
    if (not np.isfinite(energy) or forces.shape != (structure.num_atoms, 3)
            or not np.isfinite(forces).all()):
        raise ValueError("Reference energy and forces must be finite with shape (N, 3) for forces")
    stress = info.get("REF_stress")
    if stress is None and not external:
        stress = info.get("stress")
    virial = None if external or stress is not None else info.get("virial", info.get("virials"))
    if stress is not None or virial is not None:
        values = virial if stress is None else stress
        values = np.asarray(values.split() if isinstance(values, str) else values, float)
        if values.size != 9:
            raise ValueError("Reference stress or virial must have nine row-major components")
        stress = values.reshape(3, 3)
        if virial is not None:
            stress = -stress / structure.volume
        if not np.isfinite(stress).all() or not np.allclose(stress, stress.T, rtol=0, atol=1e-8):
            raise ValueError("Reference stress must be finite and symmetric")
    if require_stress and stress is None:
        raise ValueError("Reference frame is missing required stress")
    return ReferenceFrame(structure, energy, forces, stress)


def read_reference(path, *, require_stress=False):
    frames = [_reference_frame(frame, require_stress=require_stress) for frame in read_frames(path)]
    if not frames:
        raise ValueError(f"Reference dataset is empty: {path}")
    return frames


def _geometry_key(structure):
    # Match the lattice precision used by the native ExtXYZ writer. This is an
    # ordered-geometry check. Independent source groups remain caller-defined.
    cell = np.round(structure.lattice, 8) + 0.0
    fractional = structure.frac_coords.copy()
    periodic = np.asarray(structure.pbc, dtype=bool)
    fractional[:, periodic] = np.round(fractional[:, periodic] % 1.0, 10) % 1.0
    positions = np.round(fractional @ structure.lattice, 8) + 0.0
    return digest([structure.elements, list(structure.pbc), cell, positions])


def _same_geometry(first, second):
    return (first.elements == second.elements and first.pbc == second.pbc
            and np.allclose(first.lattice, second.lattice, rtol=0, atol=1e-7)
            and np.allclose(first.cartesian_coords, second.cartesian_coords, rtol=0, atol=1e-7))


def _write_reference(path, frames):
    with ExtXYZWriter(path) as writer:
        for frame in frames:
            structure = frame.structure.copy()
            structure.add_site_property("REF_forces", frame.forces)
            metadata = {"REF_energy": format(frame.energy, ".17g")}
            if frame.stress is not None:
                metadata["REF_stress"] = " ".join(format(x, ".17g") for x in frame.stress.ravel())
            writer.write_frame(structure, extra_properties=metadata)


def verify_dataset(directory):
    """Return the dataset manifest after verifying its three immutable snapshots."""
    directory = Path(directory).resolve()
    manifest = read_json(directory / "dataset.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dataset manifest version")
    for name in ("train", "validation", "test"):
        if digest_file(directory / f"{name}.extxyz") != manifest["files"][name]:
            raise ValueError(f"Dataset checksum mismatch: {name}.extxyz")
    return manifest


def import_labels(selection_dir, labels, provenance, train, validation, test, output_dir):
    """Validate a complete external label batch and create a dataset snapshot.

    Energies are total eV, forces are eV/Angstrom, and optional stresses are
    tensile-positive Cauchy tensors in eV/Angstrom cubed. All references must
    share the declared method. Returns the path to the committed manifest.
    """
    selection_dir, output = Path(selection_dir).resolve(), Path(output_dir).resolve()
    report_path = selection_dir / "selection.json"
    candidates = selection_dir / "candidates.extxyz"
    selection = read_json(report_path)
    if selection.get("schema_version") != 1 or digest_file(candidates) != selection["candidates_sha256"]:
        raise ValueError("Selection manifest and candidate file do not match")
    source_paths = dict(selection=report_path, candidates=candidates, labels=labels,
                        provenance=provenance, train=train, validation=validation, test=test)
    hashes = {name: digest_file(path) for name, path in source_paths.items()}
    if output.exists():
        previous = verify_dataset(output)
        if previous["source_sha256"] != hashes:
            raise ValueError("Dataset output already exists with different inputs")
        return output / "dataset.json"
    declared = read_json(provenance)
    if "labels_sha256" in declared and declared["labels_sha256"] != hashes["labels"]:
        raise ValueError("Label file checksum does not match its provenance")
    method = declared.get("reference_method")
    if not isinstance(method, dict) or not method:
        raise ValueError("A reference_method object is required")
    require_stress = declared.get("require_stress", False)
    if type(require_stress) is not bool:
        raise ValueError("require_stress must be boolean")
    units = {"energy": "eV", "forces": "eV/Angstrom"}
    if require_stress or "stress" in declared.get("units", {}):
        units["stress"] = "eV/Angstrom^3"
        if declared.get("stress_convention") != "tensile_positive_cauchy":
            raise ValueError("Declare tensile_positive_cauchy stress convention")
    if declared.get("units") != units:
        raise ValueError(f"Reference units must be {units}")
    requested = {}
    for frame in read_frames(candidates):
        key = frame["info"].get("candidate_id")
        if not isinstance(key, str) or key in requested:
            raise ValueError("Candidate file contains a missing or duplicate ID")
        requested[key] = structure_from_frame(frame)
    if not requested or list(requested) != [item["candidate_id"] for item in selection["selected"]]:
        raise ValueError("Candidate IDs do not match a nonempty selection")
    calculations = declared.get("calculations")
    if not isinstance(calculations, dict) or set(calculations) != set(requested):
        raise ValueError("Provenance must cover exactly the requested candidate IDs")
    accepted = {}
    for frame in read_frames(labels):
        key = frame["info"].get("candidate_id")
        if key not in requested or key in accepted:
            raise ValueError(f"Unexpected or repeated candidate ID: {key!r}")
        calc = calculations[key]
        evidence = calc.get("evidence") if isinstance(calc, dict) else None
        if (not isinstance(evidence, str) or not evidence.strip()
                or calc.get("electronic_converged") is not True):
            raise ValueError(f"Missing electronic convergence evidence for {key}")
        reference = _reference_frame(frame, external=True, require_stress=require_stress)
        if reference.stress is not None and "stress" not in units:
            raise ValueError(f"Missing stress convention and units for {key}")
        if not _same_geometry(requested[key], reference.structure):
            raise ValueError(f"Label geometry does not match candidate {key}")
        reference.structure = requested[key].copy()
        reference.structure.info["candidate_id"] = key
        accepted[key] = reference
    if set(accepted) != set(requested):
        raise ValueError("Label batch is incomplete")
    sets = {name: read_reference(source_paths[name], require_stress=require_stress)
            for name in ("train", "validation", "test")}
    # Require the same declared reference method when extending a managed snapshot.
    parent = Path(train).resolve().parent
    if Path(train).name == "train.extxyz" and (parent / "dataset.json").is_file():
        parent_manifest = verify_dataset(parent)
        if (parent_manifest["reference_method"] != method
                or any(hashes[name] != parent_manifest["files"][name]
                       for name in ("validation", "test"))):
            raise ValueError("Reference method and held-out snapshots must match the parent dataset")
    keys = {name: {_geometry_key(frame.structure) for frame in frames}
            for name, frames in sets.items()}
    new_keys = {_geometry_key(frame.structure) for frame in accepted.values()}
    if len(new_keys) != len(accepted) or new_keys & keys["train"]:
        raise ValueError("Selected labels repeat a geometry already present in the training data or batch")
    keys["train"].update(new_keys)
    if (keys["train"] & (keys["validation"] | keys["test"])
            or keys["validation"] & keys["test"]):
        raise ValueError("Reference geometry occurs in multiple data splits")
    sets["train"].extend(accepted[key] for key in requested)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".labels-", dir=output.parent) as work:
        staged = Path(work) / "dataset"
        staged.mkdir()
        for name, frames in sets.items():
            _write_reference(staged / f"{name}.extxyz", frames)
        atomic_dump_json({
            "schema_version": 1, "reference_method": method, "units": units,
            "require_stress": require_stress, "source_sha256": hashes,
            "files": {name: digest_file(staged / f"{name}.extxyz") for name in sets},
            "frame_counts": {name: len(frames) for name, frames in sets.items()},
            "label_provenance": calculations,
        }, staged / "dataset.json")
        staged.rename(output)
    return output / "dataset.json"
