"""Label selected periodic configurations using a local VASP executable."""

import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from canvas.core.structure import write_poscar
from canvas.io.checkpoint import atomic_dump_json
from canvas.io.extxyz import read_frames
from canvas.workflow.artifacts import digest_file
from canvas.workflow.schema import read_json

from .labeling import ReferenceFrame, _write_reference, structure_from_frame


def _read_static_labels(job, structure, order):
    """Read one converged static result and restore candidate atom order."""
    outcar = (job / "OUTCAR").read_text(encoding="utf-8")
    if "EDIFF is reached" not in outcar or "General timing and accounting" not in outcar:
        raise ValueError(f"{job}: VASP did not report SCF convergence and completion")
    root = ET.parse(job / "vasprun.xml").getroot()
    calculations = root.findall("calculation")
    if len(calculations) != 1:
        raise ValueError(f"{job}: expected exactly one static VASP calculation")
    calc = calculations[0]

    def rows(path):
        return np.array([list(map(float, node.text.split())) for node in calc.findall(path)])

    cell = rows('structure/crystal/varray[@name="basis"]/v')
    positions = rows('structure/varray[@name="positions"]/v')
    forces = rows('varray[@name="forces"]/v')
    energy = float(calc.findtext('energy/i[@name="e_fr_energy"]'))
    elements = [node.findtext("c", default="").strip()
                for node in root.findall('atominfo/array[@name="atoms"]/set/rc')]
    shape = (structure.num_atoms, 3)
    if (elements != [structure.elements[i] for i in order] or cell.shape != (3, 3)
            or positions.shape != shape or forces.shape != shape
            or not np.isfinite(forces).all() or not np.isfinite(energy)
            or not np.allclose(cell, structure.lattice, rtol=0, atol=1e-7)):
        raise ValueError(f"{job}: invalid labels or mismatched VASP geometry")
    delta = positions - structure.frac_coords[order]
    if not np.allclose(delta - np.rint(delta), 0, rtol=0, atol=1e-7):
        raise ValueError(f"{job}: VASP positions differ from the requested configuration")
    restored = np.empty_like(forces)
    restored[order] = forces
    return ReferenceFrame(structure, energy, restored)


def _job_inputs(job):
    return {name: digest_file(job / name) for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")}


def _prepare_attempt(job):
    # Keep the failed attempt and its logs at a unique sibling path.
    if job.exists():
        index = 0
        while job.with_name(f"{job.name}.failed_{index:03d}").exists():
            index += 1
        job.rename(job.with_name(f"{job.name}.failed_{index:03d}"))
    job.mkdir()


def label_selected(selection_dir, config_path, output_dir, *, resume=False,
                   base_dir=None, validate_only=False):
    """Run one static single-point job per selected frame and export reference labels.

    Supply explicit local vasp_std, INCAR, KPOINTS and POTCAR paths. The POTCAR
    dataset order must match CANVAS POSCAR species order. Failed jobs retain
    their logs. On explicit resume, verified completed jobs are reused.
    A complete batch is indicated by provenance.json. Run one writer per
    output directory.
    """
    selection_dir = Path(selection_dir).resolve()
    output = Path(output_dir).resolve()
    if isinstance(config_path, dict):
        config = config_path
        base = Path.cwd() if base_dir is None else Path(base_dir).resolve()
    else:
        config_path = Path(config_path).resolve()
        config = read_json(config_path)
        base = config_path.parent
    required = {"executable", "incar", "kpoints", "potcar"}
    if not isinstance(config, dict) or not required <= config.keys() or (
        config.keys() - required - {"timeout_seconds"}
    ):
        raise ValueError("VASP labeling requires executable, incar, kpoints and potcar")
    inputs = {key: (base / Path(config[key]).expanduser()).resolve(strict=True)
              for key in sorted(required)}
    if any(not path.is_file() for path in inputs.values()):
        raise ValueError("VASP inputs must be regular files")
    timeout = config.get("timeout_seconds", 120)
    if type(timeout) is not int or timeout < 1:
        raise ValueError("timeout_seconds must be a positive integer")
    incar = inputs["incar"].read_bytes()
    settings = {}
    for line in incar.decode("utf-8").splitlines():
        clean = line.split("!", 1)[0].split("#", 1)[0]
        for token in clean.split(";"):
            if "=" in token:
                key, value = token.split("=", 1)
                settings[key.strip().upper()] = value.strip()
    if settings.get("NSW") != "0" or settings.get("IBRION") != "-1":
        raise ValueError("Static labeling requires explicit NSW = 0 and IBRION = -1")
    potcar = inputs["potcar"].read_bytes()
    species = [match.decode().split("_")[0] for match in
               re.findall(rb"(?m)^\s*TITEL\s*=\s*\S+\s+(\S+)", potcar)]
    report = read_json(selection_dir / "selection.json")
    candidates = selection_dir / "candidates.extxyz"
    if report.get("schema_version") != 1 or digest_file(candidates) != report["candidates_sha256"]:
        raise ValueError("Selection manifest and candidate file do not match")
    frames = list(read_frames(candidates))
    ids = [frame["info"].get("candidate_id") for frame in frames]
    if (not ids or any(not isinstance(key, str) or not key for key in ids)
            or len(set(ids)) != len(ids)
            or ids != [row["candidate_id"] for row in report["selected"]]):
        raise ValueError("Candidate IDs do not match a nonempty selection")
    structures = [structure_from_frame(frame) for frame in frames]
    if any(not all(structure.pbc) or structure.species != species for structure in structures):
        raise ValueError("VASP labeling requires 3D periodic candidates matching POTCAR species order")
    kpoints = inputs["kpoints"].read_bytes()
    hashes = {key: digest_file(path) for key, path in inputs.items()}
    identity = {"schema_version": 1, "selection_sha256": digest_file(selection_dir / "selection.json"),
                "candidates_sha256": report["candidates_sha256"], "input_sha256": hashes,
                "candidate_ids": ids}
    if validate_only:
        return None
    state_path = output / "labeling_state.json"
    if resume and state_path.is_file():
        state = read_json(state_path)
        if state["identity"] != identity:
            raise ValueError("VASP resume inputs do not match the original batch")
    else:
        if resume and output.is_dir():
            if any(output.iterdir()):
                raise ValueError("Existing VASP output has no labeling_state.json to resume")
        else:
            output.mkdir(parents=True, exist_ok=False)
        state = {"identity": identity, "completed": {}}
        atomic_dump_json(state, state_path)
    completed = state["completed"]
    if completed.keys() - set(ids):
        raise ValueError("VASP resume state contains unknown candidate IDs")

    # Verify every completed job before launching any further jobs.
    verified = {}
    for index, (key, structure) in enumerate(zip(ids, structures)):
        job = output / f"job_{index:04d}"
        order = [i for element in structure.species for i, value in enumerate(structure.elements)
                 if value == element]
        if key in completed:
            receipt = completed[key]
            if (_job_inputs(job) != receipt["job_inputs"]
                    or digest_file(job / "OUTCAR") != receipt["outcar_sha256"]
                    or digest_file(job / "vasprun.xml") != receipt["vasprun_sha256"]):
                raise ValueError(f"{job}: completed VASP job checksum mismatch")
            verified[key] = _read_static_labels(job, structure, order)

    references, receipts = [], {}
    for index, (key, structure) in enumerate(zip(ids, structures)):
        job = output / f"job_{index:04d}"
        if key in verified:
            reference = verified[key]
        else:
            _prepare_attempt(job)
            write_poscar(structure, job / "POSCAR")
            (job / "INCAR").write_bytes(incar)
            (job / "KPOINTS").write_bytes(kpoints)
            (job / "POTCAR").symlink_to(inputs["potcar"])
            job_inputs = _job_inputs(job)
            if any(job_inputs[name.upper()] != hashes[name] for name in ("incar", "kpoints", "potcar")):
                raise ValueError(f"{job}: VASP input changed while staging")
            order = [i for element in structure.species for i, value in enumerate(structure.elements)
                     if value == element]
            with (job / "vasp.log").open("wb") as stream:
                subprocess.run([str(inputs["executable"])], cwd=job, stdout=stream,
                               stderr=subprocess.STDOUT, check=True, timeout=timeout,
                               env=dict(os.environ, OMP_NUM_THREADS="1"))
            if _job_inputs(job) != job_inputs or digest_file(inputs["executable"]) != hashes["executable"]:
                raise ValueError(f"{job}: VASP inputs changed during execution")
            reference = _read_static_labels(job, structure, order)
            completed[key] = {"job_inputs": job_inputs,
                              "outcar_sha256": digest_file(job / "OUTCAR"),
                              "vasprun_sha256": digest_file(job / "vasprun.xml")}
            atomic_dump_json(state, state_path)
        reference.structure.info["candidate_id"] = key
        references.append(reference)
        receipts[key] = {"electronic_converged": True,
                         "evidence": str(job / "OUTCAR"),
                         "outcar_sha256": completed[key]["outcar_sha256"],
                         "vasprun_sha256": completed[key]["vasprun_sha256"]}
    with TemporaryDirectory(dir=output) as staged:
        labels = Path(staged) / "labels.extxyz"
        _write_reference(labels, references)
        labels.replace(output / "labels.extxyz")
    atomic_dump_json({
        "reference_method": {"code": "VASP", "input_sha256": hashes,
                             "energy_field": "e_fr_energy"},
        "units": {"energy": "eV", "forces": "eV/Angstrom"},
        "calculations": receipts,
        "labels_sha256": digest_file(output / "labels.extxyz"),
    }, output / "provenance.json")
    return output / "labels.extxyz"
