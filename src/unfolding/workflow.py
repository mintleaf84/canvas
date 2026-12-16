"""Shared entry point for unfolding from a structure and interatomic potential."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from canvas.unfolding.result import UnfoldingResult
from canvas.unfolding.schema import (
    TASK_ALIASES, TASK_NAME, UNFOLDING_ALIASES,
    phonon_extraction_params, resolve_unfolding_params, restore_legacy_unfolding_matrix,
)


def unfolding_disabled(task: str, params: Mapping[str, Any]) -> bool:
    """Identify a disabled unfolding task before loading its potential."""
    if task not in (TASK_NAME, *TASK_ALIASES):
        return False
    return not resolve_unfolding_params(params)["unfold_band"]


def _label_workflow_replicas(struct: Structure, translations: np.ndarray) -> None:
    """Give translated copies identities while retaining each home-cell ID."""
    atom_ids = struct.site_properties.get("workflow_atom_id")
    if atom_ids is None:
        return
    names = [str(value) for value in atom_ids]
    used = set(names)
    if len(used) == len(names):
        return
    for index in np.flatnonzero(np.any(np.abs(translations) > 1e-8, axis=1)):
        name = f"{names[index]}@{index + 1}"
        while name in used:
            name += "@"
        names[index] = name
        used.add(name)
    struct.add_site_property("workflow_atom_id", names)


def run_unfolding(
    struct: Structure,
    potential: Optional[BasePotential],
    params: Mapping[str, Any],
    *,
    standalone: bool = False,
) -> Optional[UnfoldingResult]:
    """Extract IFC2 and unfold it, or skip the task when explicitly disabled."""
    from canvas.core.builder import StructureBuilder
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine

    params = restore_legacy_unfolding_matrix(params, params.get("__config_sources__"))
    params = {str(key).strip().lower(): value for key, value in params.items()
              if key != "__config_sources__"}
    unfolding = resolve_unfolding_params(params)
    if not unfolding["unfold_band"]:
        return None

    supplied = {UNFOLDING_ALIASES.get(key, key) for key in params}
    # Historical supercell aliases describe the single legacy IFC cell. The
    # canonical key opts into a separate periodic motif and IFC sampling cell.
    independent_motif = "unfold_supercell" in params
    if independent_motif or "ifc_supercell" in params or standalone:
        phonon_params = phonon_extraction_params(params)
        if standalone and not independent_motif and "ifc_supercell" not in params:
            phonon_params["supercell_matrix"] = unfolding["unfold_supercell"]
    else:
        phonon_params = dict(params)
        if "unfold_supercell" in supplied:
            phonon_params["supercell_matrix"] = unfolding["unfold_supercell"]
        if "asr_type" in supplied or "enforce_asr" in supplied:
            phonon_params["asr_type"] = phonon_extraction_params(params)["asr_type"]

    mode = unfolding["relax_mode"] if "relax_mode" in supplied else None
    if "auto_relax" in supplied:
        phonon_params["auto_relax"] = unfolding["auto_relax"]
    if mode == "clamped":
        phonon_params["auto_relax"] = False
    elif mode:
        phonon_params["_unfolding_relax_mode"] = mode
    if "max_iters" in supplied:
        phonon_params["_unfolding_relax_steps"] = unfolding["max_iters"]

    path = unfolding["qpath_segments"]
    automatic_path = "auto_kpath" in supplied and unfolding["auto_kpath"] and not path
    if path:
        phonon_params["qpath_segments"] = path
    if "auto_kpath" in supplied:
        phonon_params["auto_kpath"] = automatic_path

    phonon = PhononEngine(struct, potential, phonon_params)
    reference = None
    if independent_motif:
        # Relax the pristine host before replication so the motif and host
        # remain commensurate even when relaxing the lattice vectors.
        if phonon.auto_relax and not phonon.params["input_fc_file"]:
            phonon._pre_relax()
        reference = phonon.primitive
        if automatic_path:
            path = phonon._standardized_qpath
        motif, _, translations = StructureBuilder.make_supercell(reference, unfolding["unfold_supercell"])
        _label_workflow_replicas(motif, translations)
        phonon = PhononEngine(motif, potential, {**phonon_params, "auto_relax": False, "auto_kpath": False})

    fc_data = phonon.extract_ifc()
    _label_workflow_replicas(fc_data.supercell, fc_data.r_lattice_shifts)
    if automatic_path and not independent_motif:
        path = phonon._standardized_qpath

    engine = PhononUnfoldingEngine(fc_data, params, reference_primitive=reference)
    if automatic_path:
        engine._generated_qpath = path
        return engine.run()
    return engine.run(path_definition=path)
