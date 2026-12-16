"""Representative native CANVAS examples covering every discovered task."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from _common import load_checkout

load_checkout()

from canvas.core.structure import Structure


def diamond(element="C", lattice_constant=3.567):
    """Construct a two-atom primitive diamond lattice with row vectors."""
    lattice = (
        np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * lattice_constant
    )
    return Structure(lattice, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], [element] * 2)


def graphene():
    """Construct a flat graphene primitive with nonperiodic z vacuum."""
    lattice_constant = 2.46
    lattice = [
        [lattice_constant, 0.0, 0.0],
        [-lattice_constant / 2, np.sqrt(3) * lattice_constant / 2, 0.0],
        [0.0, 0.0, 15.0],
    ]
    return Structure(
        lattice, [[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]], ["C", "C"], pbc_dimension=2
    )


def manifest(task, folder, *, dimension=3, **parameters):
    """Build a native task manifest without introducing example-only fields."""
    parameters["output_prefix"] = f"../../benchmark/example_outputs/{folder}/{task}"
    return {
        "schema_version": "1.0",
        "system": {
            "task_type": task,
            "input_structure": "initial.POSCAR",
            "pbc_dimension": dimension,
            "resume_calc": False,
        },
        "potential": {
            "potential_type": "mace",
            "potential_file": "../../models/mace_model.model",
            "dataset_type": "omat_pbe",
            "compute_device": "cpu",
            "tensor_dtype": "float64",
        },
        task: parameters,
    }


def source(title, doi=None, url=None, **metadata):
    """Record bibliographic provenance without copying publication text."""
    record = {"title": title, "url": url or f"https://doi.org/{doi}", **metadata}
    if doi:
        record["doi"] = doi
    return record


def reference(description, conditions, sources, observables):
    """Declare fixed experimental inputs, independently of calculated results."""
    return {
        "reference_version": "1.0",
        "description": description,
        "comparison_conditions": conditions,
        "sources": sources,
        "observables": observables,
    }


def shomate_reference(element, coefficients, upper_temperature):
    """Tabulate the published solid-phase NIST Shomate heat capacity."""
    identifiers = {"Al": "C7429905", "Si": "C7440213"}
    citation = source(
        "NIST Chemistry WebBook: solid-phase heat capacity",
        url=f"https://webbook.nist.gov/cgi/cbook.cgi?ID={identifiers[element]}&Mask=2",
        authors="Chase, M. W., Jr. (1998), NIST-JANAF Thermochemical Tables",
        shomate_coefficients_A_to_E=list(coefficients),
        validity_temperature_k=[298.0, upper_temperature],
        pressure_bar=1.0,
    )
    observables = []
    for temperature in (300.0, 400.0, 500.0, 600.0, 700.0, 800.0):
        reduced = temperature / 1000.0
        a, b, c, d, e = coefficients
        value = a + b * reduced + c * reduced**2 + d * reduced**3 + e / reduced**2
        observables.append(
            {
                "property": "cp",
                "temperature_k": temperature,
                "value": value,
                "unit": "J/mol-atom/K",
                "source_index": 0,
            }
        )
    return reference(
        f"Constant-pressure heat capacity of solid {element}",
        "Compare QHA Cp per mole of atoms with the NIST total solid Cp at 1 bar. "
        "QHA uses harmonic phonons at changing volume; electronic and explicit "
        "anharmonic contributions are not added or fitted to experiment.",
        [citation],
        observables,
    )


def build_catalog():
    """Return complementary cases covering every discovered calculation task."""
    cases = []

    def add(folder, config, structure, experimental, notes=""):
        cases.append(
            {
                "folder": folder,
                "name": "input",
                "scripts": [],
                "config": config,
                "structures": {"initial.POSCAR": structure},
                "reference": experimental,
                "notes": notes,
            }
        )

    add(
        "single_point_Ar",
        {
            "schema_version": "1.0",
            "system": {
                "task_type": "single_point", "input_structure": "initial.POSCAR",
                "output_prefix": "../../benchmark/example_outputs/single_point_Ar/run",
            },
            "potential": {
                "potential_type": "lj", "lj_epsilon": 0.01032,
                "lj_sigma": 3.405, "lj_cutoff": 5.5,
            },
            "single_point": {},
        },
        Structure(np.eye(3) * 15., [[.1, .1, .1], [.35, .1, .1]], ["Ar", "Ar"]),
        {
            "reference_version": "1.0", "reference_kind": "validation_plan",
            "description": "Analytical shifted Lennard–Jones pair at 3.75 Å",
            "comparison_conditions": "One interacting pair with no other image in the cutoff.",
            "checks": [
                "Compare E with 4 ε [(σ/r)^12 − (σ/r)^6] minus its value at 5.5 Å.",
                "Forces are equal and opposite.",
            ],
        },
        "Verify potential energy, forces, and stress for a single interacting pair.",
    )

    elastic_source = source(
        "Elastic Moduli of Diamond as a Function of Pressure and Temperature",
        doi="10.1063/1.1661636",
        authors="H. J. McSkimin and P. Andreatch (1972)",
        metadata_url="https://api.crossref.org/works/10.1063/1.1661636",
        temperature_k=298.15,
        pressure_atm=1.0,
        measurement="ultrasonic adiabatic stiffness",
    )
    add(
        "eos_diamond",
        manifest(
            "eos",
            "eos_diamond",
            eos_model="vinet",
            strain_range=0.10,
            num_points=11,
            relax_atoms=True,
            force_tol=1e-3,
            max_iters=100,
            pressure_eval_gpa=[0.0, 5.0, 10.0, 20.0],
        ),
        diamond(),
        reference(
            "Diamond isothermal bulk modulus",
            "Static 0 K EOS B0 is compared with a room-temperature isothermal "
            "experimental benchmark. Vibrational/thermal corrections are not "
            "included, so the printed difference is a model comparison.",
            [
                source(
                    "Properties of diamond under hydrostatic pressures up to 140 GPa",
                    doi="10.1038/nmat831",
                    authors="F. Occelli, P. Loubeyre and R. LeToullec (2003)",
                    benchmark_url="https://www.esrf.fr/news/spotlight/spotlight25nanorods/index_html",
                    measurement="hydrostatic diffraction EOS",
                    conditions="room temperature",
                )
            ],
            [
                {
                    "property": "b0",
                    "value": 446.0,
                    "uncertainty": 3.0,
                    "unit": "GPa",
                    "source_index": 0,
                    "note": "446(3) GPa benchmark as quoted by ESRF.",
                }
            ],
        ),
    )

    add(
        "soec_diamond",
        manifest(
            "soec",
            "soec_diamond",
            lattice_dim="3d",
            soec_method="stress",
            strain_range=0.01,
            num_points=5,
            relax_atoms=True,
            auto_relax=True,
            force_tol=1e-4,
        ),
        diamond(),
        reference(
            "Diamond cubic elastic stiffnesses",
            "Static athermal stiffnesses are compared with adiabatic ultrasound "
            "data at 298.15 K and 1 atm. Thermal and adiabatic/isothermal "
            "differences are not silently corrected.",
            [elastic_source],
            [
                {
                    "property": name,
                    "value": value,
                    "uncertainty": uncertainty,
                    "unit": "GPa",
                    "source_index": 0,
                    "temperature_k": 298.15,
                }
                for name, value, uncertainty in [
                    ("c11", 1079.0, 5.0),
                    ("c12", 124.0, 5.0),
                    ("c44", 578.0, 2.0),
                ]
            ],
        ),
    )

    add(
        "soec_graphene",
        manifest(
            "soec",
            "soec_graphene",
            dimension=2,
            lattice_dim="2d",
            soec_method="stress",
            strain_range=0.01,
            num_points=5,
            relax_atoms=True,
            auto_relax=True,
            force_tol=1e-4,
        ),
        graphene(),
        reference(
            "Monolayer graphene in-plane Young modulus",
            "Compare the mean static in-plane Young modulus of a flat periodic "
            "sheet with the membrane modulus inferred from suspended-sheet "
            "AFM indentation. No assumed sheet thickness or C11 substitution is used.",
            [
                source(
                    "Measurement of the Elastic Properties and Intrinsic Strength of Monolayer Graphene",
                    doi="10.1126/science.1157996",
                    url="https://pubmed.ncbi.nlm.nih.gov/18635798/",
                    authors="C. Lee, X. Wei, J. W. Kysar and J. Hone (2008)",
                    measurement="AFM nanoindentation of suspended monolayer membranes",
                )
            ],
            [
                {
                    "property": "youngs_2d_mean",
                    "value": 340.0,
                    "unit": "N/m",
                    "source_index": 0,
                }
            ],
        ),
    )

    relaxation = {
        "id": "relax",
        "config": manifest(
            "relax",
            "phonon_Si",
            relax_mode="both",
            force_tol=1e-4,
            stress_tol=0.01,
            relax_steps=150,
        ),
    }
    phonon = {
        "id": "phonon",
        "structure_from": "relax",
        "config": manifest(
            "phonon",
            "phonon_Si",
            supercell_matrix=[3, 3, 3],
            finite_disp=0.01,
            asr_type="simple",
            qpoint_mesh=[16, 16, 16],
            smearing_method="tetrahedron",
            auto_relax=False,
            hermitian_tol=0.05,
            qpath_spacing=0.02,
            calculate_velocity=False,
        ),
    }
    add(
        "phonon_Si",
        {"example_version": "1.0", "jobs": [relaxation, phonon]},
        diamond("Si", 5.43),
        reference(
            "Silicon zone-centre Raman optical phonon",
            "The mean of the three Gamma optical branches of the relaxed "
            "two-atom primitive is compared in cm^-1 with a 300 K Raman line. "
            "The harmonic calculation does not include a finite-temperature line shift.",
            [
                source(
                    "Raman Scattering by Silicon and Germanium",
                    doi="10.1103/PhysRev.155.712",
                    authors="J. H. Parker, Jr., D. W. Feldman and M. Ashkin (1967)",
                    temperature_k=300.0,
                    measurement="first-order Raman scattering",
                )
            ],
            [
                {
                    "property": "gamma_optical_cm1",
                    "job": "phonon",
                    "value": 520.2,
                    "uncertainty": 0.5,
                    "unit": "cm^-1",
                    "temperature_k": 300.0,
                    "source_index": 0,
                }
            ],
        ),
    )

    for element, coefficients, upper_temperature in (
        ("Si", (22.81719, 3.899510, -0.082885, 0.042111, -0.354063), 1685.0),
        ("Al", (28.08920, -5.414849, 8.560423, 3.427370, -0.277375), 933.0),
    ):
        folder = f"qha_{element}"
        structure = (
            diamond("Si", 5.43)
            if element == "Si"
            else Structure(
                np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]) * 4.05,
                [[0.0, 0.0, 0.0]],
                ["Al"],
            )
        )
        add(
            folder,
            manifest(
                "qha",
                folder,
                eos_model="bm3",
                strain_range=0.07,
                num_volumes=9,
                relax_atoms=True,
                force_tol=1e-3,
                finite_disp=0.01,
                supercell_matrix=[4, 4, 4],
                qpoint_mesh=[16, 16, 16],
                temp_min=0.0,
                temp_max=800.0,
                temp_step=10.0,
            ),
            structure,
            shomate_reference(element, coefficients, upper_temperature),
            "Semiconductor and metal provide distinct experimental heat-capacity checks. "
            "Supercell, mesh and volume-window convergence must be assessed for research.",
        )
    # Supplemental cases preserve one native example for every CLI task.
    supplemental = Path(__file__).with_name("_additional_catalog.json")
    for case in json.loads(supplemental.read_text()):
        cases.append({**case, "structures": {}})
    for case in cases:
        jobs = case["config"].get("jobs", [{"config": case["config"]}])
        for job in jobs:
            job["config"].setdefault(
                "execution",
                {
                    "cpu_threads": None,
                    "num_workers": 1,
                    "inference_batch": 1,
                },
            )
    return cases
