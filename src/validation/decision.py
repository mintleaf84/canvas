"""Application-specific evidence selection and independent numerical status."""

import re


def relevant(application, key):
    """Only compare properties relevant to the requested use."""
    if key in {"energy_eV_atom", "equilibrium_energy_eV_atom"}:
        return False
    if application == "general":
        return True
    lattice = {
        "equilibrium_volume_A3_atom",
        "equilibrium_a_A",
        "equilibrium_b_A",
        "equilibrium_c_A",
        "cohesive_eV_atom",
    }
    families = {
        "relax": lattice | {"a_A", "b_A", "c_A", "volume_A3_atom"},
        "crystor": lattice | {"relative_energy_meV_atom"},
        "eos": lattice | {"bulk_modulus_GPa"},
        "elastic": {"min_stiffness_GPa", "universal_anisotropy", "bulk_modulus_GPa"},
        "defect": {"formation_eV", "binding_eV", "migration_eV"},
        "surface": {
            "surface_J_m2",
            "surface_sum_J_m2",
            "adhesion_J_m2",
            "interface_J_m2",
            "gsfe_mJ_m2",
            "clean_cleavage_J_m2",
        },
        "fracture": {"clean_cleavage_J_m2", "solute_cleavage_J_m2"},
        "gsfe": {"gsfe_mJ_m2"},
        "md": {
            "density_g_cm3",
            "diffusion_cm2_s",
            "rdf",
            "msd_A2",
            "vdos",
            "rdf_peak_A",
            "rdf_peak_height",
            "liquid_coordination",
        },
        "qha": {
            "alpha_L_K_inv",
            "alpha_V_K_inv",
            "Cp_J_mol_atom_K",
            "Cv_J_mol_atom_K",
            "B_T_GPa",
        },
        "phonon": {"dos_peak_THz"},
    }
    if application == "elastic" and re.fullmatch(r"C[1-6][1-6]_GPa", key):
        return True
    return key in families[application] or (
        application == "phonon" and key.startswith("gamma_")
    )


def evidence(result, p, folder):
    """Report separate reference, domain, stability and convergence evidence."""
    rows = result["reliability"] = {}
    app = p["application"]
    for name, item in result["series"].items():
        targets = [
            r
            for r in result["comparisons"]
            if r["model"] == name and relevant(app, r["key"])
        ]
        statuses = [r["status"] for r in targets]
        checks = result["screens"].get(name, {})
        stable = []
        if "positive_definite" in checks:
            stable.append(checks["positive_definite"])
        if "negative_gamma_modes" in checks:
            stable.append(not checks["negative_gamma_modes"])
        if "bands" in item:
            stable.append(not item["bands"]["negative_modes"])
        if "dos" in item:
            stable.append(item["dos"]["stable"])
        ambiguous = sum(
            r["ambiguous"] for r in item.get("bands", {}).get("matches", [])
        )
        if app in ("phonon", "general"):
            if ambiguous:
                statuses.append("ambiguous")
            if "bands_THz" in result["errors"][name]:
                value = result["errors"][name]["bands_THz"]["rmse"]
                statuses.append(
                    "pass" if value <= p["frequency_tolerance"] else "outside"
                )
        reference = next(
            (
                s
                for s in ("ambiguous", "unavailable", "outside", "pass")
                if s in statuses
            ),
            "no_reference",
        )
        domain = [v["within"] for v in item["domain"].values()]
        rows[name] = dict(
            reference=reference,
            ambiguous_points=ambiguous,
            domain=(
                "outside"
                if False in domain
                else (
                    "unknown"
                    if None in domain
                    else "within" if domain else "not_checked"
                )
            ),
            stability=(
                "not_checked" if not stable else "pass" if all(stable) else "failed"
            ),
            convergence=item.get("convergence", {}).get("status", "not_checked"),
            milliseconds=item.get("performance", {}).get("milliseconds"),
        )
    with (folder / "reliability.dat").open("w") as stream:
        print(
            "# model reference ambiguous_points domain stability convergence milliseconds",
            file=stream,
        )
        for name, row in rows.items():
            print(name, *row.values(), file=stream)
