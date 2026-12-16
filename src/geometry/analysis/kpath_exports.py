"""Additional k-path serializers; row lattices in angstrom, k fractions in B=2πA^-T."""

import csv
import io
import json
import numpy as np

EXTRA_FORMATS = {
    "vasp_opt": "VASP (KPOINTS_OPT, VASP >= 6.3)",
    "vasp_hybrid": "VASP (weighted SCF mesh + zero-weight path)",
    "qe_explicit": "Quantum ESPRESSO (K_POINTS crystal)",
    "qe_additional": "Quantum ESPRESSO (ADDITIONAL_K_POINTS crystal; EXX)",
}
FILENAMES = {
    "tdep": "infile.qpoints_dispersion",
    "vasp": "KPOINTS",
    "vasp_explicit": "KPOINTS_EXPLICIT",
    "vasp_opt": "KPOINTS_OPT",
    "vasp_hybrid": "KPOINTS_HYBRID",
    "qe": "kpath.in",
    "qe_explicit": "kpath_explicit.in",
    "qe_additional": "kpath_additional.in",
    "abacus": "KPT",
    "cp2k": "kpath.band",
    "castep": "kpath.cell",
    "siesta": "kpath.fdf",
    "phonopy": "band.conf",
    "phono3py": "band.conf",
    "wannier90": "kpath.win",
    "pyscf": "kpath_pyscf.py",
    "gpaw": "kpath_gpaw.py",
}

REQUIREMENTS = {
    "vasp_opt": "VASP >= 6.3; supply the normal SCF KPOINTS separately.",
    "vasp_hybrid": "API: scf_kpoints Nx4 and scf_lattice in the exported primitive basis required.",
    "qe_additional": "EXX additional points; supply the normal SCF K_POINTS separately.",
    "fleur": "Select atomkit-N and run each segment separately; enable output band mode.",
    "questaal": "Use --band~mq and rename syml.ext to your calculation extension.",
    "riper": "3D periodic cells only; insert the block into control.",
    "sisl": "Requires sisl; build_band_paths(parent) checks the parent lattice.",
    "dftk": "Julia/DFTK data script; match the model lattice before compute_bands.",
    "siesta": "BandPoints samples preserve jumps; retain plotting breaks separately.",
}

VALIDATION = {
    "vasp": "VASP 6.3.1: native coordinates checked in 3 Si cells.",
    "vasp_explicit": "VASP 6.3.1: native coordinates checked in 3 Si cells.",
    "vasp_opt": "VASP 6.3.1: native OPT coordinates checked in 3 Si cells.",
    "vasp_hybrid": "VASP 6.3.1: screened hybrid and zero path weights checked in 3 Si cells.",
    "siesta": "siesta-trunk-462: BandPoints coordinates checked in 2 Si cells.",
    "qe": "QE 7.5 interpolation routine checked; full pw.x not run.",
    "qe_explicit": "Numeric card checks; full pw.x not run.",
    "qe_additional": "Numeric zero-weight card checks; full pw.x/EXX not run.",
    "fleur": "Upstream XML schema 0.35 checked; native FLEUR not run.",
    "dftk": "ExplicitKpoints constructor source checked; Julia/DFTK runtime not run.",
}


def filename(key):
    """Function: Name an artifact. Args: key. Returns: filename. Usage: filename('qe')."""
    return FILENAMES.get(key, f"kpath.{key}")


def catalog(formats):
    """Function: Describe output contracts. Args: formats. Returns: records. Usage: catalog(formats)."""
    scripts = {"pyscf", "gpaw", "atk", "kwant", "kite", "wannierberri", "sisl", "dftk"}
    reference = {"tb2j", "deepks", "pymatgen", "west", "rescu"}
    return [
        {
            "key": key,
            "label": label,
            "filename": filename(key),
            "kind": (
                "script"
                if key in scripts
                else (
                    "reference"
                    if key in reference
                    else "data" if key in {"json", "csv"} else "native"
                )
            ),
            "validation": VALIDATION.get(
                key,
                (
                    "Regression checked; native runtime not run"
                    if key in EXTRA_FORMATS
                    else "Legacy exporter; not audited in this change"
                ),
            ),
            "requirements": REQUIREMENTS.get(key, "Use the exported primitive cell."),
            "requires_scf": key == "vasp_hybrid",
        }
        for key, label in formats.items()
    ]


def _render_mainline(ctx):
    """Function: Render a validated path. Args: context. Returns: text. Usage: render(ctx)."""
    key, points = ctx["format"], ctx["points"]
    if key in {"qe_explicit", "qe_additional"}:
        header = (
            "ADDITIONAL_K_POINTS crystal"
            if key == "qe_additional"
            else "K_POINTS crystal"
        )
        weight = 0 if key == "qe_additional" else 1
        return "\n".join(
            [header, str(len(points))]
            + [
                " ".join(format(float(v), ".17g") for v in point) + f" {weight}"
                for point in points
            ]
        )
    if key == "vasp_hybrid":
        if ctx["scf_kpoints"] is None or ctx["scf_lattice"] is None:
            raise ValueError("SCF weighted kpoints and their lattice are required.")
        scf = np.asarray(ctx["scf_kpoints"], dtype=float)
        lattice = np.asarray(ctx["scf_lattice"], dtype=float)
        if lattice.shape != (3, 3) or not np.allclose(
            lattice, ctx["lattice"], atol=1e-9, rtol=1e-9
        ):
            raise ValueError("SCF lattice must match the exported primitive cell.")
        if (
            scf.ndim != 2
            or scf.shape[1] != 4
            or not np.isfinite(scf).all()
            or np.any(scf[:, 3] < 0)
            or not np.any(scf[:, 3] > 0)
        ):
            raise ValueError(
                "SCF kpoints must be finite Nx4 with nonnegative weights and positive total weight."
            )
        rows = np.vstack([scf, np.column_stack([points, np.zeros(len(points))])])
        return "\n".join(
            [
                "Weighted SCF mesh and zero-weight band path",
                str(len(rows)),
                "Reciprocal",
            ]
            + [" ".join(format(float(v), ".17g") for v in row) for row in rows]
        )
    raise ValueError(f"Unsupported K-Path format '{key}'.")


EXTRA_FORMATS.update(
    {
        "fleur": "FLEUR (kpts.xml; separate segment lists)",
        "questaal": "Questaal (syml; --band~mq required)",
        "riper": "TURBOMOLE RIPER ($kpoints, recipr)",
        "sisl": "sisl (BandStructure Python script)",
        "dftk": "DFTK (ExplicitKpoints Julia data script)",
        "json": "Atomkit K-path JSON v1",
        "csv": "K-path CSV with basis metadata",
    }
)
FILENAMES.update(
    {
        "fleur": "kpts.xml",
        "questaal": "syml.ext",
        "riper": "kpath.control",
        "sisl": "kpath_sisl.py",
        "dftk": "kpath_dftk.jl",
        "json": "kpath.json",
        "csv": "kpath.csv",
    }
)


def exchange(ctx):
    """Function: Build portable path data. Args: context. Returns: dict. Usage: exchange(ctx)."""
    b = 2 * np.pi * np.linalg.inv(ctx["lattice"]).T
    cart = ctx["points"] @ b
    steps = np.linalg.norm(np.diff(cart, axis=0), axis=1)
    steps[ctx["breaks"]] = 0
    segments = [
        {
            "start_label": s["start_label"],
            "end_label": s["end_label"],
            "start_frac": s["start_frac"].tolist(),
            "end_frac": s["end_frac"].tolist(),
            "num_pts": s["num_pts"],
        }
        for s in ctx["segments_data"]
    ]
    return {
        "schema": "atomkit.kpath",
        "version": 1,
        "structure": ctx["structure"],
        "lattice_angstrom": ctx["lattice"].tolist(),
        "reciprocal_inv_angstrom": b.tolist(),
        "fractional": ctx["points"].tolist(),
        "cartesian_inv_angstrom": cart.tolist(),
        "distance_inv_angstrom": np.r_[0, np.cumsum(steps)].tolist(),
        "labels": ctx["labels"],
        "break_after": ctx["breaks"],
        "segments": segments,
        "kspacing_2pi_per_angstrom": ctx["kspacing"],
        "dimension": ctx["dimension"],
    }


def render(ctx):
    """Function: Render additional artifacts. Args: context. Returns: text. Usage: render(ctx)."""
    key = ctx["format"]
    if key in {"json", "csv"}:
        data = exchange(ctx)
        if key == "json":
            return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        stream = io.StringIO()
        stream.write(
            "# "
            + json.dumps(
                {
                    k: v
                    for k, v in data.items()
                    if k
                    not in {
                        "fractional",
                        "cartesian_inv_angstrom",
                        "distance_inv_angstrom",
                    }
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        writer = csv.writer(stream)
        writer.writerow(
            [
                "index",
                "label",
                "kx",
                "ky",
                "kz",
                "kx_inv_angstrom",
                "ky_inv_angstrom",
                "kz_inv_angstrom",
                "distance_inv_angstrom",
                "break_before",
            ]
        )
        for i, (frac, cart, dist) in enumerate(
            zip(
                data["fractional"],
                data["cartesian_inv_angstrom"],
                data["distance_inv_angstrom"],
            )
        ):
            writer.writerow(
                [
                    i,
                    data["labels"].get(i, ""),
                    *frac,
                    *cart,
                    dist,
                    int(i - 1 in data["break_after"]),
                ]
            )
        return stream.getvalue()
    segments = ctx["segments_data"]
    if key == "fleur":
        import xml.etree.ElementTree as ET

        root = ET.Element("kPointLists")
        for i, seg in enumerate(segments):
            node = ET.SubElement(
                root,
                "kPointList",
                name=f"atomkit-{i + 1}",
                count=str(seg["num_pts"]),
                type="path",
            )
            for j, point in enumerate(
                np.linspace(seg["start_frac"], seg["end_frac"], seg["num_pts"])
            ):
                attrs = {"weight": "1"}
                if j == 0:
                    attrs["label"] = seg["start_label"]
                if j == seg["num_pts"] - 1:
                    attrs["label"] = seg["end_label"]
                ET.SubElement(node, "kPoint", **attrs).text = " ".join(
                    format(float(v), ".17g") for v in point
                )
        ET.indent(root)
        return (
            "<!-- Select atomkit-N in kPointListSelection; run each segment separately. -->\n"
            + ET.tostring(root, encoding="unicode")
        )
    if key in {"questaal", "riper"}:
        if key == "riper" and ctx["dimension"] != 3:
            raise ValueError("RIPER export currently requires a 3D periodic cell.")
        lines = (
            [
                "# Crystal coordinates: use lmf --band~mq; rename ext to calculation extension"
            ]
            if key == "questaal"
            else ["$kpoints", f"  kptlines {len(segments)}"]
        )
        for seg in segments:
            coords = " ".join(
                format(float(v), ".17g")
                for v in np.r_[seg["start_frac"], seg["end_frac"]]
            )
            lines.append(
                f"{seg['num_pts']} {coords}"
                if key == "questaal"
                else f"  recipr {coords} {seg['num_pts']}"
            )
        lines.append("0" if key == "questaal" else "$end")
        return "\n".join(lines)
    if key == "sisl":
        # Independent BandStructure objects preserve branch boundaries and exact counts.
        specs = [
            {
                "points": [s["start_frac"].tolist(), s["end_frac"].tolist()],
                "divisions": s["num_pts"] - 1,
                "names": [s["start_label"], s["end_label"]],
            }
            for s in segments
        ]
        return (
            "import numpy as np\nimport sisl\n\nLATTICE_ANGSTROM = "
            + repr(ctx["lattice"].tolist())
            + "\nSEGMENTS = "
            + repr(specs)
            + "\n\ndef build_band_paths(parent):\n"
            "    if not np.allclose(parent.cell, LATTICE_ANGSTROM, atol=1e-9, rtol=1e-9):\n"
            "        raise ValueError('Parent cell must match exported primitive lattice')\n"
            "    return [sisl.BandStructure(parent, s['points'], [s['divisions']], names=s['names']) for s in SEGMENTS]\n"
        )
    if key == "dftk":
        # Data script: no SCF/band solver invoked without a user-supplied model.
        blocks = [
            np.linspace(s["start_frac"], s["end_frac"], s["num_pts"]).tolist()
            for s in segments
        ]
        return (
            "using DFTK\n# Fractional reciprocal coordinates; independent segment grids.\n"
            "# Match your model lattice (bohr, column vectors) to lattice_angstrom before use.\n"
            "lattice_angstrom = " + repr(ctx["lattice"].tolist()) + "\n"
            "segment_labels = "
            + json.dumps(
                [[seg["start_label"], seg["end_label"]] for seg in segments],
                ensure_ascii=False,
            )
            + "\n"
            "segment_points = " + repr(blocks) + "\n"
            "segment_kgrids = [DFTK.ExplicitKpoints(points) for points in segment_points]\n"
            "# compute_bands(scfres, segment_kgrids[i]; ...) after checking the model cell.\n"
        )
    return _render_mainline(ctx)
