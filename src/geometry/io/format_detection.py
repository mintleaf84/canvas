"""Conservative structure format identification, shared by files and HTTP text."""

from pathlib import Path
import json
import re


def infer(filename, format_arg=None, original_filename=None, content=None):
    """Function: Resolve explicit format, clear name/signature, then unique suffix.

    Args: filename: Real path. format_arg: Optional explicit format.
        original_filename: Uploaded source name. content: Optional supplied text.
    Returns: Canonical protocol or accepted legacy alias; unknown suffixes reject.
    Usage: infer(path, original_filename='run.out').
    """
    if format_arg and format_arg.strip().lower() != "auto":
        return format_arg.strip().lower()
    path = Path(original_filename or filename)
    name, suffix = path.name.lower(), path.suffix.lower()
    names = {
        "poscar": "vasp",
        "contcar": "vasp",
        "stru": "abacus",
        "outcar": "vasp-out",
        "xdatcar": "xdatcar",
        "vasprun.xml": "vasp-xml",
        "fort.34": "crystal-fort34",
        "geometry.in": "fhi-aims",
        "geometry.in.next_step": "fhi-aims",
        "elk.in": "elk",
        "symt.inp": "rspt",
        "lat.in": "atat",
        "str.out": "atat",
        "inp.xml": "fleur-xml",
        "inpgen.in": "fleur",
    }
    if name in names:
        return names[name]
    for prefix in ("poscar", "contcar", "xdatcar", "outcar"):
        if name.startswith(prefix + "."):
            return names[prefix]
    if name.endswith("_hist.nc"):
        return "abinit-hist"
    supplied_text = content is not None
    if content is None and Path(filename).is_file():
        with open(filename, "rb") as stream:
            content = stream.read(65536).decode("utf-8", errors="replace")
    text = content or ""
    lower = text.lower()
    if suffix == ".json" or lower.lstrip().startswith("{"):
        try:
            # JSON databases may be larger than the signature sample.
            data = json.loads(text if supplied_text else Path(filename).read_text())
        except (ValueError, OSError) as exc:
            raise ValueError(
                "Unrecognized JSON structure; specify a valid supported schema."
            ) from exc
        if isinstance(data, dict) and {"ids", "nextid"} <= data.keys():
            return "ase-json"
        if isinstance(data, dict) and {"lattice_vectors", "elements"} <= data.keys():
            return "json"
        raise ValueError("Unrecognized JSON structure schema.")
    if re.search(r"<(?:\w+:)?modeling(?:\s|>)", text):
        return "vasp-xml"
    if re.search(r"<fleurInput(?:\s|/|>)", text):
        return "fleur-xml"
    if "<input" in text and "<structure" in text:
        return "exciting"
    if "<XSD" in text:
        return "xsd"
    if "_atom_site_moment." in lower or "_atom_site_moment_" in lower:
        return "mcif"
    if "_atom_site.cartn_x" in lower and "_atom_site.type_symbol" in lower:
        return "mmcif"
    if lower.lstrip().startswith("item: timestep"):
        return "lammps-dump"
    if re.search(r"^\s*\d+\s+atoms\s*$", lower, re.M) and re.search(
        r"^\s*atoms(?:\s*#.*)?$", lower, re.M
    ):
        return "lammps"
    lines = [line.strip() for line in text.splitlines()]
    from .reliable_readers import number

    if len(lines) >= 8:
        try:
            scale = [number(v) for v in lines[1].split()]
            vectors = [[number(v) for v in line.split()] for line in lines[2:5]]
            symbols, counts = lines[5].split(), [int(v) for v in lines[6].split()]
            mode = 8 if lines[7].lower().startswith("s") else 7
            if (
                len(scale) in (1, 3)
                and all(len(row) == 3 for row in vectors)
                and symbols
                and len(symbols) == len(counts)
                and all(re.fullmatch(r"[A-Z][a-z]?", s) for s in symbols)
                and all(n >= 0 for n in counts)
                and len(lines) > mode
                and re.match(r"^[dck]", lines[mode], re.I)
            ):
                return "vasp"
        except (ValueError, IndexError):
            pass
    if len(lines) >= 3 and re.fullmatch(r"[1-9]\d*", lines[0]):
        fields = lines[2].split()
        if len(fields) >= 4 and re.fullmatch(r"[A-Z][a-z]?|[1-9]\d*", fields[0]):
            try:
                [number(v) for v in fields[1:4]]
                return "xyz"
            except ValueError:
                pass
    signatures = [
        ("program pwscf", "qe-out"),
        ("nwchem dft module", "nwchem-out"),
        ("nwchem scf module", "nwchem-out"),
        ("entering gaussian system", "gaussian"),
        ("gaussian, inc.", "gaussian"),
        ("welcome to castep", "castep-out"),
        ("cartesian coordinates (angstroem)", "orca-out"),
    ]
    for signature, fmt in signatures:
        if signature in lower:
            return fmt
    if re.search(r"\bo\s+r\s+c\s+a\b", lower):
        return "orca-out"
    if re.search(r"^\s*\*\s*xyz(?:file)?\b", lower, re.M):
        return "orca"
    if "&force_eval" in lower or ("&subsys" in lower and "&cell" in lower):
        return "cp2k-restart" if suffix == ".restart" else "cp2k"
    if "&control" in lower and ("&system" in lower or "calculation" in lower):
        return "qe"
    if "<atoms.speciesandcoordinates" in lower:
        return "openmx"
    if "@<tripos>molecule" in lower:
        return "mol2"
    if re.search(r"^\s*geometry\b", lower, re.M) and re.search(
        r"^\s*task\b", lower, re.M
    ):
        return "nwchem"
    if "begin unit_cell_cart" in lower:
        return "wannier90"
    if re.search(r"^\s*lattice\s", lower, re.M) and re.search(
        r"^\s*ion\s", lower, re.M
    ):
        return "jdftx"
    if "&system" in lower and "&atoms" in lower and re.search(r"^\s*cell(?:\s|$)", lower, re.M):
        return "cpmd"
    if "latticevectors" in lower and "lengthscale" in lower:
        return "rspt"
    if re.search(r"^\s*avec\s*$", lower, re.M) and re.search(
        r"^\s*atoms\s*$", lower, re.M
    ):
        return "elk"
    if re.search(r"^\s*&input\b[^/]*\bcartesian\s*=", lower, re.M):
        return "fleur"
    if re.search(r"^\s*#", lower, re.M) and suffix in (".gjf", ".com", ".inp"):
        return "gaussian"
    from .interchange import SUFFIXES

    suffixes = {
        **SUFFIXES,
        ".vasp": "vasp",
        ".cif": "cif",
        ".mcif": "mcif",
        ".mmcif": "mmcif",
        ".xyz": "xyz",
        ".extxyz": "xyz",
        ".pdb": "pdb",
        ".cell": "castep",
        ".lmp": "lammps",
        ".d12": "crystal",
        ".nw": "nwchem",
        ".nwi": "nwchem",
        ".nwo": "nwchem-out",
        ".pwi": "qe",
        ".pwo": "qe-out",
        ".hsd": "dftbplus",
        ".gjf": "gaussian",
        ".com": "gaussian",
        ".win": "wannier90",
        ".struct": "wien2k",
        ".cfg": "cfg",
        ".xsf": "xsf",
        ".axsf": "xsf",
        ".stru": "abacus",
        ".gin": "gulp",
        ".incoor": "dmol-incoor",
        ".mol2": "mol2",
        ".xtd": "xtd",
        ".castep": "castep-out",
        ".geom": "castep-geom",
        ".md": "castep-md",
        ".dcd": "dcd",
        ".xtc": "xtc",
    }
    if suffix in suffixes:
        return suffixes[suffix]
    raise ValueError(
        f"Could not infer format for '{path.name}'; specify the software format explicitly."
    )
