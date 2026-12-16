"""Quantity-aware field I/O with schema/content detection and lazy adapters."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
import json
from .capabilities import FORMATS, ALIASES
from .common import canonical, numbers


def detect_format(path, format=None):
    """Function: Resolve explicit format or a recognized content signature.
    Args: path, format: Source and override. Returns: Canonical key. Usage: detect_format(path).
    """
    if format and format.lower() != "auto":
        return ALIASES.get(format.lower(), format.lower())
    with open(path, "rb") as f:
        sample = f.read(4096)
    if sample.startswith(b"\x89HDF\r\n\x1a\n"):
        import h5py

        with h5py.File(path, "r") as f:
            if f.attrs.get("schema") == "atomkit.volumetric" or all(
                k in f for k in ("vdata", "lattice", "Z", "fcoords")
            ):
                return "hdf5"
        return None
    if sample[:3] == b"CDF":
        from .netcdf import open_netcdf

        with open_netcdf(path) as f:
            if "density" in f.variables and "primitive_vectors" in f.variables:
                return "abinit"
            if "gridfunc" in f.variables and "cell" in f.variables:
                return "siesta"
        return None
    if sample.startswith(b"PK") and Path(path).suffix.lower() == ".npz":
        return "npz"
    if sample.lstrip().startswith(b"{"):
        try:
            record = json.loads(Path(path).read_text())
        except (UnicodeError, json.JSONDecodeError):
            return None
        if isinstance(record, dict) and record.get("schema") == "atomkit.volumetric":
            return "json"
        return None
    text = sample.decode("utf8", errors="ignore").upper()
    if "BANDGRID" in text:
        return None
    if "BEGIN HEADER" in text and "REAL LATTICE" in text:
        return "castep"
    rows = text.splitlines()
    if Path(path).suffix.upper() in (".RHO", ".DRHO") and len(rows) >= 4:
        try:
            if (
                all(len(numbers(row)) == 3 for row in rows[:3])
                and len(rows[3].split()) == 4
                and all(v.isdigit() for v in rows[3].split())
            ):
                return "siesta"
        except ValueError:
            pass  # A suffix alone does not establish a native ASCII grid.
    if (
        len(rows) > 2
        and len(rows[1].split()) == 8
        and all(v.lstrip("+-").isdigit() for v in rows[1].split())
        and len(rows[2].split()) == 7
    ):
        return "qe"
    if Path(path).suffix.upper() in (".RHO", ".DRHO") and any(
        sample.startswith((72).to_bytes(n, byteorder))
        for n in (4, 8)
        for byteorder in ("little", "big")
    ):
        return "siesta"
    if "DATAGRID_3D" in text:
        return "xsf"
    if Path(path).suffix.lower() in (".cube", ".cub"):
        return "cube"
    if any(
        Path(path).name.upper().startswith(k)
        for k in ("CHG", "LOCPOT", "ELFCAR", "AECCAR", "PARCHG")
    ):
        return "vasp"
    return None


def read_field(path, *, format=None, quantity=None, unit=None, channel=None, **options):
    """Function: Read all channels; channel selects the primary without dropping others.
    Args: path, format, quantity, unit, channel, options: Import choices.
    Returns: FieldDataset. Usage: read_field('field.h5').
    """
    from canvas.geometry.io.materials_io import (
        strip_compression_suffix,
        open_decompressed_path,
    )

    if strip_compression_suffix(path)[1]:
        with open_decompressed_path(path) as (temporary, _):
            dataset = read_field(
                temporary,
                format=format,
                quantity=quantity,
                unit=unit,
                channel=channel,
                **options,
            )
            dataset.provenance.update(
                filename=str(path), compression=strip_compression_suffix(path)[1]
            )
            return dataset
    fmt = detect_format(path, format)
    if fmt not in FORMATS or not FORMATS[fmt]["read"]:
        raise ValueError("Unrecognized or unsupported field format.")
    if (
        fmt == "vasp"
        and format
        and format.lower() in ALIASES
        and format.lower() not in ("h5", "cub")
    ):
        options.setdefault("kind", format.upper())
    if format and format.lower() in ("rho", "siesta-rho", "drho", "siesta-drho"):
        options.setdefault(
            "kind", "DRHO" if format.lower() in ("drho", "siesta-drho") else "RHO"
        )
    if format and format.lower() in ("den_fmt", "chdiff_fmt"):
        options.setdefault("kind", format.lower())
    if fmt in ("cube", "xsf"):
        options.update(quantity=quantity, unit=unit)
    d = import_module("canvas.geometry.io.volumetric." + FORMATS[fmt]["module"]).read(
        path, format=fmt, **options
    )
    if (quantity or unit) and fmt not in ("cube", "xsf"):
        from canvas.geometry.fields.volumetric_types import FieldChannel

        for key, c in list(d.channels.items()):
            if c.quantity != "scalar_unknown" or c.unit != "unknown":
                if (quantity and quantity != c.quantity) or (unit and unit != c.unit):
                    raise ValueError(
                        "Explicit options contradict the native/schema quantity or canonical unit."
                    )
                continue
            q = quantity or c.quantity
            values, u = canonical(c.values, q, unit or c.unit)
            d.channels[key] = FieldChannel(values, q, u, c.metadata)
    return replace(d, primary_channel=channel) if channel is not None else d


def write_field(
    path, dataset, *, format=None, channels=None, allow_loss=False, **options
):
    """Function: Export selected channels through a validated format adapter.
    Args: path,dataset,format,channels,allow_loss,options: Export choices.
    Returns: Loss report. Usage: write_field(path,dataset,format='npz').
    """
    fmt = ALIASES.get(
        (format or Path(path).suffix.lstrip(".")).lower(),
        (format or Path(path).suffix.lstrip(".")).lower(),
    )
    if fmt not in FORMATS or not FORMATS[fmt]["write"]:
        raise ValueError("Unsupported field export format.")
    if (
        fmt == "vasp"
        and format
        and format.lower() in ("chgcar", "chg", "locpot", "elfcar", "parchg", "aeccar")
    ):
        options.setdefault("kind", format.upper())
    omitted = []
    if channels is not None:
        selected = list(channels)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Invalid channel selection.")
        omitted = [k for k in dataset.channels if k not in selected]
        if fmt == "vasp":
            options["channels"] = selected
        else:
            dataset = replace(
                dataset,
                channels={k: dataset.channels[k] for k in selected},
                primary_channel=selected[0],
            )
    report = import_module(
        "canvas.geometry.io.volumetric." + FORMATS[fmt]["module"]
    ).write(path, dataset, format=fmt, allow_loss=allow_loss, **options)
    report["omitted_channels"] = omitted
    report["losses"] += [
        f"unselected channel: {k}"
        for k in omitted
        if f"unselected channel: {k}" not in report["losses"]
    ]
    return report
