"""Independent Python client for Materials Project summaries and crystal structures."""

from __future__ import annotations

import math
import os
import re
from numbers import Integral, Real
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests

from ..configuration import get_settings
from ..structures.model import Structure
from .structure_writer import StructureWriter

_ENDPOINT = "https://api.materialsproject.org/materials/summary/"
_ID = re.compile(r"(?:mp-(?:[0-9]+|[a-z]+)|mvc-[0-9]+)\Z")
_SYMBOL = r"[A-Z][a-z]?"
_SYSTEMS = {
    "triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic",
}
_SUMMARY = "material_id,formula_pretty,nsites,symmetry,theoretical,energy_above_hull,band_gap"
_PAGE_SIZE = 50


def _resolve_key(api_key):
    """Resolve a validated credential without writing it or sourcing shell code."""
    key = api_key or get_settings().mp_api_key or os.environ.get("MP_API_KEY")
    if not key:
        try:
            lines = (Path.home() / ".vaspkit").read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = ()
        for line in lines:
            match = re.match(r"^\s*MP_API_KEY(?=$|[\s=:])\s*[:=]?\s*(.*)$", line)
            if not match:
                continue
            value = match[1].strip()
            if value.startswith(("'", '"')):
                end = value.find(value[0], 1)
                tail = value[end + 1:].lstrip()
                if end < 0 or (tail and tail[0] not in "#!"):
                    raise ValueError("Invalid quoted MP_API_KEY in ~/.vaspkit")
                key = value[1:end]
            else:
                key = re.split(r"[#!]", value, maxsplit=1)[0].strip()
    if not key:
        raise ValueError("Materials Project API key is missing.")
    if not isinstance(key, str):
        raise TypeError("Materials Project API key must be text.")
    if any(c in key for c in "\r\n\x00"):
        raise ValueError("Invalid Materials Project API key header.")
    return key


def _id_key(identifier):
    """Return a decimal equivalence key for an MP AlphaID or a validated decimal ID."""
    if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
        raise ValueError("Invalid Materials Project material ID.")
    if identifier.startswith("mvc-"):
        return identifier
    digits = identifier[3:]
    alpha = "a" <= digits[0] <= "z"
    base = 26 if alpha else 10
    value = 0
    for digit in digits:
        value = value * base + ord(digit) - ord("a" if alpha else "0")
        if value > (1 << 64) - 1:
            return identifier
    return f"mp-{value}"


def _formula_params(formula):
    """Validate a single formula rather than accepting a wildcard, ID or formula list."""
    if not isinstance(formula, str) or not formula or any(c in formula for c in " ,*?-\t\r\n\x00"):
        raise ValueError("Expected one Materials Project formula.")
    return {"formula": formula}


def _request_summary(params, key):
    """Request one summary page from the fixed Materials Project endpoint."""
    try:
        response = requests.get(
            _ENDPOINT, params=params, timeout=15, allow_redirects=False,
            headers={"X-API-KEY": key, "Accept": "application/json"},
        )
    except requests.RequestException as exc:
        raise ConnectionError("Failed to connect to Materials Project API.") from exc
    if not 200 <= response.status_code < 300:
        raise ConnectionError(f"Materials Project request failed with HTTP {response.status_code}.")
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("meta"), dict):
        raise ValueError("Invalid Materials Project response.")
    page, available = payload.get("data"), payload["meta"].get("total_doc")
    return page, available


def _pages(params, fields, key):
    """Return unique documents after traversing a stable ID-sorted summary search."""
    rows = {}
    total = None
    while total is None or len(rows) < total:
        request = {
            **params, "_fields": fields, "deprecated": "false", "_sort_fields": "material_id",
            "_skip": len(rows), "_limit": _PAGE_SIZE,
        }
        page, available = _request_summary(request, key)
        if (type(available) is not int or not isinstance(page, list) or
                (total is not None and total != available) or
                available < len(rows) or len(page) > available - len(rows) or
                (not page and available != len(rows))):
            raise ValueError("Inconsistent Materials Project pagination.")
        total = available
        for row in page:
            if not isinstance(row, dict):
                raise ValueError("Invalid Materials Project summary document.")
            identifier = row.get("material_id")
            _id_key(identifier)
            if identifier in rows:
                raise ValueError("Repeated Materials Project material ID.")
            rows[identifier] = row
    return dict(sorted(rows.items()))


def _summary_rows(params, key, sort, limit=None):
    """Copy summary metadata, retaining the service IDs and optional decimal aliases."""
    if limit is None:
        rows = list(_pages(params, _SUMMARY, key).values())
    else:
        sort_fields = "energy_above_hull" if sort == "energy-above-hull" else "material_id"
        rows, total = _request_summary({
            **params, "_fields": f"{_SUMMARY},is_stable", "deprecated": "false",
            "_sort_fields": sort_fields, "_skip": 0, "_limit": limit,
        }, key)
        if (type(total) is not int or not isinstance(rows, list) or
                len(rows) > min(total, limit) or (not rows and total != 0)):
            raise ValueError("Inconsistent Materials Project pagination.")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid Materials Project summary document.")
        identifier = row.get("material_id")
        alias = _id_key(identifier)
        if identifier in seen:
            raise ValueError("Repeated Materials Project material ID.")
        seen.add(identifier)
        if identifier.startswith("mp-") and identifier[3].isalpha() and alias != identifier:
            row["decimal_material_id"] = alias
    if sort == "energy-above-hull":
        rows.sort(key=lambda row: (
            math.inf if row.get("energy_above_hull") is None else row["energy_above_hull"],
            row["material_id"],
        ))
    return rows


def search_mp(
    *, formula=None, mp_id=None, chemsys=None, elements=None, exclude_elements=None,
    crystal_system=None, spacegroup_number=None, min_sites=None, max_sites=None,
    min_band_gap=None, max_band_gap=None, max_energy_above_hull=None,
    sort="material-id", api_key=None, limit=None,
):
    """Find non-deprecated candidates using AND-combined summary filters.

    Args:
        formula: One exact formula; mp_id: Decimal MP ID, AlphaID or legacy MVC ID.
        chemsys: Exact hyphen-separated element set; elements/exclude_elements: Comma-separated
            required/excluded symbols. crystal_system: Lowercase name; spacegroup_number: 1–230.
        min_sites/max_sites: Inclusive positive site counts. min_band_gap/max_band_gap: Inclusive eV.
        max_energy_above_hull: Nonnegative upper bound in eV/atom. None omits an optional filter.
        sort: 'material-id' (default) or ascending 'energy-above-hull', with unknown energies last.
        api_key: Explicit key; defaults to Core settings, environment or ~/.vaspkit.
        limit: Maximum results in one page (1–50); None traverses all pages.
    Returns:
        Owned list of dictionaries, including material_id, available summary values and
        decimal_material_id for convertible AlphaIDs. No structures are requested.
    Raises:
        TypeError/ValueError for malformed filters and ConnectionError for request failures.
    Usage:
        rows = search_mp(formula="GaN", spacegroup_number=186, max_energy_above_hull=0.05)
    """
    params = {} if formula is None else _formula_params(formula)
    if mp_id is not None:
        _id_key(mp_id)
        params["material_ids"] = mp_id
    for name, value, separator in (
        ("chemsys", chemsys, "-"), ("elements", elements, ","),
        ("exclude_elements", exclude_elements, ","),
    ):
        if value is not None:
            if not isinstance(value, str) or not re.fullmatch(
                rf"{_SYMBOL}(?:{separator}{_SYMBOL})*", value
            ):
                raise ValueError(f"Invalid Materials Project {name}.")
            params[name] = value
    if crystal_system is not None:
        if crystal_system not in _SYSTEMS:
            raise ValueError("Invalid Materials Project crystal system.")
        params["crystal_system"] = crystal_system

    for name, value, upper in (
        ("spacegroup_number", spacegroup_number, 230),
        ("nsites_min", min_sites, (1 << 31) - 1), ("nsites_max", max_sites, (1 << 31) - 1),
    ):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= upper:
                raise ValueError(f"Invalid Materials Project {name}.")
            params[name] = int(value)
    for name, value in (
        ("band_gap_min", min_band_gap), ("band_gap_max", max_band_gap),
        ("energy_above_hull_max", max_energy_above_hull),
    ):
        if value is not None:
            if (isinstance(value, bool) or not isinstance(value, Real) or
                    not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid Materials Project {name}.")
            params[name] = float(value)
    if ((min_sites is not None and max_sites is not None and min_sites > max_sites) or
            (min_band_gap is not None and max_band_gap is not None and min_band_gap > max_band_gap)):
        raise ValueError("Materials Project lower bound exceeds upper bound.")
    if sort not in ("material-id", "energy-above-hull") or not params:
        raise ValueError("Specify a Materials Project search condition and a supported sort order.")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= _PAGE_SIZE):
        raise ValueError("Invalid Materials Project page limit.")
    return _summary_rows(params, _resolve_key(api_key), sort, limit)


def list_mp_by_formula(formula, api_key=None, experimental_only=False):
    """Return the owned ID-ordered summary list for one formula without downloading geometry.

    Args: formula: Literal formula; api_key: Explicit or locally configured key;
        experimental_only: Restrict to records flagged non-theoretical, default False.
    Returns: Summary dictionaries with optional decimal aliases and energies in eV/atom.
    Raises: ValueError or ConnectionError on invalid input, pagination or transport failure.
    Usage: rows = list_mp_by_formula("GaN")
    """
    params = _formula_params(formula)
    if experimental_only:
        params["theoretical"] = "false"
    return _summary_rows(params, _resolve_key(api_key), "material-id")


def _decode(document, formula=None, structure_class=Structure, **kwargs):
    """Construct one independent fractional model from an MP summary document."""
    structure = document["structure"]
    sites = structure["sites"]
    identifier = document["material_id"]
    metadata = {
        **kwargs.pop("io_metadata", {}),
        "materials_project_id": identifier,
        "decimal_material_id": _id_key(identifier),
    }
    comment = f"Imported from Materials Project: {identifier}"
    if formula:
        comment += f" (Formula query: {formula})"
    return structure_class(
        lattice=np.asarray(structure["lattice"]["matrix"], dtype=float),
        species=[site["species"][0]["element"] for site in sites],
        coords=np.asarray([site["abc"] for site in sites], dtype=float),
        coords_are_cartesian=False, comment=comment, io_metadata=metadata, **kwargs,
    )


def read_mp_by_formula(formula, api_key=None, experimental_only=False):
    """Fetch all structures for a literal formula, keyed by service ID in lexical order.

    Args: formula: Literal formula; api_key: Explicit or locally configured key;
        experimental_only: Restrict to non-theoretical summaries, default False.
    Returns: Owned Structure values with row lattices in angstroms and fractional coordinates.
    Raises: ValueError/ConnectionError for invalid input, malformed pages or network failure.
    Usage: models = read_mp_by_formula("GaN")
    """
    params = _formula_params(formula)
    if experimental_only:
        params["theoretical"] = "false"
    rows = _pages(params, "material_id,structure", _resolve_key(api_key))
    return {identifier: _decode(document, formula) for identifier, document in rows.items()}


def read_mp_by_ids(ids, api_key=None):
    """Fetch selected structures by unique decimal/AlphaID/MVC spellings.

    Args: ids: Iterable of unique material IDs; api_key: Explicit or locally configured key.
    Returns: Owned Structure values keyed by requested spelling, in lexical key order.
        Positions are fractional and row lattices use angstroms.
    Raises: ValueError for invalid, equivalent duplicate or missing IDs; ConnectionError for IO.
    Usage: models = read_mp_by_ids(["mp-804", "mp-aaaaabfy"])
    """
    if isinstance(ids, str):
        raise TypeError("Supply an iterable of IDs, not a single string.")
    ids = list(ids)
    keys = [_id_key(identifier) for identifier in ids]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Expected unique Materials Project IDs.")
    key = _resolve_key(api_key)
    result = {}
    for start in range(0, len(ids), _PAGE_SIZE):
        subset = ids[start:start + _PAGE_SIZE]
        rows = _pages({"material_ids": ",".join(subset)}, "material_id,structure", key)
        by_key = {_id_key(identifier): row for identifier, row in rows.items()}
        if len(by_key) != len(rows):
            raise ValueError("Repeated Materials Project structure.")
        for identifier in subset:
            row = by_key.get(_id_key(identifier))
            if row is None:
                raise ValueError(f"Materials Project structure not found: {identifier}")
            result[identifier] = _decode(row)
        if len(by_key) != len(subset):
            raise ValueError("Unexpected Materials Project structure.")
    return dict(sorted(result.items()))


def format_mp_results(rows):
    """Format MP summary dictionaries as a table without modifying their values.

    Args: rows: Ordered iterable of summaries returned by search_mp or list_mp_by_formula.
    Returns: Text with API and decimal IDs, integer site counts, space group and two-decimal
        energies (eV/atom) and band gaps (eV). Missing values are shown as '-'.
    Raises: TypeError if rows or field values do not have the documented summary shape.
    Usage: print(format_mp_results(search_mp(formula="GaN", sort="energy-above-hull")))
    """
    columns = ("MP ID (API)", "Decimal ID", "Formula", "Sites", "Space group",
               "Energy above hull (eV/atom)", "Band gap (eV)")
    formatted = [columns]
    for row in rows:
        values = [row.get(k) for k in ("material_id", "decimal_material_id", "formula_pretty", "nsites")]
        values.append((row.get("symmetry") or {}).get("symbol"))
        numeric = [row.get(k) for k in ("energy_above_hull", "band_gap")]
        formatted.append(tuple("-" if value is None else str(value) for value in values) +
                         tuple("-" if value is None else f"{value:.2f}" for value in numeric))
    widths = [max(len(value) for value in column) for column in zip(*formatted)]
    return "\n".join("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
                     for row in formatted)


def download_mp(filename, *, mp_id=None, mp_ids=None, formula=None, fmt=None,
                api_key=None, overwrite=False):
    """Download selected MP structures and publish one local file.

    Args:
        filename: Target path with an existing parent. Supply exactly one of mp_id (single),
            mp_ids (ordered iterable) or formula (all matches). Both batch modes use extended XYZ.
        fmt: Optional single-structure output format; defaults to inference.
        api_key: Explicit or locally configured credential. overwrite: Allow replacement, False.
    Returns: Path of the published file. Multiple IDs are emitted in input order; formula
        matches are emitted in lexical service-ID order. Models are not retained by this function.
    Raises: ValueError for invalid selection/empty results, FileExistsError for existing
        destinations without overwrite, and IO or transport errors without publishing partial data.
    Usage: download_mp("GaN.cif", mp_id="mp-804")
    """
    from .materials_io import read_mp

    if sum(value is not None for value in (mp_id, mp_ids, formula)) != 1:
        raise ValueError("Specify exactly one of mp_id, mp_ids or formula.")
    destination = Path(filename)
    if not overwrite and os.path.lexists(destination):
        raise FileExistsError(destination)
    if not destination.parent.is_dir():
        raise FileNotFoundError(destination.parent)

    series = None
    if mp_id is not None:
        _id_key(mp_id)
        model = read_mp(mp_id, api_key=api_key)
    else:
        if fmt is None:
            fmt = destination.suffix.removeprefix(".")
        if fmt.lower() not in {"xyz", "extxyz"}:
            raise ValueError("Multiple structures require extended XYZ output.")
        fmt = "xyz"
        if mp_ids is not None:
            if isinstance(mp_ids, str):
                raise TypeError("Supply an iterable of IDs, not a single string.")
            ids = list(mp_ids)
            models = read_mp_by_ids(ids, api_key)
            series = [models[identifier] for identifier in ids]
        else:
            series = list(read_mp_by_formula(formula, api_key).values())
        if not series:
            raise ValueError("No Materials Project structures found.")
        model = series[0]

    writer = StructureWriter(model)
    fmt = writer._infer_format(str(destination), fmt)
    with NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, delete=False) as f:
        temporary = Path(f.name)
    try:
        options = {} if series is None else {"frames": series}
        writer.write(str(temporary), format=fmt, **options)
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
