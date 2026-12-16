"""Read scientific structures with backward-compatible XYZ frame selection."""

from __future__ import annotations

import operator
import os
import re
import shlex
import warnings
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, TextIO, Tuple, Type, Union

import numpy as np
import periodictable
import requests

from canvas.geometry.io.interchange import READ_FORMATS


class StructureReader:
    """Static factory facade for parsing multi-format crystal/molecular structures."""

    # 1. Canonical public format registry (exposed externally via get_supported_formats)
    _format_readers = {
        "vasp": "_from_vasp",
        "xyz": "_from_xyz",
        "pdb": "_from_pdb",
        "cif": "_from_cif",
        "qe": "_from_qe",
        "cp2k": "_from_cp2k",
        "gaussian": "_from_gaussian",
        "xsf": "_from_xsf",
        "abacus": "_from_abacus",
        **dict.fromkeys(READ_FORMATS, "_from_interchange"),
    }

    # 2. Internal alias and file extension redirection map (used solely for internal dispatching)
    _format_aliases = {
        # VASP
        "poscar": "vasp",
        "contcar": "vasp",
        # Extended XYZ
        "extxyz": "xyz",
        # Quantum ESPRESSO
        "pwi": "qe",
        "pwo": "qe-out",
        # CP2K
        "inp": "cp2k",
        # Gaussian
        "gjf": "gaussian",
        "com": "gaussian",
        "log": "gaussian",
        "out": "gaussian",
        # ABACUS
        "stru": "abacus",
        "dmol3": "car",
    }

    # Backward compatibility alias for legacy code accessing _READER_MAP directly
    _READER_MAP = _format_readers

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        """
        Returns a deduplicated, sorted list of canonical supported import formats.
        Excludes internal file aliases to keep external listings and UI dropdown menus clean.
        """
        from .optional_trajectories import DEPENDENCIES, available
        return sorted(fmt for fmt in cls._format_readers if fmt not in DEPENDENCIES or available(fmt))

    @staticmethod
    def from_file(filename: str, format: Optional[str] = None, **kwargs: Any) -> Any:
        from canvas.geometry.structures.model import Structure

        original_filename = kwargs.pop("original_filename_for_inference", None)
        raw_format = StructureReader._infer_format(filename, format, original_filename)
        from canvas.geometry.io.interchange import ALIASES
        key = raw_format.strip().lower()
        canonical_format = ALIASES.get(key, StructureReader._format_aliases.get(key, key))
        reader_method_name = StructureReader._format_readers.get(canonical_format)

        if not reader_method_name:
            raise NotImplementedError(f"Reader for format '{raw_format}' not implemented.")

        if reader_method_name == "_from_interchange":
            from canvas.geometry.io.interchange import read
            return read(filename, canonical_format, Structure, **kwargs)
        reader_func = getattr(StructureReader, reader_method_name)
        structure_obj = reader_func(filename, Structure, **kwargs)
        return structure_obj

    @staticmethod
    def _infer_format(filename: str, format_arg: Optional[str], original_filename: Optional[str] = None) -> str:
        """Resolve explicit format, clear filename/content signature and unique suffix."""
        from .format_detection import infer
        return infer(filename, format_arg, original_filename)

    @staticmethod
    def _from_interchange(filename, structure_class, **options):
        """Function: Read through the protocol dispatcher.

        Args:
            filename: Scientific structure path.
            structure_class: Core constructor.
            **options: format_name plus protocol options.
        Returns:
            Selected structure or series.
        Usage:
            value = StructureReader._from_interchange(path, Structure, format_name='traj')
        """
        from canvas.geometry.io.interchange import read
        return read(filename, options.pop('format_name'), structure_class, **options)

    def pbc_adjusted_lattice(self: Any) -> np.ndarray:
        from canvas.geometry.io.formats import DEFAULT_VACUUM_SIZE

        vacuum_size, pbc_flags, original_lattice = DEFAULT_VACUUM_SIZE, self.pbc, self.lattice_vectors.copy()
        if np.all(pbc_flags): return original_lattice

        non_periodic_indices = np.where(~np.array(pbc_flags))[0]
        for i in non_periodic_indices: original_lattice[i] = [0.0, 0.0, 0.0]
        for i in non_periodic_indices:
            ortho_vector = np.zeros(3); ortho_vector[i] = vacuum_size; original_lattice[i] = ortho_vector
        return original_lattice

    @staticmethod
    def from_mp(identifier: str, structure_class: Type[Any], api_key: Optional[str] = None, experimental_only: bool = False, **kwargs: Any) -> Any:
        from .materials_project import _decode, _resolve_key

        api_key = _resolve_key(api_key)

        url = "https://api.materialsproject.org/materials/summary/"
        headers = {"X-API-KEY": api_key, "Accept": "application/json"}
        identifier = identifier.strip()
        is_mp_id = identifier.lower().startswith(("mp-", "mvc-"))

        if is_mp_id:
            params = {"material_ids": identifier, "_fields": "material_id,structure,theoretical"}
        else:
            params = {"formula": identifier, "_fields": "material_id,structure,energy_above_hull,theoretical"}
            if experimental_only: params["theoretical"] = False

        try:
            res = requests.get(url, params=params, headers=headers, timeout=15)
            if res.status_code == 400: raise ValueError(f"Invalid query formula or MP-ID: '{identifier}'")
            res.raise_for_status()
            docs = res.json().get("data", [])

            if not docs: raise ValueError(f"No structures found on MP for identifier: '{identifier}'.")
            target_doc = docs[0] if is_mp_id else sorted(docs, key=lambda x: x.get("energy_above_hull", 999.0))[0]
            
            return _decode(
                target_doc, None if is_mp_id else identifier, structure_class, **kwargs
            )
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to connect to Materials Project API. Details: {e}")

    @staticmethod
    def _center_and_box_molecule(coords: np.ndarray, vacuum: float) -> Tuple[np.ndarray, np.ndarray, str]:
        num_atoms = len(coords)
        info_str = f"Creating a simulation box with a total of {vacuum} Å vacuum along each axis."
        if num_atoms == 0:
            lattice, centered_coords = np.eye(3) * vacuum, np.array([])
        else:
            min_c, max_c = np.min(coords, axis=0), np.max(coords, axis=0)
            lattice = np.diag((max_c - min_c) + vacuum)
            centered_coords = coords + (vacuum / 2.0 - min_c)
        return lattice, centered_coords, info_str

    #+-----------------------------------------------------------------------------------------------+
    # VASP format                                                                                    !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_vasp(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Function: Read VASP 5+ geometry with physical scaling and fixed masks.

        Args:
            filename: POSCAR/CONTCAR path; Cartesian coordinates scale with cell.
            structure_class: Core constructor using True for fixed components.
            **kwargs: Additional constructor metadata.
        Returns:
            Structure with angstrom row lattice and fractional-basis constraints.
        Usage:
            structure = StructureReader._from_vasp(path, Structure)
        """
        lines = Path(filename).read_text().splitlines()
        if len(lines) < 8:
            raise ValueError('Truncated VASP geometry.')
        scale = np.asarray(lines[1].split(), dtype=float)
        if scale.size not in (1, 3) or not np.isfinite(scale).all() or np.any(scale == 0):
            raise ValueError('VASP requires one nonzero or three positive scaling factors.')
        if scale.size == 3 and np.any(scale < 0):
            raise ValueError('Three VASP scaling factors must be positive.')
        raw_cell = np.array([line.split()[:3] for line in lines[2:5]], dtype=float)
        if not np.isfinite(raw_cell).all() or abs(np.linalg.det(raw_cell)) < 1e-14:
            raise ValueError('VASP periodic lattice must be finite and nonsingular.')
        if scale.size == 1 and scale[0] < 0:
            scale = np.array([(-scale[0] / abs(np.linalg.det(raw_cell))) ** (1.0 / 3.0)])
        cell = raw_cell * scale
        symbols = lines[5].split()
        if any(any(c.isdigit() for c in symbol) for symbol in symbols):
            raise ValueError('VASP 4 species are unavailable; provide VASP 5+ element names.')
        counts = [int(n) for n in lines[6].split()]
        if len(symbols) != len(counts) or any(n < 0 for n in counts):
            raise ValueError('Invalid VASP species counts.')
        species = [symbol for symbol, count in zip(symbols, counts) for _ in range(count)]
        index = 7
        selective = lines[index].strip().lower().startswith('s')
        index += int(selective)
        mode = lines[index].strip().lower()
        if not mode.startswith(('d', 'c', 'k')):
            raise ValueError('Unknown VASP coordinate mode.')
        cartesian = mode.startswith(('c', 'k'))
        records = [line.split() for line in lines[index + 1:index + 1 + len(species)]]
        if len(records) != len(species) or any(len(row) < (6 if selective else 3) for row in records):
            raise ValueError('Truncated VASP atom records.')
        coords = np.array([[float(v) for v in row[:3]] for row in records]).reshape(-1, 3)
        if not np.isfinite(coords).all():
            raise ValueError('VASP coordinates must be finite.')
        if cartesian:
            coords *= scale
        fixed = None
        if selective:
            if any(v.lower() not in ('t', 'f') for row in records for v in row[3:6]):
                raise ValueError('VASP constraint flags must be T/F.')
            fixed = np.array([[v.lower() == 'f' for v in row[3:6]] for row in records], dtype=bool).reshape(-1, 3)
            info = dict(kwargs.pop('io_metadata', {}))
            info['constraint_basis'] = 'fractional'
            kwargs['io_metadata'] = info
        tail = lines[index + 1 + len(species):]
        if tail and any(line.strip() for line in tail):
            velocity_mode = tail.pop(0).strip().lower()
            if velocity_mode.startswith('l'):
                raise ValueError('VASP lattice-velocity restart blocks are not supported.')
            if len(tail) < len(species):
                raise ValueError('Truncated VASP velocity block.')
            velocity = np.array([row.split() for row in tail[:len(species)]], dtype=float)
            if velocity.shape != (len(species), 3) or not np.isfinite(velocity).all():
                raise ValueError('VASP velocities must be finite N x 3 values.')
            if velocity_mode and not velocity_mode.startswith(('c', 'k')):
                raise ValueError('VASP Direct velocities require an explicit timestep conversion.')
            info = dict(kwargs.get('io_metadata', {}))
            info['velocity_unit'] = 'angstrom/fs'
            kwargs['velocities'] = velocity
            remainder = [row for row in tail[len(species):] if row.strip()]
            if remainder:
                if len(remainder) != 3 + 3 * len(species):
                    raise ValueError('Unsupported or truncated VASP predictor-corrector block.')
                predictor = np.array([row.split() for row in remainder[3:]], dtype=float)
                if predictor.shape != (3 * len(species), 3) or not np.isfinite(predictor).all():
                    raise ValueError('VASP predictor-corrector data must be finite.')
                info['vasp_predictor_corrector'] = {
                    'preamble': remainder[:3], 'blocks': predictor.tolist(),
                    'cell': cell.tolist(), 'positions': (coords if cartesian else coords @ cell).tolist(),
                    'velocities': velocity.tolist(), 'species': species,
                }
            kwargs['io_metadata'] = info
        kwargs.setdefault('comment', lines[0])
        return structure_class(cell, species, coords, coords_are_cartesian=cartesian,
                               fixed_atoms=fixed, **kwargs)

    #+-----------------------------------------------------------------------------------------------+
    # XYZ format                                                                                     !
    #+-----------------------------------------------------------------------------------------------+

    @staticmethod
    def _from_xyz(
        filename: str,
        structure_class: Type[Any],
        vacuum: float = 15.0,
        index: Optional[int] = 0,
        **kwargs: Any,
    ) -> Union[Any, List[Any]]:
        """Read one XYZ/ExtXYZ frame or an ordered list of all frames.

        Function:
            Select frames without changing the legacy first-frame default.
            Positive indices stop after the selected frame; negative indices
            and None require reading the entire trajectory.
        Args:
            filename: Path to a UTF-8 XYZ or ExtXYZ trajectory.
            structure_class: Constructor accepting lattice, species and coords.
            vacuum: Positive molecular box padding in angstroms.
            index: Zero-based integer (negative indices supported), or None
                to return every frame in file order. Booleans are rejected.
            **kwargs: Additional structure constructor arguments.
        Returns:
            A structure for an integer index, or a list for None.
        Raises:
            TypeError: If index is neither an integer nor None.
            IndexError: If the requested frame does not exist.
            ValueError: If the file is empty or a consumed frame is malformed.
        Usage:
            first = StructureReader.from_file("trajectory.extxyz")
            last = StructureReader.from_file("trajectory.extxyz", index=-1)
            frames = StructureReader.from_file("trajectory.extxyz", index=None)
        """
        if index is not None:
            if isinstance(index, (bool, np.bool_)):
                raise TypeError("XYZ index must be an integer or None.")
            try:
                index = operator.index(index)
            except TypeError as error:
                raise TypeError("XYZ index must be an integer or None.") from error
        if not np.isfinite(vacuum) or vacuum <= 0:
            raise ValueError("XYZ vacuum must be finite and positive.")

        with open(filename, "r", encoding="utf-8-sig") as stream:
            frames = StructureReader._iter_xyz_frames(
                stream, structure_class, vacuum, **kwargs
            )
            if index is None or index < 0:
                selected = (
                    list(frames) if index is None else deque(frames, maxlen=-index)
                )
                if not selected:
                    raise ValueError("XYZ file contains no frames.")
                if index is None:
                    return selected
                if len(selected) < -index:
                    raise IndexError(f"XYZ frame index {index} is out of range.")
                return selected[0]
            found_frame = False
            for frame_index, structure in enumerate(frames):
                found_frame = True
                if frame_index == index:
                    return structure
            if not found_frame:
                raise ValueError("XYZ file contains no frames.")
            raise IndexError(f"XYZ frame index {index} is out of range.")

    @staticmethod
    def _xyz_frame_header(comment: str) -> Tuple[Any, List[Tuple[str, str, int]]]:
        """Parse the lattice and ordered ExtXYZ property schema.

        Function:
            Interpret header fields without changing lattice vector order.
        Args:
            comment: Complete second line of one XYZ frame.
        Returns:
            Optional 3-by-3 lattice and ordered (name, type, width) records.
        Usage:
            lattice, schema = StructureReader._xyz_frame_header("")
        """
        # Escaped quotes stay inside their value, including nested header text in comments.
        pattern = re.compile(
            r"""([A-Za-z_]\w*)\s*=\s*(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|(\S+))"""
        )
        metadata = {}
        for match in pattern.finditer(comment):
            key = match.group(1).lower()
            if key not in ("lattice", "properties"):
                continue
            if key in metadata:
                raise ValueError(f"Duplicate XYZ header field: {key}.")
            metadata[key] = next(
                value for value in match.groups()[1:] if value is not None
            )
        unmatched_header = pattern.sub("", comment)
        for key in ("lattice", "properties"):
            if re.search(rf"\b{key}\s*=", unmatched_header, re.IGNORECASE):
                raise ValueError(f"Missing XYZ header value: {key}.")
        lattice = None
        if "lattice" in metadata:
            lattice = np.array(metadata["lattice"].split(), dtype=float)
            if lattice.size != 9 or not np.all(np.isfinite(lattice)):
                raise ValueError("XYZ Lattice must contain nine finite numbers.")
            lattice = lattice.reshape(3, 3)
        if "properties" not in metadata:
            return lattice, []
        fields = metadata["properties"].split(":")
        if len(fields) % 3:
            raise ValueError("Invalid XYZ Properties schema.")
        schema = []
        names = set()
        for offset in range(0, len(fields), 3):
            name, kind, width_text = fields[offset : offset + 3]
            width = int(width_text)
            if not name or name in names or kind not in "SRIL" or len(kind) != 1:
                raise ValueError("Invalid or duplicate XYZ property.")
            if width <= 0:
                raise ValueError("XYZ property widths must be positive.")
            names.add(name)
            schema.append((name, kind, width))
        definitions = {name: (kind, width) for name, kind, width in schema}
        if definitions.get("pos") != ("R", 3):
            raise ValueError("XYZ Properties requires pos:R:3.")
        if "species" in names and definitions["species"] != ("S", 1):
            raise ValueError("XYZ species must use species:S:1.")
        if "Z" in names and definitions["Z"] != ("I", 1):
            raise ValueError("XYZ atomic numbers must use Z:I:1.")
        if not names.intersection(("species", "Z")):
            raise ValueError("XYZ Properties requires species or atomic numbers.")
        return lattice, schema

    @staticmethod
    def _iter_xyz_frames(
        stream: TextIO, structure_class: Type[Any], vacuum: float, **kwargs: Any
    ) -> Iterator[Any]:
        """Yield independently constructed XYZ frames from a text stream.

        Function:
            Respect frame boundaries, blank comments and typed site properties.
            Report malformed consumed records with frame and line numbers.
        Args:
            stream: Open text stream positioned before the first frame.
            structure_class: Structure constructor used for each frame.
            vacuum: Molecular box padding in angstroms.
            **kwargs: Additional constructor arguments applied to each frame.
        Returns:
            Iterator of structures in their original file order.
        Usage:
            frames = StructureReader._iter_xyz_frames(stream, Structure, 15.0)
        """
        line_number = 0
        frame_number = 0
        logical_values = {
            "t": True,
            "true": True,
            "1": True,
            "f": False,
            "false": False,
            "0": False,
        }
        while True:
            line = stream.readline()
            if not line:
                return
            line_number += 1
            if line_number == 1:
                line = line.lstrip("\ufeff")
            if not line.strip():
                continue
            frame_number += 1
            try:
                if re.fullmatch(r"[0-9]+", line.strip()) is None:
                    raise ValueError("Atom count must be a nonnegative integer.")
                atom_count = int(line)
                comment_line = stream.readline()
                line_number += 1
                if not comment_line:
                    raise ValueError("Missing XYZ comment line.")
                comment = comment_line.rstrip("\r\n")
                lattice, schema = StructureReader._xyz_frame_header(comment)
                extended = bool(schema)
                if not schema:
                    schema = [("species", "S", 1), ("pos", "R", 3)]
                values = {name: [] for name, _, _ in schema}
                column_count = sum(width for _, _, width in schema)
                for _ in range(atom_count):
                    atom_line = stream.readline()
                    line_number += 1
                    if not atom_line:
                        raise ValueError("Truncated XYZ atom records.")
                    columns = (
                        shlex.split(atom_line, comments=False)
                        if extended
                        else atom_line.split()
                    )
                    if len(columns) < column_count or (
                        extended and len(columns) != column_count
                    ):
                        raise ValueError("XYZ atom columns do not match the schema.")
                    offset = 0
                    for name, kind, width in schema:
                        record = columns[offset : offset + width]
                        offset += width
                        if kind == "R":
                            record = [float(value) for value in record]
                        elif kind == "I":
                            record = [int(value) for value in record]
                        elif kind == "L":
                            try:
                                record = [
                                    logical_values[value.lower()] for value in record
                                ]
                            except KeyError as error:
                                raise ValueError(
                                    "Invalid XYZ logical value."
                                ) from error
                        values[name].append(record[0] if width == 1 else record)
                coords = np.asarray(values["pos"], dtype=float).reshape(atom_count, 3)
                if not np.all(np.isfinite(coords)):
                    raise ValueError("XYZ positions must be finite.")
                if "species" in values:
                    species = [value.capitalize() for value in values["species"]]
                else:
                    species = []
                if "Z" in values:
                    if any(number < 1 or number > 118 for number in values["Z"]):
                        raise ValueError("XYZ atomic numbers must lie in 1..118.")
                    symbols = [
                        periodictable.elements[number].symbol for number in values["Z"]
                    ]
                    if species and species != symbols:
                        raise ValueError("XYZ species and atomic numbers disagree.")
                    species = symbols
                if lattice is None:
                    lattice, coords, _ = StructureReader._center_and_box_molecule(
                        coords, vacuum
                    )
                    coords = coords.reshape(atom_count, 3)
                options = dict(kwargs)
                properties = {
                    key: np.array(value, copy=True)
                    for key, value in (
                        options.pop("site_properties", None) or {}
                    ).items()
                }
                for name, kind, width in schema:
                    if name in ("species", "Z", "pos"):
                        continue
                    dtype = {"S": str, "R": float, "I": int, "L": bool}[kind]
                    shape = (atom_count,) if width == 1 else (atom_count, width)
                    array = np.asarray(values[name], dtype=dtype).reshape(shape)
                    if name in properties and not np.array_equal(
                        properties[name], array
                    ):
                        raise ValueError(f"Conflicting XYZ site property: {name}.")
                    if name in ("fixed_atoms", "mag_moments", "velocities"):
                        explicit_value = options.get(name)
                        if explicit_value is not None and not np.array_equal(
                            explicit_value, array
                        ):
                            raise ValueError(
                                f"Conflicting XYZ constructor property: {name}."
                            )
                    properties[name] = array
                if properties:
                    options["site_properties"] = properties
                options.setdefault("comment", comment)
                header = dict(token.split('=', 1) for token in shlex.split(comment)
                              if '=' in token)
                if 'pbc' in header:
                    values_pbc = header['pbc'].split()
                    if len(values_pbc) != 3 or any(v.lower() not in logical_values for v in values_pbc):
                        raise ValueError('XYZ pbc requires three boolean flags.')
                    options.setdefault('pbc', [logical_values[v.lower()] for v in values_pbc])
                frame_info = {}
                if 'atomkit_metadata' in header:
                    import json
                    frame_info = json.loads(header['atomkit_metadata'])
                    if not isinstance(frame_info, dict):
                        raise ValueError('XYZ atomkit_metadata must be a dictionary.')
                original_fields = {key: value for key, value in header.items()
                                   if key.lower() not in ('lattice', 'properties', 'pbc', 'comment',
                                                          'atomkit_metadata', 'energy', 'free_energy',
                                                          'time', 'timestep', 'step')}
                if original_fields:
                    frame_info.setdefault('extxyz_header', {}).update(original_fields)
                for key in ('energy', 'free_energy', 'time', 'timestep', 'step'):
                    if key in header:
                        value = float(header[key])
                        if not np.isfinite(value):
                            raise ValueError(f'XYZ {key} must be finite.')
                        frame_info.setdefault(key, value)
                if extended:
                    frame_info['property_order'] = [
                        name for name, _, _ in schema if name not in ('species', 'Z', 'pos')
                    ]
                if frame_info:
                    options.setdefault('io_metadata', frame_info)
                structure = structure_class(
                    lattice=lattice,
                    species=species,
                    coords=coords,
                    coords_are_cartesian=True,
                    **options,
                )
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(
                    f"XYZ frame {frame_number}, line {line_number}: {error}"
                ) from error
            yield structure

    @staticmethod
    def _get_element_from_pdb_line(line: str) -> str:
        """Extracts elemental symbol from columns 76-78 or sanitized atom names (e.g. '1HB' -> 'H')."""
        if len(line) >= 78:
            element = line[76:78].strip().capitalize()
            if element and element.isalpha():
                return element

        atom_name = line[12:16].strip()
        # Strip numeric prefixes and extract alpha element symbol
        clean_name = re.sub(r"^\d+", "", atom_name)
        match = re.match(r"([A-Za-z]{1,2})", clean_name)
        if match:
            return match.group(1).capitalize()
        return clean_name[:1].capitalize() or "X"

    #+-----------------------------------------------------------------------------------------------+
    # PDB format                                                                                     !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_pdb(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Read listed PDB models with strict atom records and explicit PBC."""
        from .pdb_reader import read_pdb
        return read_pdb(filename, structure_class, **kwargs)

    _TOKEN_REGEX = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|\S+""")
    _FLOAT_REGEX = re.compile(r"([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)")
    _SYMOP_TERM_REGEX = re.compile(r"([+-])(\d+(?:/\d+)?)?([xyz])?")

    @staticmethod
    def _tokenize_cif_line(line: str) -> List[str]:
        line = line.split("#")[0].strip()
        return StructureReader._TOKEN_REGEX.findall(line) if line else []

    @staticmethod
    def _read_multiline_value(lines: List[str], start_idx: int) -> Tuple[Optional[str], int]:
        value_lines, lines_consumed, started = [], 0, False
        for i in range(start_idx, len(lines)):
            line = lines[i]; lines_consumed += 1
            if len(line) > 0 and line[0] == ";":
                if started: break
                started = True; continue
            if started: value_lines.append(line.rstrip())
        return ("\n".join(value_lines), lines_consumed) if started else (None, 0)

    @staticmethod
    def _finalize_loop(data: dict, headers: List[str], buffer: List[str]) -> None:
        if not headers or not buffer: return
        num_cols, num_items = len(headers), len(buffer)
        if num_items % num_cols != 0: warnings.warn("CIF Loop metrics tracking count mismatch.")
        for i, header in enumerate(headers): data[header] = buffer[i::num_cols][:num_items // num_cols]

    @staticmethod
    def _parse_basic_cif(filename: str) -> dict:
        data, loop_headers, loop_buffer, in_loop = {}, [], [], False
        content = None
        for encoding in ["utf-8", "latin-1", "cp1252", "ascii"]:
            try:
                with open(filename, "r", encoding=encoding) as f: content = f.read()
                break
            except UnicodeDecodeError: continue
        if content is None: raise ValueError(f"Cannot decode file {filename}")

        return StructureReader._parse_cif_text(content)

    @staticmethod
    def _parse_cif_text(content):
        data, loop_headers, loop_buffer, in_loop = {}, [], [], False
        lines, i = content.split("\n"), 0
        n_lines = len(lines)

        while i < n_lines:
            line, stripped_line = lines[i], lines[i].strip()
            if not stripped_line or stripped_line.startswith("#"): i += 1; continue

            if stripped_line.lower().startswith("loop_"):
                if in_loop and loop_headers: StructureReader._finalize_loop(data, loop_headers, loop_buffer)
                in_loop, loop_headers, loop_buffer, i = True, [], [], i + 1; continue

            if in_loop:
                if len(line) > 0 and line[0] == ";":
                    val, consumed = StructureReader._read_multiline_value(lines, i)
                    if val is not None: loop_buffer.append(val); i += consumed; continue
                tokens = StructureReader._tokenize_cif_line(line)
                if not tokens: i += 1; continue
                token_0_lower = tokens[0].lower()

                if token_0_lower.startswith("data_") or token_0_lower == "loop_":
                    StructureReader._finalize_loop(data, loop_headers, loop_buffer)
                    in_loop = False; continue
                if tokens[0].startswith("_"):
                    if loop_buffer:
                        StructureReader._finalize_loop(data, loop_headers, loop_buffer); in_loop = False; continue
                    else: loop_headers.append(tokens[0].lower()); i += 1; continue
                loop_buffer.extend(tokens); i += 1; continue

            tokens = StructureReader._tokenize_cif_line(line)
            if not tokens: i += 1; continue
            if tokens[0].startswith("_"):
                key = tokens[0].lower()
                if len(tokens) > 1: data[key] = tokens[1]; i += 1; continue
                if i + 1 < n_lines and len(lines[i + 1]) > 0 and lines[i + 1][0] == ";":
                    val, consumed = StructureReader._read_multiline_value(lines, i + 1)
                    if val is not None: data[key] = val; i += consumed + 1; continue
                if i + 1 < n_lines:
                    next_line = lines[i + 1].strip()
                    if next_line and not next_line.startswith("_") and not next_line.lower().startswith("loop_") and not lines[i + 1].startswith(";"):
                        next_tokens = StructureReader._tokenize_cif_line(lines[i + 1])
                        if next_tokens: data[key] = next_tokens[0]; i += 2; continue
                i += 1; continue
            i += 1
        if in_loop and loop_headers: StructureReader._finalize_loop(data, loop_headers, loop_buffer)
        return data

    @staticmethod
    def _clean_cif_value(value: Any) -> float:
        """Strips quotes, handles list wrappings, and removes error uncertainty brackets (e.g. '5.653(2)' -> 5.653)."""
        if isinstance(value, (float, int)):
            return float(value)
        if isinstance(value, (list, tuple)):
            value = value[0]
        val_str = str(value).strip("'\"")
        match = StructureReader._FLOAT_REGEX.search(val_str)
        if match:
            return float(match.group(1))
        return float(val_str)

    @staticmethod
    def _clean_cif_lattice(block: dict) -> np.ndarray:
        """Extracts cell parameters supporting both standard underscore and mmCIF dotted tags."""
        def _get_val(k1: str, k2: str) -> float:
            val = block.get(k1) or block.get(k2)
            if val is None:
                raise ValueError(f"Missing lattice parameter: '{k1}'")
            return StructureReader._clean_cif_value(val)

        a = _get_val("_cell_length_a", "_cell.length_a")
        b = _get_val("_cell_length_b", "_cell.length_b")
        c = _get_val("_cell_length_c", "_cell.length_c")
        alpha = _get_val("_cell_angle_alpha", "_cell.angle_alpha")
        beta = _get_val("_cell_angle_beta", "_cell.angle_beta")
        gamma = _get_val("_cell_angle_gamma", "_cell.angle_gamma")

        alpha_r, beta_r, gamma_r = np.deg2rad([alpha, beta, gamma])
        cos_a, cos_b, cos_g = np.cos(alpha_r), np.cos(beta_r), np.cos(gamma_r)
        sin_g = np.sin(gamma_r)
        if abs(sin_g) < 1e-9:
            raise ValueError("Lattice angle gamma cannot be 0 or 180 degrees.")

        volume_factor = np.sqrt(max(0.0, 1.0 - cos_a**2 - cos_b**2 - cos_g**2 + 2.0 * cos_a * cos_b * cos_g))
        return np.array([
            [a, 0.0, 0.0],
            [b * cos_g, b * sin_g, 0.0],
            [c * cos_b, c * (cos_a - cos_b * cos_g) / sin_g, c * volume_factor / sin_g],
        ], dtype=float)

    @staticmethod
    def _parse_cif_atom_loop(block: dict) -> Tuple[List[str], List[List[float]], bool]:
        coords_are_cartesian = False
        if "_atom_site_fract_x" in block: x_k, y_k, z_k = "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"
        elif "_atom_site_cartn_x" in block: x_k, y_k, z_k, coords_are_cartesian = "_atom_site_cartn_x", "_atom_site_cartn_y", "_atom_site_cartn_z", True
        else: raise ValueError("No atomic coordinates found in CIF.")

        sym_k, use_label = "_atom_site_type_symbol", False
        if sym_k not in block:
            sym_k, use_label = "_atom_site_label", True
            if sym_k not in block: raise ValueError("No atom identifier token found in CIF.")

        raw_syms, raw_x, raw_y, raw_z = block[sym_k], block[x_k], block[y_k], block[z_k]
        if isinstance(raw_syms, str): raw_syms = [raw_syms]
        if isinstance(raw_x, str): raw_x = [raw_x]
        if isinstance(raw_y, str): raw_y = [raw_y]
        if isinstance(raw_z, str): raw_z = [raw_z]

        count = min(len(raw_syms), len(raw_x), len(raw_y), len(raw_z))
        if count == 0: raise ValueError("Atom loop tracking array is empty.")
        if any(len(values) != count for values in (raw_syms, raw_x, raw_y, raw_z)):
            raise ValueError('CIF atom columns have inconsistent lengths.')
        species, coords = [], []

        for m in range(count):
            from canvas.geometry.io.physical import label_to_symbol
            token = str(raw_syms[m]).strip("'\"")
            if use_label:
                el = label_to_symbol(token)
            else:
                match = re.fullmatch(r'([A-Z][a-z]?)(?:\d*[+-]?)?', token)
                if match is None:
                    raise ValueError(f'Invalid CIF element token: {token}.')
                el = match[1]
            periodictable.elements.symbol(el)
            species.append(el)
            coords.append([StructureReader._clean_cif_value(raw_x[m]), StructureReader._clean_cif_value(raw_y[m]), StructureReader._clean_cif_value(raw_z[m])])
        return species, coords, coords_are_cartesian

    @staticmethod
    def _parse_symop_string_to_matrix(symop: Any) -> Tuple[np.ndarray, np.ndarray]:
        if isinstance(symop, list): symop = symop[0]
        symop = symop.strip("'\"").lower().replace(" ", "")
        parts = symop.split(",")
        if len(parts) != 3: raise ValueError("Invalid symmetry operator card parsed.")

        R, T, var_map = np.zeros((3, 3)), np.zeros(3), {"x": 0, "y": 1, "z": 2}
        for i, part in enumerate(parts):
            if part and part[0] not in ("+", "-"): part = "+" + part
            matches = list(StructureReader._SYMOP_TERM_REGEX.finditer(part))
            if ''.join(match.group(0) for match in matches) != part:
                raise ValueError('Invalid CIF symmetry expression.')
            for match in matches:
                sign_str, coef_str, var = match.groups()
                if not var and not coef_str: continue
                sign = -1.0 if sign_str == "-" else 1.0
                if var: R[i, var_map[var]] += sign * (float(Fraction(coef_str)) if coef_str else 1.0)
                elif coef_str: T[i] += sign * float(Fraction(coef_str))
        return R, T % 1.0

    #+-----------------------------------------------------------------------------------------------+
    # CIF format                                                                                     !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_cif(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Read independent ordered CIF records through the strict block adapter."""
        from .cif_variants import read
        return read(filename, 'cif', structure_class, **kwargs)

    @staticmethod
    def _from_cif_block(filename: str, structure_class: Type[Any], symmetry_tolerance: float = 1e-4, **kwargs: Any) -> Any:
        """Robust pure-Python CIF reader with non-fatal symmetry expansion fallback."""
        block = kwargs.pop('_cif_block', None)
        if block is None:
            block = StructureReader._parse_basic_cif(filename)
        if not np.isfinite(symmetry_tolerance) or symmetry_tolerance <= 0:
            raise ValueError('CIF symmetry tolerance must be finite and positive.')
        occupancy = block.get('_atom_site_occupancy', [])
        if isinstance(occupancy, str): occupancy = [occupancy]
        if any(abs(StructureReader._clean_cif_value(v) - 1.) > 1e-8 for v in occupancy):
            raise ValueError('Partial/mixed occupancy is unsupported; an ordered CIF is required.')
        lattice = StructureReader._clean_cif_lattice(block)
        species, coords, is_cartesian = StructureReader._parse_cif_atom_loop(block)

        if not species or len(coords) == 0:
            raise ValueError("No atomic sites found in CIF.")

        symops_raw = []
        for k in ["_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz", "_space_group_symop.operation_xyz"]:
            if k in block:
                val = block[k]
                symops_raw = [val] if isinstance(val, str) else [str(sub) for item in val for sub in (item if isinstance(item, list) else [item])]
                break

        coords_np = np.array(coords, dtype=float)
        if is_cartesian:
            coords_np = np.dot(coords_np, np.linalg.inv(lattice))

        # If no symmetry cards exist, return base coordinates immediately
        if not symops_raw:
            return structure_class(
                lattice=lattice, species=species, coords=coords_np,
                coords_are_cartesian=False, comment=f"From {Path(filename).name}", **kwargs
            )

        # Reject invalid operations instead of returning an incomplete asymmetric unit.
        parsed_ops = []
        for operation in symops_raw:
            rotation, translation = StructureReader._parse_symop_string_to_matrix(operation)
            if abs(abs(np.linalg.det(rotation))-1.) > 1e-8:
                raise ValueError('Invalid CIF symmetry rotation.')
            parsed_ops.append((rotation, translation))

        all_sp, all_pos = [], []
        for spec, pos in zip(species, coords_np):
            for r_mat, t_vec in parsed_ops:
                all_sp.append(spec)
                all_pos.append(np.dot(r_mat, pos) + t_vec)

        all_pos_np = np.array(all_pos) % 1.0
        from scipy.spatial import cKDTree
        pairs = cKDTree(all_pos_np, boxsize=1.).query_pairs(symmetry_tolerance)
        parent = list(range(len(all_pos_np)))
        def representative(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in pairs:
            if all_sp[a] != all_sp[b]:
                raise ValueError('Mixed species occupancy at the same CIF site is unsupported.')
            a, b = representative(a), representative(b)
            parent[max(a,b)] = min(a,b)
        idx = [i for i in range(len(parent)) if representative(i) == i]

        return structure_class(
            lattice=lattice, species=[all_sp[m] for m in idx], coords=all_pos_np[idx],
            coords_are_cartesian=False, comment=f"From {Path(filename).name} (Symmetry Expanded)", **kwargs
        )

    @staticmethod
    def _parse_gaussian_input(lines: List[str]) -> Tuple[List[str], List[List[float]], List[List[float]], str]:
        """
        Parses Gaussian input stream (.gjf / .com / .gif).
        Extracts species, atomic coordinates, translational vectors (Tv), and comments.
        """
        species, coords_list, tv_list = [], [], []
        charge_mult_re = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s*$")
        route_section_idx = -1

        for i, line in enumerate(lines):
            if line.strip().startswith("#"):
                route_section_idx = i
                break
        if route_section_idx == -1:
            raise ValueError("Invalid Gaussian input file: Route section '#' missing.")

        charge_mult_line_idx = -1
        for i in range(route_section_idx + 1, len(lines)):
            if charge_mult_re.match(lines[i].strip()):
                charge_mult_line_idx = i
                break
        if charge_mult_line_idx == -1:
            raise ValueError("Gaussian metadata card missing (Charge & Multiplicity).")

        for i in range(charge_mult_line_idx + 1, len(lines)):
            line = lines[i].strip()
            if not line:
                break
            parts = line.split()
            if len(parts) >= 4:
                symbol = parts[0]
                if symbol.lower() == "tv":
                    # Extract translational/lattice vectors (Tv)
                    tv_list.append([float(p) for p in parts[1:4]])
                else:
                    species.append(symbol.capitalize())
                    coords_list.append([float(p) for p in parts[1:4]])

        comment = " ".join([l.strip() for l in lines[route_section_idx + 1 : charge_mult_line_idx] if l.strip()])
        return species, coords_list, tv_list, comment

    #+-----------------------------------------------------------------------------------------------+
    # Gaussian format                                                                                !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _parse_gaussian_output(lines: List[str]) -> Tuple[List[str], List[List[float]], List[List[float]]]:
        """Read the final Gaussian geometry only after validating every orientation table."""
        from .reliable_readers import number, BOHR
        blocks = [i for i,line in enumerate(lines) if 'Input orientation:' in line or 'Standard orientation:' in line]
        if not blocks:
            raise ValueError('Gaussian output contains no orientation table.')
        for start in blocks:
            if start+5 >= len(lines) or not re.fullmatch(r'\s*-{5,}\s*',lines[start+4]):
                raise ValueError('Incomplete Gaussian orientation header.')
            species, coords_list, tv_list = [], [], []
            factor = BOHR if 'bohr' in ' '.join(lines[start:start+5]).lower() else 1.
            end = next((j for j in range(start+5,len(lines)) if re.fullmatch(r'\s*-{5,}\s*',lines[j])), None)
            if end is None:
                raise ValueError('Truncated Gaussian orientation table.')
            for line in lines[start+5:end]:
                parts = line.split()
                if len(parts) != 6:
                    raise ValueError('Incomplete Gaussian orientation atom record.')
                int(parts[0]); atomic_num = int(parts[1]); int(parts[2])
                coords = [number(value)*factor for value in parts[3:]]
                if atomic_num == -2:
                    tv_list.append(coords)
                elif 1 <= atomic_num <= 118:
                    species.append(periodictable.elements[atomic_num].symbol)
                    coords_list.append(coords)
                else:
                    raise ValueError('Unsupported Gaussian ghost/dummy atomic number.')
            if not species:
                raise ValueError('Gaussian orientation contains no atoms.')
        return species, coords_list, tv_list

    # +-----------------------------------------------------------------------------------------------+
    # Gaussian format                                                                                !
    # +-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_gaussian(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Read Gaussian Cartesian records with freeze columns and electronic state."""
        from canvas.geometry.io.reliable_readers import read_gaussian
        return read_gaussian(filename, structure_class, **kwargs)

    @staticmethod
    def _parse_qe_cell_parameters(lines: List[str], start_index: int) -> Tuple[np.ndarray, str, int]:
        header, cell_units, lattice_rows, current_index = lines[start_index].lower(), "angstrom", [], start_index + 1
        if "(" in header:
            match = re.search(r"\((.*?)\)", header)
            if match: cell_units = match.group(1).strip().lower()

        while len(lattice_rows) < 3 and current_index < len(lines):
            line = lines[current_index].strip()
            if line and not line.startswith(("#", "!")): lattice_rows.append([float(x) for x in line.split()[:3]])
            current_index += 1
        return np.array(lattice_rows), cell_units, current_index - 1

    @staticmethod
    def _parse_qe_atomic_positions(lines: List[str], start_index: int) -> Tuple[List[str], List[List[float]], List[List[bool]], str, int]:
        header, atom_units, species, coords, fixed_atoms, current_index = lines[start_index].lower(), "", [], [], [], start_index + 1
        if "(" in header:
            match = re.search(r"\((.*?)\)", header)
            if match: atom_units = match.group(1).strip().lower()
        if not atom_units: raise ValueError("ATOMIC_POSITIONS requires an explicit unit card.")

        while current_index < len(lines):
            line = lines[current_index].strip()
            if not line or line.startswith(("#", "!")): current_index += 1; continue
            if line.startswith("&"): break
            parts = line.split()
            if len(parts) < 4: current_index += 1; continue

            species.append(parts[0].capitalize()); coords.append([float(x) for x in parts[1:4]])
            fixed_atoms.append([p == "1" for p in parts[4:7]] if len(parts) >= 7 else [True, True, True])
            current_index += 1
        return species, coords, fixed_atoms, atom_units, current_index - 1

    #+-----------------------------------------------------------------------------------------------+
    # QE format                                                                                      !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_qe(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Read explicit-cell QE inputs with unit and atom-count validation."""
        from canvas.geometry.io.reliable_readers import read_qe
        return read_qe(filename, structure_class, **kwargs)

    #+-----------------------------------------------------------------------------------------------+
    # CP2K format                                                                                    !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_cp2k(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Read bounded inline CP2K geometry with explicit units and PBC."""
        from canvas.geometry.io.reliable_readers import read_cp2k
        return read_cp2k(filename, structure_class, **kwargs)

    #+-----------------------------------------------------------------------------------------------+
    # XSF format                                                                                     !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_xsf(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Function: Read XSF ATOMS/PRIMCOORD with native PBC and units.

        Args:
            filename: XSF structure path.
            structure_class: Core constructor.
            **kwargs: Constructor metadata; index selects one frame, None all.
        Returns: Core structure or ordered frames, never an empty successful parse.
        Usage: StructureReader._from_xsf(path, Structure).
        """
        from .series import read_xsf
        from canvas.geometry.io.ase_bridge import from_ase
        index = kwargs.pop('index', 0)
        if index is not None:
            if isinstance(index, (bool, np.bool_)): raise ValueError('Invalid XSF frame index.')
            index = operator.index(index)
        values = read_xsf(filename)
        if not values or any(len(frame) == 0 for frame in values):
            raise ValueError('XSF contains no atom records.')
        def construct(**data):
            data.update(kwargs)
            return structure_class(**data)
        result = [from_ase(frame, construct) for frame in values]
        from .additional_readers import select
        return select(result, index)

    #+-----------------------------------------------------------------------------------------------+
    # ABACUS format                                                                                  !
    #+-----------------------------------------------------------------------------------------------+
    @staticmethod
    def _from_abacus(filename: str, structure_class: Type[Any], **kwargs: Any) -> Any:
        """Read explicit STRU geometry and supported per-atom physical fields."""
        if kwargs:
            raise ValueError(f'Unsupported ABACUS reader options: {sorted(kwargs)}.')
        from .abacus_reader import read_abacus
        return read_abacus(filename, structure_class)
