"""Serialize structures using explicit coordinate and physical conventions."""

import io
import itertools
import json
import operator
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from xml.sax.saxutils import escape

import numpy as np
import periodictable

from canvas.geometry.io.interchange import WRITE_FORMATS


class StructureWriter:
    """
    A dedicated class for writing a Structure object to various file formats.

    This class is initialized with a Structure object. Its primary method, `write`,
    infers the desired output format from the filename and delegates the conversion
    to a format-specific private method. The writer's sole responsibility is to
    convert the in-memory Structure object into a correctly formatted string.
    """

    # Conversion constant from Bohr radius to Angstroms.
    BOHR_TO_ANGSTROM = 0.529177210903

    def __init__(self, structure: Any) -> None:
        """Bind a writer to a source structure without modifying its state.

        Function:
            Retain the source object; individual serializers validate independent
            copies.
        Args:
            structure: Structure exposing lattice, species, coordinates and
                properties.
        Returns:
            None.
        Usage:
            writer = StructureWriter(structure)
        """
        self.structure = structure

    # --- SINGLE SOURCE OF TRUTH for all supported formats and their writer methods ---
    _format_writers = {
        "vasp": "_to_vasp_string",
        "qe": "_to_qe_string",
        "lammps": "_to_lammps_string",
        "cif": "_to_cif_string",
        "xyz": "_to_extxyz_string",
        "cp2k": "_to_cp2k_string",
        "nwchem": "_to_nwchem_string",
        "crystal": "_to_crystal_string",
        "json": "_to_json_string",
        "castep": "_to_castep_string",
        "gaussian": "_to_gaussian_string",
        "pdb": "_to_pdb_string",
        "elk": "_to_elk_string",
        "abacus": "_to_abacus_string",
        "abinit": "_to_abinit_string",
        "atat": "_to_atat_string",
        "jdftx": "_to_jdftx_string",
        "cpmd": "_to_cpmd_string",
        "fhi-aims": "_to_fhi_aims_string",
        "orca": "_to_orca_string",
        "rspt": "_to_rspt_string",
        "wannier90": "_to_wannier90_string",
        "fleur": "_to_fleur_string",
        "openmx": "_to_openmx_string",
        "dftbplus": "_to_dftbplus_string",
        "dmol3": "_to_dmol3_string",
        "ase": "_to_ase_string",
        "exciting": "_to_exciting_string",
        "wien2k": "_to_wien2k_string",
        "cfg": "_to_cfg_string",
        "xsf": "_to_xsf_string",
        "siesta": "_to_siesta_string",
        "gulp": "_to_gulp_string",
        **dict.fromkeys(WRITE_FORMATS, "_to_interchange_string"),
    }

    # Backward compatibility alias for legacy code accessing _WRITER_MAP directly
    _WRITER_MAP = _format_writers

    @classmethod
    def get_supported_formats(cls) -> Dict[str, List[str]]:
        """Return registered format names and their accepted coordinate modes.

        Function:
            Describe the public registry without adding aliases to the format list.
            NWChem periodic geometry always serializes its required fractional form.
        Args:
            None.
        Returns:
            Dictionary mapping canonical format names to accepted mode labels.
        Usage:
            formats = StructureWriter.get_supported_formats()
        """
        coord_preferences = {
            "vasp": ["Fractional", "Cartesian"],
            "qe": ["Fractional", "Cartesian"],
            "cp2k": ["Fractional", "Cartesian"],
            "castep": ["Fractional", "Cartesian"],
            "abacus": ["Fractional", "Cartesian"],
            "nwchem": ["Fractional", "Cartesian"],
            "wannier90": ["Fractional", "Cartesian"],
            "siesta": ["Fractional", "Cartesian"],
            "gulp": ["Fractional", "Cartesian"],
            "dftbplus": ["Fractional", "Cartesian"],
            "fhi-aims": ["Fractional", "Cartesian"],
            "abinit": ["Fractional", "Cartesian"],
            "openmx": ["Fractional", "Cartesian"],
            "jdftx": ["Fractional", "Cartesian"],
            "cif": ["Fractional"],
            "xsf": ["Cartesian"],
            "xyz": ["Cartesian"],
            "pdb": ["Cartesian"],
            "gaussian": ["Cartesian"],
            "orca": ["Cartesian"],
        }

        supported = {}
        for fmt in sorted(cls._format_writers.keys()):
            supported[fmt] = coord_preferences.get(fmt, ["Cartesian"])

        return supported

    @classmethod
    def get_default_filename(cls, format: str) -> str:
        """Return the conventional output filename for a format.

        Function:
            Supply deterministic names, using fleur.inp for FLEUR inpgen input and
            coord.gen for plain DFTB+ GEN geometry. Explicit fleur.xml remains an
            inference alias for existing callers; the content is still inpgen text.
        Args:
            format: Canonical format name, case-insensitive.
        Returns:
            Suggested filename, or structure.<format> for an unknown format name.
        Usage:
            filename = StructureWriter.get_default_filename('vasp')
        """
        fmt_key = format.lower().strip()
        from canvas.geometry.io.interchange import DEFAULT_FILENAMES
        if fmt_key in DEFAULT_FILENAMES:
            return DEFAULT_FILENAMES[fmt_key]
        default_filenames = {
            "vasp": "POSCAR",
            "cif": "structure.cif",
            "qe": "pw.in",
            "xyz": "structure.xyz",
            "lammps": "structure.lmp",
            "cp2k": "structure.inp",
            "nwchem": "structure.nw",
            "crystal": "structure.d12",
            "json": "structure.json",
            "castep": "structure.cell",
            "gaussian": "structure.gjf",
            "pdb": "structure.pdb",
            "elk": "elk.in",
            "abacus": "STRU",
            "abinit": "abinit.in",
            "atat": "lat.in",
            "jdftx": "jdftx.in",
            "cpmd": "cpmd.inp",
            "fhi-aims": "geometry.in",
            "orca": "orca.in",
            "rspt": "rspt.in",
            "wannier90": "wannier90.win",
            "fleur": "fleur.inp",
            "openmx": "openmx.dat",
            "dftbplus": "coord.gen",
            "dmol3": "dmol3.car",
            "ase": "ase_structure.py",
            "exciting": "input.xml",
            "wien2k": "case.struct",
            "cfg": "structure.cfg",
            "xsf": "structure.xsf",
            "siesta": "structure.fdf",
            "gulp": "structure.gin",
        }
        return default_filenames.get(fmt_key, f"structure.{fmt_key}")

    def write(
        self,
        filename: Union[str, io.StringIO],
        format: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Serialize and write a structure after validating all requested data.

        Function:
            Resolve the target format, serialize in memory, then write to a path or
            writable stream. Validation finishes before a destination file is
            opened.
        Args:
            filename: Output path or writable text stream. Streams require format.
            format: Canonical format name or alias; None enables filename inference.
            **kwargs: coord_type accepts Fractional, Direct or Cartesian. wrap
                controls
                coordinate wrapping; molecular and metadata formats default to
                False.
                pbc supplies flags for JSON, ExtXYZ, ASE, XSF or GEN. charge and
                multiplicity select molecular electronic states. OpenMX requires
                species_settings mapping symbols to basis, pseudopotential and
                valence_electrons. CPMD requires an lmax mapping. velocity_unit
                declares
                native velocity units for ABACUS ('atomic') or LAMMPS
                ('lammps').
                force_unit declares XSF force units ('eV/angstrom' or
                'hartree/angstrom').
                CP2K partial masks require constraint_basis='fractional'. DFTB+
                hsd=True
                wraps GEN data in an HSD Geometry block; .hsd paths enable it by
                default.
                FLEUR writes inpgen geometry, not a complete inp.xml calculation
                deck.
                Some solver exports are geometry snippets requiring calculation
                settings
                and pseudopotential files before execution. Unsupported
                fixed-atom
                constraints raise ValueError instead of being silently
                discarded.
        Returns:
            None. The serialized text is written to the supplied destination.
        Usage:
            writer.write(io.StringIO(), format='xyz', wrap=False)
        """
        file_format = self._infer_format(str(filename), format)
        self._validate_dislocation_boundary(file_format, kwargs)

        from canvas.geometry.io.interchange import WRITE_FORMATS, WRITE_MULTIFRAME_FORMATS, write
        series = kwargs.pop('frames', None)
        if series is not None or file_format in WRITE_FORMATS:
            frames = [self.structure] if series is None else list(series)
            if not frames:
                raise ValueError('Export requires at least one frame.')
            for frame in frames:
                type(self)(frame)._validate_dislocation_boundary(file_format, kwargs)
            if series is not None and file_format not in WRITE_MULTIFRAME_FORMATS and len(frames) > 1:
                raise ValueError(f'{file_format} does not support a frame series.')
            if file_format in WRITE_FORMATS:
                content = write(frames, file_format, **kwargs)
            else:
                parts = []
                for frame in frames:
                    buffer = io.StringIO()
                    type(self)(frame).write(buffer, format=file_format, **kwargs)
                    parts.append(buffer.getvalue())
                content = ''.join(parts)
            if isinstance(content, bytes):
                if isinstance(filename, io.TextIOBase):
                    raise TypeError('This format requires a binary stream.')
                if hasattr(filename, 'write'):
                    filename.write(content)
                else:
                    Path(filename).write_bytes(content)
            elif hasattr(filename, 'write'):
                filename.write(content)
            else:
                Path(filename).write_text(content, encoding='utf-8')
            return

        writer_method_name = self._format_writers.get(file_format)
        if not writer_method_name or not hasattr(self, writer_method_name):
            raise ValueError(
                f"Unsupported or unknown writer for format: '{file_format}'"
            )

        kwargs = dict(kwargs)
        cell_formats = {
            "vasp",
            "qe",
            "lammps",
            "cif",
            "cp2k",
            "castep",
            "elk",
            "abacus",
            "abinit",
            "atat",
            "jdftx",
            "cpmd",
            "rspt",
            "fleur",
            "exciting",
            "wien2k",
            "cfg",
            "siesta",
            "gulp",
        }
        if file_format in cell_formats and not self.structure.is_crystal:
            raise ValueError(f"{file_format} export requires a nonsingular 3D cell.")
        if ("pbc" in kwargs or hasattr(self.structure, 'pbc')) and file_format not in {
            "json",
            "xyz",
            "ase",
            "xsf",
            "dftbplus",
            "fhi-aims",
        }:
            flags = self._pbc_flags(kwargs, self.structure)
            molecular_box = file_format in {'gaussian', 'orca', 'nwchem', 'pdb'} and not flags.any()
            if not molecular_box and not np.all(flags == self.structure.is_crystal):
                raise ValueError(
                    f"{file_format} export cannot represent the requested pbc flags."
                )
        constraint_formats = {
            "vasp",
            "qe",
            "cp2k",
            "castep",
            "abacus",
            "fhi-aims",
            "gaussian",
            "orca",
            "jdftx",
            "json",
            "xyz",
            "ase",
        }
        mask = getattr(self.structure, "fixed_atoms", None)
        if mask is not None and np.any(mask) and file_format not in constraint_formats:
            raise ValueError(
                f"{file_format} export cannot preserve fixed_atoms constraints."
            )
        bases = {'vasp':'fractional', 'cp2k':'fractional', 'qe':'cartesian',
                 'abacus':'cartesian', 'fhi-aims':'cartesian', 'castep':'cartesian'}
        if mask is not None and file_format in bases:
            flags = np.asarray(mask, dtype=bool)
            partial = flags.ndim == 2 and np.any(flags.any(axis=1) & ~flags.all(axis=1))
            source_basis = kwargs.get('constraint_basis', getattr(self.structure, 'io_metadata', {}).get('constraint_basis'))
            cell = np.asarray(self.structure.lattice_vectors)
            aligned = np.allclose(cell, np.diag(np.diag(cell)), rtol=0, atol=1e-12)
            if partial and source_basis is not None and source_basis != bases[file_format] and not aligned:
                raise ValueError(f'{file_format} cannot preserve partial constraints in {source_basis} basis for this cell.')
        if file_format == "dftbplus" and Path(str(filename)).suffix.lower() == ".hsd":
            kwargs.setdefault("hsd", True)
        writer_func = getattr(self, writer_method_name)
        # Fix: Pass kwargs directly as a single dictionary context
        content = writer_func(kwargs)

        if hasattr(filename, "write"):
            filename.write(content)
        else:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)


    @staticmethod
    def _single_line(value: Any) -> str:
        """Return printable text suitable for a single input record.

        Function:
            Prevent embedded newlines from becoming additional input cards.
        Args:
            value: Comment or title text.
        Returns:
            Whitespace-normalized text.
        Usage:
            title = StructureWriter._single_line("sample\\nA")
        """
        return " ".join(str(value).split())

    def _prepared_structure(self, context: dict, wrap: bool = True, *,
                            allow_vacancies: bool = False) -> Any:
        """Copy and validate geometry without mutating the caller's structure.

        Function:
            Normalize coordinate mode and fixed-atom masks; optionally wrap
            only explicitly periodic axes. No primitive-cell search is used.
        Args:
            context: Export options. coord_type accepts Fractional, Direct,
                Cartesian or their lowercase spellings. wrap overrides the
                format default. pbc optionally supplies three boundary flags.
            wrap: Default wrapping policy for the target format.
            allow_vacancies: Allow the discrete lattice occupation X in lossless exports.
        Returns:
            An independent structure containing validated numerical arrays.
        Usage:
            structure = writer._prepared_structure({"wrap": False})
        """
        mode = str(context.get("coord_type", "Fractional")).strip().lower()
        modes = {
            "fractional": "Fractional",
            "direct": "Fractional",
            "cartesian": "Cartesian",
        }
        if mode not in modes:
            raise ValueError("coord_type must be Fractional, Direct or Cartesian.")
        context["coord_type"] = modes[mode]
        structure = self.structure.copy()
        cell = np.asarray(structure.lattice_vectors, dtype=float)
        coords = np.asarray(structure.atomic_coords, dtype=float)
        if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
            raise ValueError("Lattice must contain a finite 3-by-3 matrix.")
        if coords.size == 0:
            coords = coords.reshape(0, 3)
            structure.atomic_coords = coords
        if coords.shape != (structure.num_atoms, 3) or not np.all(np.isfinite(coords)):
            raise ValueError("Coordinates must contain one finite vector per atom.")
        for symbol in structure.atomic_species:
            if not (allow_vacancies and symbol == "X"):
                periodictable.elements.symbol(symbol)
        mask = structure.fixed_atoms
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape == (structure.num_atoms,):
                mask = np.repeat(mask[:, None], 3, axis=1)
            if mask.shape != (structure.num_atoms, 3):
                raise ValueError("fixed_atoms must have shape (N,) or (N, 3).")
            structure.fixed_atoms = mask
        wrapping = context.get("wrap", wrap)
        if not isinstance(wrapping, (bool, np.bool_)):
            raise ValueError("wrap must be a boolean.")
        if wrapping and structure.is_crystal:
            if "pbc" not in context:
                structure.wrap_positions()
            else:
                periodic = self._pbc_flags(context, structure)
                positions = structure.frac_coords
                positions[:, periodic] %= 1.0
                if structure._cartesian:
                    structure.cart_coords = positions @ cell
                else:
                    structure.frac_coords = positions
        return structure

    def _validate_dislocation_boundary(self, file_format, options):
        """Function: Reject loss of an explicit Single mask in any exported frame.

        Args: file_format: Canonical writer key; options: Explicit writer options.
        Returns: None; raise with preserving-format alternatives for lossy output.
        Usage: writer._validate_dislocation_boundary('xyz', {}).
        """
        if (hasattr(self.structure, 'dislocation_metadata')
                and not np.all(getattr(self.structure, 'pbc', [True]*3))):
            if file_format not in {'json', 'xyz', 'ase', 'traj', 'lammps-dump'}:
                raise ValueError(
                    f'{file_format} export cannot preserve the Single dislocation open-axis pbc mask; '
                    'use ExtXYZ, UMG, JSON, ASE trajectory or LAMMPS dump (not LAMMPS data).'
                )
            if 'pbc' in options and not np.array_equal(
                    self._pbc_flags(options, self.structure), self.structure.pbc):
                raise ValueError('Export pbc must match the Single dislocation boundary; preserve its open axes.')

    @staticmethod
    def _pbc_flags(context: dict, structure: Any) -> np.ndarray:
        """Resolve explicit boundary flags or the legacy periodicity default.

        Function:
            Avoid declaring a zero-cell molecule periodic in metadata formats.
        Args:
            context: Options containing an optional pbc boolean or triple.
            structure: Structure supplying the default is_crystal flag.
        Returns:
            Three boolean periodicity flags.
        Usage:
            flags = StructureWriter._pbc_flags({}, structure)
        """
        flags = np.asarray(context.get("pbc", getattr(structure, 'pbc', structure.is_crystal)))
        if flags.ndim == 0:
            flags = np.repeat(flags, 3)
        if flags.shape != (3,) or flags.dtype.kind != "b":
            raise ValueError("pbc must be a boolean or three booleans.")
        if np.any(flags) and np.linalg.matrix_rank(np.asarray(structure.lattice_vectors)[flags]) < np.count_nonzero(flags):
            raise ValueError("Periodic export requires independent periodic cell vectors.")
        return flags.astype(bool)

    @staticmethod
    def _canonical_cell(structure: Any) -> np.ndarray:
        """Construct the conventional Cartesian orientation of the same cell.

        Function:
            Preserve the lattice metric when a format stores lengths/angles.
        Args:
            structure: Structure with a nonsingular right-handed lattice.
        Returns:
            Row-vector cell with a along x and b in the xy plane, in angstroms.
        Usage:
            cell = StructureWriter._canonical_cell(structure)
        """
        cell = np.asarray(structure.lattice_vectors, dtype=float)
        if np.linalg.det(cell) <= 0:
            raise ValueError("This export requires a right-handed nonsingular cell.")
        return np.linalg.cholesky(cell @ cell.T)

    @staticmethod
    def _charge_and_multiplicity(context: dict, structure: Any) -> tuple:
        """Validate molecular electron count and spin multiplicity.

        Function:
            Use the lowest allowed multiplicity only when it is unspecified;
            never silently replace a requested charge or spin state.
        Args:
            context: Integer charge (default zero) and optional multiplicity.
            structure: Structure supplying nuclear charges.
        Returns:
            Integer (charge, multiplicity) tuple.
        Usage:
            charge, spin = StructureWriter._charge_and_multiplicity({}, structure)
        """
        metadata = getattr(structure, "io_metadata", {})
        charge = context.get("charge", metadata.get("charge", 0))
        if isinstance(charge, (bool, np.bool_)):
            raise ValueError("charge must be an integer.")
        try:
            charge = operator.index(charge)
            electrons = sum(structure.atomic_numbers) - charge
            multiplicity = context.get("multiplicity", metadata.get("multiplicity", 1 + electrons % 2))
            if isinstance(multiplicity, (bool, np.bool_)):
                raise TypeError
            multiplicity = operator.index(multiplicity)
        except TypeError as error:
            raise ValueError("charge and multiplicity must be integers.") from error
        if electrons < 0 or not 1 <= multiplicity <= electrons + 1:
            raise ValueError("Multiplicity is incompatible with the electron count.")
        if (electrons - multiplicity + 1) % 2:
            raise ValueError(
                "Multiplicity parity is incompatible with the electron count."
            )
        return charge, multiplicity

    @staticmethod
    def _numeric_property(
        structure: Any, name: str, shape: tuple, default: Any = None
    ) -> Any:
        """Validate a numerical site property before writing physical data.

        Function:
            Reject malformed or nonfinite property arrays instead of truncating.
        Args:
            structure: Source structure.
            name: Exact property registry key.
            shape: Required array shape.
            default: Value returned when the property is absent.
        Returns:
            Validated floating-point array, or default.
        Usage:
            charges = StructureWriter._numeric_property(s, "charges",
            (s.num_atoms,))
        """
        value = structure.site_properties.get(name)
        if value is None:
            return default
        array = np.asarray(value, dtype=float)
        if array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite with shape {shape}.")
        return array

    def _infer_format(self, filename: str, format_arg: Optional[str]) -> str:
        """Resolve canonical format names, aliases and default filenames.

        Function:
            Prefer an explicit format, then exact default names, then filename
            patterns
            and suffixes. Ambiguous .in and .inp names retain legacy fallback
            behavior.
        Args:
            filename: Path-like display name used only for format inference.
            format_arg: Optional canonical format name or alias.
        Returns:
            Canonical registry key. An unrecognized filename raises ValueError.
        Usage:
            format_name = writer._infer_format('geometry.in', None)
        """
        aliases = {
            "extxyz": "xyz",
            "poscar": "vasp",
            "contcar": "vasp",
            "gen": "dftbplus",
            "aims": "fhi-aims",
        }
        from canvas.geometry.io.interchange import ALIASES, SUFFIXES
        aliases.update(ALIASES)
        if format_arg:
            key = format_arg.strip().lower()
            return aliases.get(key, key)
        path = Path(filename)
        name, suffix = path.name.lower(), path.suffix.lower()
        for key in self._format_writers:
            if name == self.get_default_filename(key).lower():
                return key
        if suffix in SUFFIXES:
            return SUFFIXES[suffix]
        if "poscar" in name or "contcar" in name:
            return "vasp"
        suffixes = {
            ".vasp": "vasp",
            ".cif": "cif",
            ".xyz": "xyz",
            ".extxyz": "xyz",
            ".pdb": "pdb",
            ".cell": "castep",
            ".lmp": "lammps",
            ".d12": "crystal",
            ".nw": "nwchem",
            ".json": "json",
            ".hsd": "dftbplus",
            ".gen": "dftbplus",
            ".gjf": "gaussian",
            ".com": "gaussian",
            ".win": "wannier90",
            ".struct": "wien2k",
            ".cfg": "cfg",
            ".py": "ase",
            ".xsf": "xsf",
            ".fdf": "siesta",
            ".gin": "gulp",
            ".car": "dmol3",
        }
        if suffix in suffixes:
            return suffixes[suffix]
        if suffix == ".xml":
            return "fleur" if "fleur" in name else "exciting"
        if suffix == ".in":
            for key in ("abinit", "jdftx", "elk", "orca", "rspt", "atat"):
                if key in name:
                    return key
            if "aims" in name or name == "geometry.in":
                return "fhi-aims"
            return "qe"
        if suffix == ".inp":
            for key in ("cpmd", "rspt", "fleur"):
                if key in name:
                    return key
            return "cp2k"
        if suffix == ".dat" and "openmx" in name:
            return "openmx"
        raise ValueError(f"Could not infer format from '{filename}'. Specify format.")

    # --------------------------------------------------------------------------
    # --- FORMAT-SPECIFIC WRITER METHODS (Pure Serialization, No Sorting) ---
    # --------------------------------------------------------------------------

    def _to_interchange_string(self, context):
        """Function: Serialize one new interchange protocol in memory.

        Args:
            context: format_name and explicit format options.
        Returns:
            Text or native binary bytes.
        Usage:
            content = writer._to_interchange_string({'format_name': 'traj'})
        """
        from canvas.geometry.io.interchange import write
        options = dict(context)
        return write([self.structure], options.pop('format_name'), **options)


    def _to_vasp_string(self, context: dict) -> str:
        """Function: Serializes the structure into VASP POSCAR format.
        Strictly preserves the atom sequence in memory by grouping contiguous
        elements.
        Appends 4-digit zero-padded element index comments (e.g., ! Ga0001).

        Function:
            Function: Serializes the structure into VASP POSCAR format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_vasp_string({})
        """
        context = dict(context)
        writer = self
        if "X" in self.structure.atomic_species:
            # Gather indexed data on a copy before validating physical POSCAR elements.
            occupied = np.array([symbol != "X" for symbol in self.structure.atomic_species])
            if not np.any(occupied):
                raise ValueError("POSCAR requires at least one occupied site.")
            model = self.structure.copy()
            model.atomic_species = [symbol for symbol in model.atomic_species if symbol != "X"]
            model.atomic_coords = model.atomic_coords[occupied]
            model._filter_site_properties(occupied)
            model._selected_atoms = model._selected_atoms[occupied]
            writer = type(self)(model)
        s = writer._prepared_structure(context)

        unique_species = []
        counts = []
        if s.atomic_species:
            # Group by contiguous appearances exactly as they exist in memory
            for k, g in itertools.groupby(s.atomic_species):
                unique_species.append(k)
                counts.append(len(list(g)))

        requested_coord_type = context.get("coord_type", "Fractional")
        has_fix_info = s.fixed_atoms is not None
        coord_format = "18.10f"

        lines = ["Generated by ATOMKIT Studio", "1.0"]
        lines.extend([
            f"    {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            for v in s.lattice_vectors
        ])
        lines.append("   " + " ".join(unique_species))
        lines.append("   " + " ".join(map(str, counts)))

        if has_fix_info:
            lines.append("Selective dynamics")

        if requested_coord_type.lower().startswith(("f", "d")):
            lines.append("Direct")
            coords_to_write = s.frac_coords
        else:
            lines.append("Cartesian")
            coords_to_write = s.cart_coords

        elem_counter = defaultdict(int)

        for i, pos in enumerate(coords_to_write):
            symbol = s.atomic_species[i]

            elem_counter[symbol] += 1
            idx = elem_counter[symbol]

            line = (
                f"  {pos[0]:{coord_format}} {pos[1]:{coord_format}}"
                f" {pos[2]:{coord_format}}"
            )
            if has_fix_info:
                fix_status = ["T" if not fixed else "F" for fixed in s.fixed_atoms[i]]
                line += f"   {fix_status[0]} {fix_status[1]} {fix_status[2]}"

            line += f"   ! {symbol}{idx:04d}"
            lines.append(line)

        velocity = self._numeric_property(s, 'velocities', (s.num_atoms, 3))
        if velocity is not None:
            unit = context.get('velocity_unit', getattr(s, 'io_metadata', {}).get('velocity_unit'))
            if unit == 'ase':
                from canvas.geometry.io.physical import fs
                velocity = velocity * fs
            elif unit != 'angstrom/fs':
                raise ValueError('VASP velocities require velocity_unit=angstrom/fs or ase.')
            lines.append('')
            lines.extend(' '.join(f'{value:.16g}' for value in row) for row in velocity)
        predictor = getattr(s, 'io_metadata', {}).get('vasp_predictor_corrector')
        if predictor is not None:
            if (velocity is None or s.atomic_species != predictor['species']
                    or not np.allclose(s.lattice_vectors, predictor['cell'], rtol=0, atol=1e-12)
                    or not np.allclose(s.cart_coords, predictor['positions'], rtol=0, atol=1e-12)
                    or not np.allclose(velocity, predictor['velocities'], rtol=0, atol=1e-12)):
                raise ValueError('VASP predictor-corrector state is stale after geometry or velocity edits.')
            lines.extend(['', *predictor['preamble']])
            lines.extend(' '.join(f'{value:.16g}' for value in row) for row in predictor['blocks'])
        return "\n".join(lines)

    def _to_qe_string(self, context: dict) -> str:
        """Function: Serializes the structure into Quantum Espresso (QE) input format.
        Retains species labels, per-species amu masses and known pseudopotential
        filenames while preserving atom order.

        Function:
            Function: Serializes the structure into Quantum Espresso (QE) input
            format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_qe_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        from canvas.geometry.io.physical import label_to_symbol

        labels = np.asarray(s.site_properties.get('qe_species', s.atomic_species))
        if (labels.shape != (s.num_atoms,) or any(
                not isinstance(label, str) or any(c.isspace() for c in label)
                or label_to_symbol(label) != symbol
                for label, symbol in zip(labels, s.atomic_species))):
            raise ValueError('QE species labels must match the current elements.')
        unique_species = list(dict.fromkeys(labels))
        masses = self._numeric_property(s, 'masses', (s.num_atoms,),
                    np.array([periodictable.elements.symbol(symbol).mass for symbol in s.atomic_species]))
        if np.any(masses <= 0):
            raise ValueError('QE masses must be positive.')
        species_data = getattr(s, 'io_metadata', {}).get('qe_atomic_species', {})

        coord_type = context.get("coord_type", "Fractional")
        coord_format = "16.9f"
        lines = [
            f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}",
            "&SYSTEM",
            f"  ibrav=0, nat={s.num_atoms}, ntyp={len(unique_species)}",
            "/",
            "\nATOMIC_SPECIES",
        ]
        for label in unique_species:
            indices = np.flatnonzero(labels == label)
            if not np.allclose(masses[indices], masses[indices[0]], rtol=0, atol=1e-10):
                raise ValueError('QE requires one mass per species label.')
            pseudo = species_data.get(label, {}).get('pseudopotential', f'{label}.UPF')
            if not pseudo or any(c.isspace() for c in pseudo):
                raise ValueError('QE pseudopotential filenames must be single tokens.')
            lines.append(f'  {label:<3} {masses[indices[0]]:.12g} {pseudo}')
        lines.append("\nCELL_PARAMETERS (angstrom)")
        lines.extend([
            f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            for v in s.lattice_vectors
        ])

        coord_keyword = "crystal" if coord_type == "Fractional" else "angstrom"
        coords_to_write = s.frac_coords if coord_type == "Fractional" else s.cart_coords

        lines.append(f"\nATOMIC_POSITIONS ({coord_keyword})")
        for atom_index, (symbol, coord) in enumerate(
            zip(labels, coords_to_write)
        ):
            line = (
                f" {symbol:4s} {coord[0]:{coord_format}} {coord[1]:{coord_format}}"
                f" {coord[2]:{coord_format}}"
            )
            if s.fixed_atoms is not None:
                line += " " + " ".join(
                    str(int(not fixed)) for fixed in s.fixed_atoms[atom_index]
                )
            lines.append(line)
        return "\n".join(lines) + "\n"

    def _to_lammps_string(self, context: dict) -> str:
        """Serialize LAMMPS full-style data with rotated coordinates and charges.

        Charges use elementary-charge units. molecule_ids optionally supplies
        integer molecule identifiers. Legacy velocities require
        velocity_unit='lammps'. Imported metadata or explicit atom_style, units,
        type_map/specorder select identity-preserving data output without wrapping;
        physical velocities then use their declared unit. Declared angstrom/fs
        or ASE velocities and custom masses also select this path automatically.
        Topology is rejected.

        Function:
            Serialize LAMMPS full-style data with rotated coordinates and charges.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_lammps_string({})
        """
        context = dict(context)
        properties = self.structure.site_properties
        metadata = getattr(self.structure, 'io_metadata', {})
        if (any(key in context for key in ('atom_style', 'units', 'type_map', 'specorder'))
                or any(key in properties for key in
                       ('id', 'type', 'mol-id', 'image_flags', 'masses', 'bonds', 'angles', 'dihedrals', 'impropers'))
                or (self.structure.velocities is not None
                    and context.get('velocity_unit', metadata.get('velocity_unit')) in ('angstrom/fs', 'ase'))
                or any(key in metadata for key in
                       ('lammps_origin', 'lammps_units', 'lammps_topology', 'bonds'))):
            from canvas.geometry.io.lammps import write_data
            return write_data(self._prepared_structure(context, wrap=False), **context)
        s = self._prepared_structure(context)
        cell = self._canonical_cell(s)
        symbols = list(dict.fromkeys(s.atomic_species))
        types = {symbol: index + 1 for index, symbol in enumerate(symbols)}
        charges = self._numeric_property(
            s, "charges", (s.num_atoms,), np.zeros(s.num_atoms)
        )
        molecules = np.asarray(
            context.get("molecule_ids", np.ones(s.num_atoms, dtype=int))
        )
        if (
            molecules.shape != (s.num_atoms,)
            or molecules.dtype.kind not in "iu"
            or np.any(molecules < 0)
        ):
            raise ValueError("molecule_ids must contain N nonnegative integers.")
        lines = [
            self._single_line(s.comment) or "# LAMMPS data file generated by ATOMKIT",
            f"\n{s.num_atoms} atoms",
            f"{len(symbols)} atom types",
            "",
            f"0.0 {cell[0,0]:.8f} xlo xhi",
            f"0.0 {cell[1,1]:.8f} ylo yhi",
            f"0.0 {cell[2,2]:.8f} zlo zhi",
        ]
        tilts = cell[[1, 2, 2], [0, 0, 1]]
        if np.any(abs(tilts) > 1e-8):
            lines.append(" ".join(f"{v:.8f}" for v in tilts) + " xy xz yz")
        lines.extend(["", "Masses", ""])
        for symbol in symbols:
            lines.append(
                f"{types[symbol]} {periodictable.elements.symbol(symbol).mass:.4f}"
            )
        lines.extend(["", "Atoms # full", ""])
        coords = s.frac_coords @ cell
        for index, (symbol, position) in enumerate(zip(s.atomic_species, coords)):
            lines.append(
                f"{index+1:8d} {molecules[index]:8d} {types[symbol]:5d} "
                f"{charges[index]:.12g} "
                + " ".join(f"{v:16.9f}" for v in position)
            )
        velocities = self._numeric_property(s, "velocities", (s.num_atoms, 3))
        if velocities is not None:
            if context.get("velocity_unit") != "lammps":
                raise ValueError(
                    "LAMMPS velocities require velocity_unit=lammps; choose the units"
                    " style in the LAMMPS input."
                )
            rotation = np.linalg.solve(s.lattice_vectors, cell)
            lines.extend(["", "Velocities", ""])
            for index, velocity in enumerate(velocities @ rotation, 1):
                lines.append(f"{index} " + " ".join(f"{v:.12g}" for v in velocity))
        return "\n".join(lines) + "\n"

    def _to_cif_string(self, context: dict) -> str:
        """Function: Serializes the structure into a standard CIF file.
        Uses fractional coordinates exclusively to preserve crystallographic
        standards.

        Function:
            Function: Serializes the structure into a standard CIF file.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_cif_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        p = s.lattice_parameters()
        coord_format = "14.9f"
        lines = [
            f"data_{re.sub(r'[^A-Za-z0-9_.-]', '_', s.comment) or 'ATOMKIT'}",
            "# Generated by ATOMKIT",
            f"_cell_length_a                 {p['a']:.6f}",
            f"_cell_length_b                 {p['b']:.6f}",
            f"_cell_length_c                 {p['c']:.6f}",
            f"_cell_angle_alpha              {p['alpha']:.4f}",
            f"_cell_angle_beta               {p['beta']:.4f}",
            f"_cell_angle_gamma              {p['gamma']:.4f}",
            "_symmetry_space_group_name_H-M   'P 1'",
            "loop_",
            "  _atom_site_label",
            "  _atom_site_type_symbol",
            "  _atom_site_fract_x",
            "  _atom_site_fract_y",
            "  _atom_site_fract_z",
            "  _atom_site_occupancy",
        ]
        occupancy = self._numeric_property(
            s, "occupancy", (s.num_atoms,), np.ones(s.num_atoms)
        )
        if np.any((occupancy < 0) | (occupancy > 1)):
            raise ValueError("CIF occupancies must lie in [0, 1].")
        for i, (symbol, c) in enumerate(zip(s.atomic_species, s.frac_coords), 1):
            label = f"{symbol}{i}"
            lines.append(
                f"{label:<8s} {symbol:<6s} {c[0]:{coord_format}} {c[1]:{coord_format}}"
                f" {c[2]:{coord_format}} {occupancy[i-1]:.12g}"
            )
        return "\n".join(lines) + "\n"

    def _to_extxyz_string(self, context: dict) -> str:
        """Serialize unwrapped positions and every representable site property.

        ExtXYZ names and scalar/vector S, R, I and L types are preserved. Unsupported
        property ranks and empty or quoted/escaped/whitespace string tokens raise
        ValueError. Boundary flags can be supplied with pbc.

        Function:
            Serialize unwrapped positions and every representable site property.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_extxyz_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        schema = ["species:S:1", "pos:R:3"]
        properties = []
        for name, value in self.structure.site_properties.items():
            if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in (
                "species",
                "pos",
                "Z",
            ):
                raise ValueError(f"Unsupported ExtXYZ property name: {name}.")
            array = np.asarray(value)
            if array.ndim not in (1, 2) or array.shape[0] != s.num_atoms:
                raise ValueError(
                    f"ExtXYZ property {name} must have shape (N,) or (N,k)."
                )
            width = 1 if array.ndim == 1 else array.shape[1]
            if width < 1:
                raise ValueError(f"ExtXYZ property {name} has no columns.")
            kinds = {"b": "L", "i": "I", "u": "I", "f": "R", "U": "S", "S": "S"}
            if array.dtype.kind not in kinds:
                raise ValueError(f"Unsupported ExtXYZ dtype for {name}: {array.dtype}.")
            kind = kinds[array.dtype.kind]
            if kind == "R" and not np.all(np.isfinite(array)):
                raise ValueError(f"ExtXYZ property {name} contains nonfinite values.")
            schema.append(f"{name}:{kind}:{width}")
            properties.append((array.reshape(s.num_atoms, width), kind))
        lattice = " ".join(f"{v:.9f}" for v in s.lattice_vectors.flat)
        pbc = " ".join("T" if flag else "F" for flag in self._pbc_flags(context, s))
        # JSON quoting supplies ExtXYZ-compatible escaped quotes and backslashes.
        comment = json.dumps(s.comment or "Generated by ATOMKIT", ensure_ascii=False)
        lines = [
            str(s.num_atoms),
            (
                f'Lattice="{lattice}" Properties={":".join(schema)} '
                f'pbc="{pbc}" comment={comment}'
            ),
        ]
        metadata = getattr(self.structure, 'io_metadata', {})
        if metadata:
            encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False,
                                 separators=(',', ':'),
                                 default=lambda value: np.asarray(value).tolist())
            lines[1] += ' atomkit_metadata=' + json.dumps(encoded, ensure_ascii=False)
            for name, value in metadata.get('extxyz_header', {}).items():
                if (not re.fullmatch(r'[A-Za-z_]\w*', name)
                        or name.lower() in ('lattice', 'properties', 'pbc', 'comment', 'atomkit_metadata',
                                            'energy', 'free_energy', 'time', 'timestep', 'step')):
                    raise ValueError(f'Invalid preserved ExtXYZ header field: {name}.')
                lines[1] += f' {name}=' + json.dumps(str(value), ensure_ascii=False)
            for name in ('energy', 'free_energy', 'time', 'timestep', 'step'):
                if name in metadata:
                    value = float(metadata[name])
                    if not np.isfinite(value):
                        raise ValueError(f'ExtXYZ {name} must be finite.')
                    lines[1] += f' {name}={value:.17g}'
        for index, (symbol, position) in enumerate(
            zip(s.atomic_species, s.cart_coords)
        ):
            row = [f"{symbol:<4s}"] + [f"{v:18.10f}" for v in position]
            for array, kind in properties:
                for value in array[index]:
                    if kind == "S":
                        token = str(value)
                        if not token or any(c.isspace() or c in "\"'\\" for c in token):
                            raise ValueError("ExtXYZ string values must be nonempty unquoted tokens "
                                             "without whitespace or backslashes.")
                        row.append(token)
                    elif kind == "L":
                        row.append("T" if value else "F")
                    elif kind == "I":
                        row.append(str(int(value)))
                    else:
                        row.append(format(float(value), ".17g"))
            lines.append(" ".join(row))
        return "\n".join(lines) + "\n"

    def _to_cp2k_string(self, context: dict) -> str:
        """Function: Serializes the structure into a CP2K input snippet format.
        Extracts unique element kinds to build the '&KIND' topology blocks.

        Function:
            Function: Serializes the structure into a CP2K input snippet format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_cp2k_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        unique_species = list(dict.fromkeys(s.atomic_species))

        coord_type = context.get("coord_type", "Fractional")
        coord_format = "16.9f"
        lines = [
            f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}",
            "&FORCE_EVAL",
            "  &SUBSYS",
            "    &CELL",
        ]
        for i, axis in enumerate(["A", "B", "C"]):
            v = s.lattice_vectors[i]
            lines.append(
                f"      {axis} [angstrom] {v[0]:{coord_format}} {v[1]:{coord_format}}"
                f" {v[2]:{coord_format}}"
            )
        lines.append("    &END CELL")
        if coord_type == "Fractional":
            lines.append("    &COORD\n      SCALED")
            coords_to_write = s.frac_coords
        else:
            lines.append("    &COORD")
            coords_to_write = s.cart_coords
        for symbol, c in zip(s.atomic_species, coords_to_write):
            lines.append(
                f"      {symbol:<4s} {c[0]:{coord_format}} {c[1]:{coord_format}}"
                f" {c[2]:{coord_format}}"
            )
        lines.append("    &END COORD")
        lines.extend([
            f"\n    &KIND {sp}\n      BASIS_SET <basis>\n      POTENTIAL <potential>\n "
            "   &END KIND"
            for sp in unique_species
        ])
        lines.extend(["  &END SUBSYS", "&END FORCE_EVAL"])
        if s.fixed_atoms is not None and s.fixed_atoms.any():
            partial = s.fixed_atoms.any(axis=1) & ~s.fixed_atoms.all(axis=1)
            basis = context.get('constraint_basis', getattr(s, 'io_metadata', {}).get('constraint_basis'))
            if partial.any() and basis != "fractional":
                raise ValueError(
                    "CP2K partial constraints require constraint_basis=fractional."
                )
            lines.extend(["&MOTION", "  &CONSTRAINT"])
            for atom_index, mask in enumerate(s.fixed_atoms, 1):
                if mask.any():
                    components = "".join(
                        axis for axis, fixed in zip("XYZ", mask) if fixed
                    )
                    lines.extend([
                        "    &FIXED_ATOMS",
                        f"      COMPONENTS_TO_FIX {components}",
                        f"      LIST {atom_index}",
                        "    &END FIXED_ATOMS",
                    ])
            lines.extend(["  &END CONSTRAINT", "&END MOTION"])
        return "\n".join(lines) + "\n"

    def _to_nwchem_string(self, context: dict) -> str:
        """Serialize NWChem geometry using the SYSTEM lattice-vector convention.

        Periodic SYSTEM geometries require fractional coordinates regardless of
        the requested display mode. Molecular geometries use angstroms.

        Function:
            Serialize NWChem geometry using the SYSTEM lattice-vector convention.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_nwchem_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        title = self._single_line(s.comment).replace('"', "'") or "Generated by ATOMKIT"
        lines = [
            f'title "{title}"',
            "start molecule",
            "",
            "geometry units angstrom noautosym nocenter noautoz",
        ]
        periodic = self._pbc_flags(context, s).all()
        if periodic:
            lines.extend(["  system crystal", "    lattice_vectors"])
            lines.extend(
                "      " + " ".join(f"{v:16.9f}" for v in vector)
                for vector in s.lattice_vectors
            )
            lines.append("  end")
        coords = s.frac_coords if periodic else s.cart_coords
        lines.extend(
            f"  {symbol:<4s} " + " ".join(f"{v:16.9f}" for v in position)
            for symbol, position in zip(s.atomic_species, coords)
        )
        lines.extend(["end", "", "basis", "  * library 6-31g", "end", "", "task scf"])
        return "\n".join(lines) + "\n"

    def _to_crystal_string(self, context: dict) -> str:
        """Serialize CRYSTAL P1 or MOLECULE geometry and ordered input sections.

        Function:
            Serialize CRYSTAL P1 or MOLECULE geometry and ordered input sections.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_crystal_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        lines = [self._single_line(s.comment) or "Generated by ATOMKIT"]
        if s.is_crystal:
            parameters = s.lattice_parameters()
            lines.extend([
                "CRYSTAL",
                "0 0 0",
                "1",
                " ".join(
                    f"{parameters[key]:.9f}"
                    for key in ("a", "b", "c", "alpha", "beta", "gamma")
                ),
            ])
            coords = s.frac_coords
        else:
            lines.extend(["MOLECULE", "1"])
            coords = s.cart_coords
        lines.append(str(s.num_atoms))
        for symbol, position in zip(s.atomic_species, coords):
            number = periodictable.elements.symbol(symbol).number
            lines.append(f"{number:3d} " + " ".join(f"{v:16.9f}" for v in position))
        if context.get("optimize", False):
            lines.extend(["OPTGEOM", "ENDOPT"])
        lines.extend(
            ["END", "BASISSET", context.get("basis_set", "STO-3G"), "END", "END"]
        )
        return "\n".join(lines) + "\n"

    def _to_json_string(self, context: dict) -> str:
        """Serialize complete state with both canonical and legacy JSON keys.

        Function:
            Serialize complete state with both canonical and legacy JSON keys.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_json_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False, allow_vacancies=True)
        data = {
            "creator": "ATOMKIT",
            "comment": s.comment,
            "natoms": s.num_atoms,
            "pbc": self._pbc_flags(context, s).tolist(),
            "cell": s.lattice_vectors.tolist(),
            "symbols": list(s.atomic_species),
            "positions_cartesian": s.cart_coords.tolist(),
            "positions_fractional": s.frac_coords.tolist(),
            "lattice_vectors": s.lattice_vectors.tolist(),
            "elements": list(s.atomic_species),
            "cartesian_positions": s.cart_coords.tolist(),
            "fractional_positions": s.frac_coords.tolist(),
            "site_properties": {
                key: np.asarray(value).tolist()
                for key, value in self.structure.site_properties.items()
            },
        }
        for key in ("fixed_atoms", "mag_moments", "velocities"):
            if getattr(s, key) is not None:
                data[key] = getattr(s, key).tolist()
        if not s.is_crystal or s._cartesian:
            # Structure.from_dict prioritizes fractional_positions when present.
            # Keep the original Cartesian representation exact, including molecules.
            data.pop("fractional_positions")
        data["coordinate_mode"] = "Cartesian" if s._cartesian else "Fractional"
        if hasattr(s, 'io_metadata'):
            data['io_metadata'] = s.io_metadata
        return json.dumps(data, indent=2, allow_nan=False,
                          default=lambda value: np.asarray(value).tolist())

    def _to_castep_string(self, context: dict) -> str:
        """Function: Serializes the structure into CASTEP .cell format.

        Function:
            Function: Serializes the structure into CASTEP .cell format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_castep_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        coord_type = context.get("coord_type", "Fractional")
        coord_format = "18.10f"
        lines = [
            f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}",
            "\n%BLOCK LATTICE_CART",
            "ang",
        ]
        lines.extend([
            f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            for v in s.lattice_vectors
        ])
        lines.append("%ENDBLOCK LATTICE_CART\n")
        block_keyword = (
            "POSITIONS_FRAC" if coord_type == "Fractional" else "POSITIONS_ABS"
        )
        coords_to_write = s.frac_coords if coord_type == "Fractional" else s.cart_coords
        lines.append(f"%BLOCK {block_keyword}")
        if coord_type == "Cartesian":
            lines.append("ang")
        moments = self._numeric_property(s, 'mag_moments', (s.num_atoms,))
        for index, (symbol, c) in enumerate(zip(s.atomic_species, coords_to_write)):
            lines.append(
                f"  {symbol:<4s} {c[0]:{coord_format}} {c[1]:{coord_format}}"
                f" {c[2]:{coord_format}}"
                + (f" SPIN={moments[index]:.12g}" if moments is not None else "")
            )
        lines.append(f"%ENDBLOCK {block_keyword}")
        if s.fixed_atoms is not None and s.fixed_atoms.any():
            lines.append("%BLOCK IONIC_CONSTRAINTS")
            counts = defaultdict(int)
            constraint_index = 0
            for atom_index, symbol in enumerate(s.atomic_species):
                counts[symbol] += 1
                for axis, fixed in enumerate(s.fixed_atoms[atom_index]):
                    if fixed:
                        constraint_index += 1
                        direction = np.eye(3, dtype=int)[axis]
                        lines.append(
                            f"{constraint_index} {symbol} {counts[symbol]} "
                            + " ".join(map(str, direction))
                        )
            lines.append("%ENDBLOCK IONIC_CONSTRAINTS")
        return "\n".join(lines) + "\n"

    def _to_gaussian_string(self, context: dict) -> str:
        """Serialize a molecular geometry without changing intramolecular distances.

        charge and multiplicity select the electronic state. Only whole-atom
        constraints can be expressed by the Gaussian Cartesian freeze column.

        Function:
            Serialize a molecular geometry without changing intramolecular
            distances.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_gaussian_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        charge, spin = self._charge_and_multiplicity(context, s)
        lines = [
            context.get("route", "# HF/6-31G"),
            "",
            self._single_line(s.comment) or "Generated by ATOMKIT",
            "",
            f"{charge} {spin}",
        ]
        for index, (symbol, position) in enumerate(
            zip(s.atomic_species, s.cart_coords)
        ):
            freeze = ""
            if s.fixed_atoms is not None:
                mask = s.fixed_atoms[index]
                if mask.any() and not mask.all():
                    raise ValueError(
                        "Gaussian Cartesian export requires whole-atom constraints."
                    )
                freeze = " -1" if mask.all() else " 0"
            lines.append(
                f" {symbol:<4s}{freeze} " + " ".join(f"{v:16.9f}" for v in position)
            )
        return "\n".join(lines) + "\n\n"

    def _to_pdb_string(self, context: dict) -> str:
        """Serialize fixed-width PDB records in the CRYST1 coordinate orientation.

        Function:
            Serialize fixed-width PDB records in the CRYST1 coordinate orientation.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_pdb_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        if s.num_atoms > 99999:
            raise ValueError("PDB atom serials exceed the five-column limit.")
        lines = []
        if np.all(self._pbc_flags(context, s)):
            cell = self._canonical_cell(s)
            parameters = s.lattice_parameters()
            values = [parameters[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")]
            fields = [
                f"{value:9.3f}" if index < 3 else f"{value:7.2f}"
                for index, value in enumerate(values)
            ]
            if any(
                len(value) != (9 if index < 3 else 7)
                for index, value in enumerate(fields)
            ):
                raise ValueError(
                    "PDB lattice parameters exceed their fixed field widths."
                )
            lines.append("CRYST1" + "".join(fields) + " P 1           1")
            coords = s.frac_coords @ cell
        else:
            coords = s.cart_coords
        occupancy = self._numeric_property(
            s, "occupancy", (s.num_atoms,), np.ones(s.num_atoms)
        )
        temperature = self._numeric_property(
            s, "b_factor", (s.num_atoms,), np.zeros(s.num_atoms)
        )
        properties = s.site_properties
        ids = properties.get('id', np.arange(1,s.num_atoms+1))
        if (len(set(ids)) != s.num_atoms or any(not isinstance(value,(int,np.integer)) or not 1 <= value <= 99999 for value in ids)):
            raise ValueError('PDB atom IDs must be unique integers in 1..99999.')
        names = properties.get('names', s.atomic_species)
        residues = properties.get('residue_names', ['MOL']*s.num_atoms)
        residue_ids = properties.get('residue_ids', ['1']*s.num_atoms)
        chains = properties.get('chain_id', ['A']*s.num_atoms)
        charges = properties.get('formal_charges',
                                 getattr(s, 'io_metadata', {}).get('formal_charges', [0]*s.num_atoms))
        if np.asarray(charges).shape != (s.num_atoms,):
            raise ValueError('PDB formal_charges must contain one integer per atom.')
        for index, (symbol, position) in enumerate(zip(s.atomic_species, coords), 1):
            coordinates = [f"{value:8.3f}" for value in position]
            if any(len(value) != 8 for value in coordinates):
                raise ValueError("PDB coordinate exceeds its eight-column field.")
            occ, temp = f"{occupancy[index-1]:6.2f}", f"{temperature[index-1]:6.2f}"
            if len(occ) != 6 or len(temp) != 6:
                raise ValueError("PDB occupancy or B factor exceeds its field width.")
            name, residue, chain = str(names[index-1]), str(residues[index-1]), str(chains[index-1])
            residue_id = re.fullmatch(r'(-?\d{1,4})([A-Za-z]?)', str(residue_ids[index-1]))
            charge = charges[index-1]
            if (not name or len(name)>4 or len(residue)>3 or len(chain)>1 or residue_id is None or
                    len(str(int(residue_id[1])))>4 or not isinstance(charge,(int,np.integer)) or abs(charge)>9):
                raise ValueError('PDB atom/residue/charge metadata exceeds the supported fields.')
            atom_name = f' {name:<3}' if len(symbol)==1 and len(name)<4 else f'{name:<4}'
            charge_field = f'{abs(charge)}{"+" if charge>0 else "-"}' if charge else '  '
            lines.append(
                f"ATOM  {ids[index-1]:5d} {atom_name} {residue:>3} {chain:1}{int(residue_id[1]):4d}{residue_id[2]:1}   "
                + "".join(coordinates)
                + occ
                + temp
                + f"          {symbol.upper():>2s}{charge_field}"
            )
        for record in getattr(s, 'io_metadata', {}).get('pdb_conect', []):
            if not record or any(value not in ids for value in record):
                raise ValueError('PDB CONECT references unavailable atom IDs.')
            lines.append('CONECT'+''.join(f'{value:5d}' for value in record))
        lines.append("END")
        return "\n".join(lines) + "\n"

    def _to_xsf_string(self, context: dict) -> str:
        """Serialize periodic PRIMCOORD or molecular ATOMS coordinates in angstroms.

        Function:
            Serialize periodic PRIMCOORD or molecular ATOMS coordinates in
            angstroms.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_xsf_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        periodic = self._pbc_flags(context, s)
        lines = [f'# {self._single_line(s.comment) or "Generated by ATOMKIT"}']
        if periodic.any():
            labels = {
                (True, True, True): "CRYSTAL",
                (True, True, False): "SLAB",
                (True, False, False): "POLYMER",
            }
            key = tuple(bool(flag) for flag in periodic)
            if key not in labels:
                raise ValueError("XSF periodic axes must be x, xy or xyz.")
            lines.extend([labels[key], "PRIMVEC"])
            lines.extend(
                " ".join(f"{v:18.10f}" for v in vector) for vector in s.lattice_vectors
            )
            lines.extend(["PRIMCOORD", f"{s.num_atoms} 1"])
        else:
            lines.append("ATOMS")
        forces = self._numeric_property(s, "forces", (s.num_atoms, 3))
        if forces is not None:
            unit = context.get("force_unit")
            if unit not in ("eV/angstrom", "hartree/angstrom"):
                raise ValueError(
                    "XSF forces require force_unit=eV/angstrom or hartree/angstrom."
                )
            forces = forces / (27.211386245988 if unit == "eV/angstrom" else 1.0)
        for index, (symbol, position) in enumerate(
            zip(s.atomic_species, s.cart_coords)
        ):
            number = periodictable.elements.symbol(symbol).number
            line = f"{number:3d} " + " ".join(f"{v:18.10f}" for v in position)
            if forces is not None:
                line += " " + " ".join(f"{v:.12g}" for v in forces[index])
            lines.append(line)
        return "\n".join(lines) + "\n"

    def _to_elk_string(self, context: dict) -> str:
        """Function: Serializes the structure into ELK format.
        Groups atoms by dynamically matching atomic species indices, ensuring order
        safety.

        Function:
            Function: Serializes the structure into ELK format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_elk_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        unique_species = list(dict.fromkeys(s.atomic_species))

        coord_format = "18.12f"
        lines = [
            f"! {self._single_line(s.comment) or 'Generated by ATOMKIT'}",
            "tasks",
            "0",
            "",
        ]
        lines.append("avec")
        vecs_bohr = s.lattice_vectors / self.BOHR_TO_ANGSTROM
        lines.extend([
            f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            for v in vecs_bohr
        ])
        lines.extend(["", "atoms", f"  {len(unique_species)} : nspecies"])
        for symbol in unique_species:
            indices = [i for i, sp in enumerate(s.atomic_species) if sp == symbol]
            lines.append(f"  '{symbol}.in' : spfname")
            lines.append(f"  {len(indices)}")
            for idx in indices:
                c = s.frac_coords[idx]
                lines.append(
                    f"  {c[0]:{coord_format}} {c[1]:{coord_format}}"
                    f" {c[2]:{coord_format}}"
                )
        return "\n".join(lines) + "\n"

    def _to_abacus_string(self, context: dict) -> str:
        """Serialize STRU with an explicit unit scale, mobility flags and moments.

        Function:
            Serialize STRU with an explicit unit scale, mobility flags and moments.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_abacus_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        symbols = list(dict.fromkeys(s.atomic_species))
        lines = ["ATOMIC_SPECIES"]
        pseudopotentials = context.get("pseudopotentials", {})
        for symbol in symbols:
            mass = periodictable.elements.symbol(symbol).mass
            pseudo = pseudopotentials.get(symbol, f"{symbol}.upf")
            lines.append(f"{symbol} {mass:.4f} {pseudo}")
        lines.extend(["", "LATTICE_CONSTANT", "1.0", "", "LATTICE_VECTORS"])
        lines.extend(
            " ".join(f"{v:15.9f}" for v in vector)
            for vector in s.lattice_vectors / self.BOHR_TO_ANGSTROM
        )
        fractional = context["coord_type"] == "Fractional"
        lines.extend(["", "ATOMIC_POSITIONS", "Direct" if fractional else "Cartesian"])
        coords = s.frac_coords if fractional else s.cart_coords / self.BOHR_TO_ANGSTROM
        moments = s.mag_moments
        if moments is not None:
            moments = np.asarray(moments, dtype=float)
            if moments.shape not in ((s.num_atoms,), (s.num_atoms, 3)) or not np.all(
                np.isfinite(moments)
            ):
                raise ValueError("ABACUS moments must have shape (N,) or (N,3).")
        velocities = self._numeric_property(s, "velocities", (s.num_atoms, 3))
        if velocities is not None:
            unit = context.get('velocity_unit', getattr(s, 'io_metadata', {}).get('velocity_unit'))
            if unit == 'angstrom/fs':
                from .abacus_reader import ATOMIC_VELOCITY
                velocities = velocities / ATOMIC_VELOCITY
            elif unit != 'atomic':
                raise ValueError("ABACUS velocities require velocity_unit=atomic or angstrom/fs.")
        for symbol in symbols:
            indices = [i for i, value in enumerate(s.atomic_species) if value == symbol]
            lines.extend(["", symbol, "0.0", str(len(indices))])
            for index in indices:
                movable = (
                    np.ones(3, dtype=int)
                    if s.fixed_atoms is None
                    else (~s.fixed_atoms[index]).astype(int)
                )
                line = (
                    " ".join(f"{v:15.9f}" for v in coords[index])
                    + "   "
                    + " ".join(map(str, movable))
                )
                if moments is not None:
                    line += " mag " + " ".join(
                        f"{v:.12g}" for v in np.atleast_1d(moments[index])
                    )
                if velocities is not None:
                    line += " v " + " ".join(f"{v:.12g}" for v in velocities[index])
                lines.append(line)
        return "\n".join(lines) + "\n"

    def _to_abinit_string(self, context: dict) -> str:
        """Function:
            Serializes the structure into ABINIT input deck format. Fully
            resolves the dual-scaling scaling anomaly by defining precise
            Bohr vectors on rprim card with a unit scaling metric on acell.

        Args:
            context (dict): Context dictionary containing config overrides.

        Returns:
            str: Cleaned and structurally valid ABINIT input segment.

        Usage:
            >>> abinit_input = writer._to_abinit_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        unique_species = list(dict.fromkeys(s.atomic_species))

        coord_format = "18.12f"
        lines = [f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}"]
        lines.append("acell 1.0 1.0 1.0 Bohr")
        lines.append("rprim")

        vecs_bohr = s.lattice_vectors / self.BOHR_TO_ANGSTROM
        for v in vecs_bohr:
            lines.append(
                f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            )

        lines.extend([f"\nnatom {s.num_atoms}", f"ntypat {len(unique_species)}"])

        znucl_list = [
            str(periodictable.elements.symbol(sp).number) for sp in unique_species
        ]
        lines.append(f"znucl {' '.join(znucl_list)}")

        typat_map = {spec: idx + 1 for idx, spec in enumerate(unique_species)}
        typat_str = " ".join([str(typat_map[sp]) for sp in s.atomic_species])
        lines.append(f"typat {typat_str}")

        fractional = context["coord_type"] == "Fractional"
        lines.append("xred" if fractional else "xcart")
        coords = s.frac_coords if fractional else s.cart_coords / self.BOHR_TO_ANGSTROM
        for c in coords:
            lines.append(
                f"  {c[0]:{coord_format}} {c[1]:{coord_format}} {c[2]:{coord_format}}"
            )
        if s.mag_moments is not None:
            moments = np.asarray(s.mag_moments, dtype=float)
            if moments.shape == (s.num_atoms,):
                vectors = np.column_stack((np.zeros((s.num_atoms,2)), moments))
                defaults = {'nsppol':2,'nspinor':1,'nspden':2}
            elif moments.shape == (s.num_atoms,3):
                vectors = moments
                defaults = {'nsppol':1,'nspinor':2,'nspden':4}
            else:
                raise ValueError('ABINIT moments require N scalars or N x 3 vectors.')
            if not np.isfinite(vectors).all():
                raise ValueError('ABINIT moments must be finite.')
            state = getattr(s,'io_metadata',{}).get('abinit_spin',defaults)
            lines.extend(f'{key} {int(state.get(key, value))}' for key,value in defaults.items())
            lines.append('spinat')
            lines.extend(' '.join(f'{v:.12g}' for v in row) for row in vectors)
        if s.velocities is not None:
            from .abacus_reader import ATOMIC_VELOCITY
            velocity = self._numeric_property(s,'velocities',(s.num_atoms,3))
            unit = context.get('velocity_unit',getattr(s,'io_metadata',{}).get('velocity_unit'))
            if unit == 'angstrom/fs':
                velocity = velocity / ATOMIC_VELOCITY
            elif unit != 'atomic':
                raise ValueError('ABINIT velocities require velocity_unit=atomic or angstrom/fs.')
            lines.append('vel')
            lines.extend(' '.join(f'{v:.12g}' for v in row) for row in velocity)
        return "\n".join(lines) + "\n"

    def _to_atat_string(self, context: dict) -> str:
        """Serialize a Cartesian reference basis, cell vectors and atomic positions.

        Function:
            Serialize a Cartesian reference basis, cell vectors and atomic
            positions.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_atat_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        lines = ["1 0 0", "0 1 0", "0 0 1"]
        lines.extend(
            " ".join(f"{value:16.9f}" for value in vector)
            for vector in s.lattice_vectors
        )
        for symbol, position in zip(s.atomic_species, s.cart_coords):
            lines.append(
                " ".join(f"{value:16.9f}" for value in position) + f" {symbol}"
            )
        return "\n".join(lines) + "\n"

    def _to_jdftx_string(self, context: dict) -> str:
        """Serialize JDFTx lattice columns in Bohr and consistent ionic positions.

        Function:
            Serialize JDFTx lattice columns in Bohr and consistent ionic positions.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_jdftx_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        vectors = s.lattice_vectors.T / self.BOHR_TO_ANGSTROM
        lines = [
            f'# {self._single_line(s.comment) or "Generated by ATOMKIT"}',
            "lattice \\",
        ]
        for index, vector in enumerate(vectors):
            line = " ".join(f"{value:16.9f}" for value in vector)
            lines.append(line + (" \\" if index < 2 else ""))
        fractional = context["coord_type"] == "Fractional"
        lines.append("coords-type " + ("Lattice" if fractional else "Cartesian"))
        coords = s.frac_coords if fractional else s.cart_coords / self.BOHR_TO_ANGSTROM
        for index, (symbol, position) in enumerate(zip(s.atomic_species, coords)):
            if s.fixed_atoms is None:
                movable = 1
            else:
                mask = s.fixed_atoms[index]
                if mask.any() and not mask.all():
                    raise ValueError(
                        "JDFTx export cannot express partial directional constraints."
                    )
                movable = int(not mask.all())
            lines.append(
                f"ion {symbol} "
                + " ".join(f"{v:16.9f}" for v in position)
                + f" {movable}"
            )
        return "\n".join(lines) + "\n"

    def _to_cpmd_string(self, context: dict) -> str:
        """Serialize CPMD geometry with explicit pseudopotential channel settings.

        lmax must map each element to S/P/D/F or the corresponding integer 0..3.
        pseudopotentials optionally supplies filenames; the channel is never guessed.

        Function:
            Serialize CPMD geometry with explicit pseudopotential channel settings.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_cpmd_string({'lmax': channels})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        self._canonical_cell(s)
        symbols = list(dict.fromkeys(s.atomic_species))
        channels = context.get("lmax", {})
        pseudos = context.get("pseudopotentials", {})
        lines = ["&SYSTEM", " CELL VECTORS"]
        lines.extend(
            " ".join(f"{v:15.9f}" for v in vector)
            for vector in s.lattice_vectors / self.BOHR_TO_ANGSTROM
        )
        lines.extend(["&END", "", "&ATOMS"])
        coords = s.cart_coords / self.BOHR_TO_ANGSTROM
        for symbol in symbols:
            channel = channels.get(symbol)
            if (
                isinstance(channel, int)
                and not isinstance(channel, bool)
                and 0 <= channel <= 3
            ):
                channel = "SPDF"[channel]
            if channel not in ("S", "P", "D", "F"):
                raise ValueError(f"CPMD lmax[{symbol!r}] must specify S, P, D or F.")
            indices = [i for i, value in enumerate(s.atomic_species) if value == symbol]
            lines.extend([
                f'*{pseudos.get(symbol,symbol+".psp")}',
                f" LMAX={channel}",
                str(len(indices)),
            ])
            lines.extend(
                " ".join(f"{v:15.9f}" for v in coords[index]) for index in indices
            )
        lines.append("&END")
        return "\n".join(lines) + "\n"

    def _to_fhi_aims_string(self, context: dict) -> str:
        """Function: Serializes the structure into FHI-aims format.

        Function:
            Function: Serializes the structure into FHI-aims format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_fhi_aims_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)

        coord_type = context.get("coord_type", "Fractional")
        coord_format = "16.9f"
        lines = [f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}"]
        periodic = self._pbc_flags(context, s)
        if not np.all(periodic):
            coord_type = "Cartesian"
        for v in s.lattice_vectors[periodic]:
            lines.append(
                f"lattice_vector {v[0]:{coord_format}} {v[1]:{coord_format}}"
                f" {v[2]:{coord_format}}"
            )
        coord_keyword = "atom_frac" if coord_type == "Fractional" else "atom"
        coords_to_write = s.frac_coords if coord_type == "Fractional" else s.cart_coords
        moments = self._numeric_property(s, 'mag_moments', (s.num_atoms,))
        charges = self._numeric_property(s, 'charges', (s.num_atoms,))
        for atom_index, (symbol, c) in enumerate(
            zip(s.atomic_species, coords_to_write)
        ):
            lines.append(
                f"{coord_keyword} {c[0]:{coord_format}} {c[1]:{coord_format}}"
                f" {c[2]:{coord_format}} {symbol}"
            )
            if moments is not None:
                lines.append(f'initial_moment {moments[atom_index]:.12g}')
            if charges is not None:
                lines.append(f'initial_charge {charges[atom_index]:.12g}')
            if s.fixed_atoms is not None:
                for axis, fixed in zip("xyz", s.fixed_atoms[atom_index]):
                    if fixed:
                        lines.append(f"constrain_relaxation {axis}")
        return "\n".join(lines) + "\n"

    def _to_orca_string(self, context: dict) -> str:
        """Serialize an ORCA molecule with explicit charge, spin and constraints.

        Function:
            Serialize an ORCA molecule with explicit charge, spin and constraints.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_orca_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        charge, spin = self._charge_and_multiplicity(context, s)
        lines = [context.get("route", "! HF def2-SVP")]
        if s.fixed_atoms is not None and s.fixed_atoms.any():
            lines.extend(["%geom", "  Constraints"])
            for index, mask in enumerate(s.fixed_atoms):
                if mask.any() and not mask.all():
                    raise ValueError(
                        "ORCA export currently requires whole-atom constraints."
                    )
                if mask.all():
                    lines.append(f"    {{ C {index} C }}")
            lines.extend(["  end", "end"])
        lines.append(f"* xyz {charge} {spin}")
        lines.extend(
            f"{symbol:4s} " + " ".join(f"{v:16.9f}" for v in position)
            for symbol, position in zip(s.atomic_species, s.cart_coords)
        )
        lines.append("*")
        return "\n".join(lines) + "\n"

    def _to_rspt_string(self, context: dict) -> str:
        """Serialize keyword-based symt.inp data with explicit Bohr length scale.

        Function:
            Serialize keyword-based symt.inp data with explicit Bohr length scale.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_rspt_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        self._canonical_cell(s)
        lines = [
            f'# {self._single_line(s.comment) or "Generated by ATOMKIT"}',
            "lengthscale",
            "1.0",
            "latticevectors",
        ]
        lines.extend(
            " ".join(f"{v:18.10f}" for v in vector)
            for vector in s.lattice_vectors.T / self.BOHR_TO_ANGSTROM
        )
        lines.extend(["atoms", str(s.num_atoms)])
        for symbol, position in zip(s.atomic_species, s.frac_coords):
            number = periodictable.elements.symbol(symbol).number
            lines.append(" ".join(f"{v:18.10f}" for v in position) + f" {number} l a")
        if "spin_axis" in context:
            axis = np.asarray(context["spin_axis"], dtype=float)
            if (
                axis.shape != (3,)
                or not np.all(np.isfinite(axis))
                or not np.linalg.norm(axis)
            ):
                raise ValueError("spin_axis must be a finite nonzero Cartesian vector.")
            lines.extend(["spinaxis", " ".join(f"{v:.12g}" for v in axis) + " c"])
        return "\n".join(lines) + "\n"

    def _to_wannier90_string(self, context: dict) -> str:
        """Function: Serializes the structure into Wannier90 input format.

        Function:
            Function: Serializes the structure into Wannier90 input format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_wannier90_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        coord_type = context.get("coord_type", "Fractional")
        coord_format = "16.9f"
        lines = [
            f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}",
            "\nbegin unit_cell_cart",
            "ang",
        ]
        lines.extend([
            f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            for v in s.lattice_vectors
        ])
        lines.append("end unit_cell_cart\n")
        coord_keyword = "atoms_frac" if coord_type == "Fractional" else "atoms_cart"
        coords_to_write = s.frac_coords if coord_type == "Fractional" else s.cart_coords
        lines.append(f"begin {coord_keyword}")
        if coord_type == "Cartesian":
            lines.append("ang")
        for symbol, c in zip(s.atomic_species, coords_to_write):
            lines.append(
                f"  {symbol:<3s} {c[0]:{coord_format}} {c[1]:{coord_format}}"
                f" {c[2]:{coord_format}}"
            )
        lines.append(f"end {coord_keyword}")
        return "\n".join(lines) + "\n"

    def _to_fleur_string(self, context: dict) -> str:
        """Serialize a complete inpgen geometry with a single Bohr scale factor.

        Function:
            Serialize a complete inpgen geometry with a single Bohr scale factor.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_fleur_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        self._canonical_cell(s)
        title = self._single_line(s.comment).replace("!", " ").lstrip("&")
        lines = [
            (title or "Generated by ATOMKIT")[:80],
            "&input cartesian=f oldfleur=f /",
        ]
        vectors = s.lattice_vectors / self.BOHR_TO_ANGSTROM
        lines.extend(" ".join(f"{v:18.10f}" for v in vector) for vector in vectors)
        lines.extend(["1.0", "1.0 1.0 1.0", str(s.num_atoms)])
        for symbol, position in zip(s.atomic_species, s.frac_coords):
            number = periodictable.elements.symbol(symbol).number
            lines.append(f"{number:3d} " + " ".join(f"{v:18.10f}" for v in position))
        lines.append("&end /")
        return "\n".join(lines) + "\n"

    def _to_openmx_string(self, context: dict) -> str:
        """Serialize OpenMX using explicit pseudopotential-dependent species data.

        species_settings must map every symbol to basis, pseudopotential and
        valence_electrons. These values cannot be inferred reliably from Z.
        Optional spin_populations of shape (N,2) override neutral initial spins.

        Function:
            Serialize OpenMX using explicit pseudopotential-dependent species data.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_openmx_string({'species_settings': settings})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        symbols = list(dict.fromkeys(s.atomic_species))
        settings = context.get("species_settings", {})
        valences = []
        lines = [f"Species.Number {len(symbols)}", "<Definition.of.Atomic.Species"]
        for symbol in symbols:
            entry = settings.get(symbol, {})
            if not all(
                key in entry
                for key in ("basis", "pseudopotential", "valence_electrons")
            ):
                raise ValueError(
                    f"OpenMX species_settings[{symbol!r}] requires basis,"
                    " pseudopotential and valence_electrons."
                )
            valence = float(entry["valence_electrons"])
            if not np.isfinite(valence) or valence <= 0:
                raise ValueError(
                    "OpenMX valence_electrons must be finite and positive."
                )
            lines.append(f'{symbol} {entry["basis"]} {entry["pseudopotential"]}')
        for symbol in s.atomic_species:
            valences.append(float(settings[symbol]["valence_electrons"]))
        valences = np.array(valences)
        moments = self._numeric_property(
            s, "mag_moments", (s.num_atoms,), np.zeros(s.num_atoms)
        )
        populations = np.asarray(
            context.get(
                "spin_populations",
                np.column_stack(((valences + moments) / 2, (valences - moments) / 2)),
            ),
            dtype=float,
        )
        if (
            populations.shape != (s.num_atoms, 2)
            or not np.all(np.isfinite(populations))
            or np.any(populations < 0)
        ):
            raise ValueError(
                "OpenMX spin_populations must be finite nonnegative (N,2) values."
            )
        if not np.allclose(populations.sum(axis=1), valences, rtol=0, atol=1e-10):
            raise ValueError(
                "OpenMX spin populations must sum to pseudopotential valence."
            )
        fractional = context["coord_type"] == "Fractional"
        lines.extend([
            "Definition.of.Atomic.Species>",
            "scf.SpinPolarization " + ("On" if np.any(populations[:, 0] != populations[:, 1]) else "Off"),
            f"Atoms.Number {s.num_atoms}",
            "Atoms.SpeciesAndCoordinates.Unit " + ("FRAC" if fractional else "Ang"),
            "<Atoms.SpeciesAndCoordinates",
        ])
        coords = s.frac_coords if fractional else s.cart_coords
        for index, (symbol, position) in enumerate(zip(s.atomic_species, coords)):
            lines.append(
                f"{index+1:4d} {symbol:<5s} "
                + " ".join(f"{v:16.9f}" for v in position)
                + " "
                + " ".join(f"{v:.12g}" for v in populations[index])
            )
        lines.extend([
            "Atoms.SpeciesAndCoordinates>",
            "Atoms.UnitVectors.Unit Ang",
            "<Atoms.UnitVectors",
        ])
        lines.extend(
            " ".join(f"{v:16.9f}" for v in vector) for vector in s.lattice_vectors
        )
        lines.append("Atoms.UnitVectors>")
        return "\n".join(lines) + "\n"

    def _to_dftbplus_string(self, context: dict) -> str:
        """Serialize plain GEN data; hsd=True embeds it in a valid HSD geometry block.

        Function:
            Serialize plain GEN data; hsd=True embeds it in a valid HSD geometry
            block.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_dftbplus_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        periodic = self._pbc_flags(context, s)
        if periodic.any() and not periodic.all():
            raise ValueError("GEN supports only fully periodic cells or clusters.")
        fractional = context["coord_type"] == "Fractional" and periodic.all()
        flag = "F" if fractional else ("S" if periodic.all() else "C")
        symbols = list(dict.fromkeys(s.atomic_species))
        types = {symbol: index + 1 for index, symbol in enumerate(symbols)}
        lines = [f"{s.num_atoms} {flag}", " ".join(symbols)]
        coords = s.frac_coords if fractional else s.cart_coords
        for index, (symbol, position) in enumerate(zip(s.atomic_species, coords), 1):
            lines.append(
                f"{index:4d} {types[symbol]:3d} "
                + " ".join(f"{v:18.10f}" for v in position)
            )
        if periodic.all():
            lines.append("0.0 0.0 0.0")
            lines.extend(
                " ".join(f"{v:18.10f}" for v in vector) for vector in s.lattice_vectors
            )
        if context.get("hsd", False):
            lines = ["Geometry = GenFormat {"] + lines + ["}"]
        return "\n".join(lines) + "\n"

    def _to_dmol3_string(self, context: dict) -> str:
        """Serialize deterministic BIOSYM CAR geometry in angstroms.

        Function:
            Serialize deterministic BIOSYM CAR geometry in angstroms.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_dmol3_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)
        lines = [
            "!BIOSYM archive 3",
            "PBC=ON" if s.is_crystal else "PBC=OFF",
            self._single_line(s.comment),
            "!DATE Generated by ATOMKIT",
        ]
        if s.is_crystal:
            cell = self._canonical_cell(s)
            parameters = s.lattice_parameters()
            lines.append(
                "PBC "
                + " ".join(
                    f"{parameters[key]:.9f}"
                    for key in ("a", "b", "c", "alpha", "beta", "gamma")
                )
            )
            coords = s.frac_coords @ cell
        else:
            coords = s.cart_coords
        charges = self._numeric_property(
            s, "charges", (s.num_atoms,), np.zeros(s.num_atoms)
        )
        for index, (symbol, position) in enumerate(zip(s.atomic_species, coords), 1):
            label = f"{symbol}{index}"
            if len(label) > 6:
                raise ValueError("CAR atom label exceeds six columns.")
            lines.append(
                f"{label:<6s}  "
                + "   ".join(f"{v:12.8f}" for v in position)
                + f" XXXX 1      xx      {symbol:<2s}  {charges[index-1]:.8f}"
            )
        lines.extend(["end", "end"])
        return "\n".join(lines) + "\n"

    def _to_ase_string(self, context: dict) -> str:
        """Function: Generates a Python script defining the structure using the ASE
        library.

        Function:
            Function: Generates a Python script defining the structure using the ASE
            library.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_ase_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context, wrap=False)

        from .ase_bridge import to_ase

        atoms = to_ase(s, context)
        lines = [
            "# Generated by ATOMKIT",
            "import json",
            "import numpy as np",
            "from ase import Atoms",
        ]
        lines.extend(["\nsymbols = []"])
        lines.extend([f"symbols.append('{sp}')" for sp in s.atomic_species])
        lines.extend([
            "",
            "structure = Atoms(",
            "    symbols=symbols,",
            f"    pbc={self._pbc_flags(context, s).tolist()},",
            "    cell=[",
        ])
        lines.extend([
            f"        [{v[0]:.8f}, {v[1]:.8f}, {v[2]:.8f}]," for v in s.lattice_vectors
        ])
        lines[-1] = lines[-1][:-1] + "],"
        lines.append("    positions=[")
        for i, c in enumerate(s.cart_coords):
            comma = "," if i < s.num_atoms - 1 else ""
            lines.append(f"        [{c[0]:.8f}, {c[1]:.8f}, {c[2]:.8f}]{comma}")
        lines.append("    ])")
        for key, value in s.site_properties.items():
            array = np.asarray(value)
            if array.dtype.kind not in "biufUS":
                raise ValueError(f"Unsupported ASE property dtype for {key}.")
            lines.append(
                f"structure.new_array({key!r}, np.array({array.tolist()!r},"
                f" dtype={array.dtype.str!r}))"
            )
        for name, setter in (('initial_charges', 'set_initial_charges'),
                             ('initial_magmoms', 'set_initial_magnetic_moments')):
            if atoms.has(name):
                lines.append(f"structure.{setter}({atoms.arrays[name].tolist()!r})")
        if atoms.has('momenta'):
            lines.append(f"structure.set_momenta({atoms.get_momenta().tolist()!r}, apply_constraint=False)")
        if atoms.constraints:
            encoded = json.dumps([c.todict() for c in atoms.constraints],
                                 default=lambda value: np.asarray(value).tolist(), allow_nan=False)
            lines.extend(["from ase.constraints import dict2constraint",
                          f"structure.set_constraint([dict2constraint(c) for c in json.loads({encoded!r})])"])
        encoded = json.dumps(atoms.info, default=lambda value: np.asarray(value).tolist(),
                             allow_nan=False)
        lines.append(f"structure.info.update(json.loads({encoded!r}))")
        if atoms.calc is not None:
            encoded = json.dumps(atoms.calc.results,
                                 default=lambda value: np.asarray(value).tolist(), allow_nan=False)
            lines.extend(["from ase.calculators.singlepoint import SinglePointCalculator",
                          f"structure.calc = SinglePointCalculator(structure, **json.loads({encoded!r}))"])
        lines.extend([
            "",
            "# To view the structure, you might use:",
            "# from ase.visualize import view",
            "# view(structure)",
        ])
        return "\n".join(lines) + "\n"

    def _to_exciting_string(self, context: dict) -> str:
        """Function: Serializes the structure into EXCITING XML format.

        Function:
            Function: Serializes the structure into EXCITING XML format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_exciting_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        unique_species = list(dict.fromkeys(s.atomic_species))

        coord_format = "18.12f"
        lines = [
            "<input>",
            f'  <title>{escape(s.comment or "Generated by ATOMKIT")}</title>',
            '  <structure speciespath="./">',
            "    <crystal>",
        ]
        vecs_bohr = s.lattice_vectors / self.BOHR_TO_ANGSTROM
        lines.extend([
            f"      <basevect> {v[0]:{coord_format}} {v[1]:{coord_format}}"
            f" {v[2]:{coord_format}} </basevect>"
            for v in vecs_bohr
        ])
        lines.append("    </crystal>")
        for symbol in unique_species:
            lines.append(f'    <species speciesfile="{symbol}.xml">')
            indices = [i for i, sp in enumerate(s.atomic_species) if sp == symbol]
            for idx in indices:
                c = s.frac_coords[idx]
                lines.append(f'      <atom coord="{c[0]:.8f} {c[1]:.8f} {c[2]:.8f}" />')
            lines.append("    </species>")
        lines.extend(["  </structure>", "</input>"])
        return "\n".join(lines) + "\n"

    def _to_wien2k_string(self, context: dict) -> str:
        """Serialize fixed-width WIEN2k P1 geometry, multiplicities and rotations.

        Function:
            Serialize fixed-width WIEN2k P1 geometry, multiplicities and rotations.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_wien2k_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)
        self._canonical_cell(s)
        if s.num_atoms > 999:
            raise ValueError("WIEN2k inequivalent atom count exceeds three columns.")
        parameters = s.lattice_parameters()
        values = [parameters[key] / self.BOHR_TO_ANGSTROM for key in ("a", "b", "c")]
        values += [parameters[key] for key in ("alpha", "beta", "gamma")]
        fields = [f"{value:10.6f}" for value in values]
        if any(len(value) != 10 for value in fields):
            raise ValueError("WIEN2k lattice parameter exceeds its fixed field width.")
        lines = [
            self._single_line(s.comment) or "Generated by ATOMKIT",
            f"P   LATTICE,NONEQUIV.ATOMS:{s.num_atoms:3d}",
            "MODE OF CALC=RELA",
            "".join(fields),
        ]
        for index, (symbol, position) in enumerate(
            zip(s.atomic_species, s.frac_coords), 1
        ):
            number = periodictable.elements.symbol(symbol).number
            lines.append(
                f"ATOM {index:3d}: X={position[0]:10.8f} "
                f"Y={position[1]:10.8f} Z={position[2]:10.8f}"
            )
            lines.append("          MULT= 1          ISPLIT= 1")
            radius = (
                0.000005
                if number > 71
                else 0.00001 if number > 36 else 0.00005 if number > 18 else 0.0001
            )
            lines.append(
                f"{symbol:<10s} NPT={781:5d}  R0={radius:9.8f} "
                f"RMT={2.0:10.4f}   Z:{float(number):10.5f}"
            )
            lines.extend([
                f"LOCAL ROT MATRIX:    {1.:9.7f} {0.:9.7f} {0.:9.7f}",
                f"                     {0.:9.7f} {1.:9.7f} {0.:9.7f}",
                f"                     {0.:9.7f} {0.:9.7f} {1.:9.7f}",
            ])
        lines.append("   0")
        return "\n".join(lines) + "\n"

    def _to_cfg_string(self, context: dict) -> str:
        """Serialize AtomEye CFG without changing atom order or overwriting masses.

        Function:
            Serialize AtomEye CFG without changing atom order or overwriting masses.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_cfg_string({})
        """
        s = self._prepared_structure(context)
        lines = [f"Number of particles = {s.num_atoms}", "A = 1.0 Angstrom"]
        for i in range(3):
            for j in range(3):
                lines.append(f"H0({i+1},{j+1}) = {s.lattice_vectors[i,j]:18.10f} A")
        lines.extend([".NO_VELOCITY.", "entry_count = 3"])
        masses = self._numeric_property(
            s, 'masses', (s.num_atoms,),
            np.array([periodictable.elements.symbol(symbol).mass for symbol in s.atomic_species])
        )
        if np.any(masses <= 0):
            raise ValueError('CFG masses must be positive.')
        for symbol, position, mass in zip(s.atomic_species, s.frac_coords, masses):
            lines.extend(
                [f"{mass:.8f}", symbol, " ".join(f"{v:.10f}" for v in position)]
            )
        return "\n".join(lines) + "\n"

    def _to_siesta_string(self, context: dict) -> str:
        """Function: Serializes the structure into SIESTA (.fdf) format.
        Explicitly links species labels directly to unique memory species
        appearances.

        Function:
            Function: Serializes the structure into SIESTA (.fdf) format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_siesta_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        unique_species = list(dict.fromkeys(s.atomic_species))

        lines = [
            f"# {self._single_line(s.comment) or 'Generated by ATOMKIT'}",
            "SystemName          ATOMKIT_Structure",
            "SystemLabel         siesta_calc",
        ]
        lines.append(f"NumberOfAtoms       {s.num_atoms}")
        lines.append(f"NumberOfSpecies     {len(unique_species)}")

        lines.append("\n%block ChemicalSpeciesLabel")
        for i, sp in enumerate(unique_species, 1):
            z = periodictable.elements.symbol(sp).number
            lines.append(f"  {i:<3d} {z:<3d} {sp}")
        lines.append("%endblock ChemicalSpeciesLabel")

        coord_format = "16.9f"

        lines.append("\nLatticeConstant 1.0 Ang")
        lines.append("%block LatticeVectors")
        for v in s.lattice_vectors:
            lines.append(
                f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            )
        lines.append("%endblock LatticeVectors")

        coord_type = context.get("coord_type", "Fractional")
        block_name = "AtomicCoordinatesAndAtomicSpecies"
        lines.append(
            "\nAtomicCoordinatesFormat "
            f" {'Fractional' if coord_type == 'Fractional' else 'Ang'}"
        )
        lines.append(f"%block {block_name}")

        species_map = {sp: i + 1 for i, sp in enumerate(unique_species)}
        coords_to_write = s.frac_coords if coord_type == "Fractional" else s.cart_coords

        for symbol, c in zip(s.atomic_species, coords_to_write):
            # Siesta Format: x y z species_index
            lines.append(
                f"  {c[0]:{coord_format}} {c[1]:{coord_format}} {c[2]:{coord_format}}"
                f" {species_map[symbol]}"
            )

        lines.append(f"%endblock {block_name}")
        return "\n".join(lines) + "\n"

    def _to_gulp_string(self, context: dict) -> str:
        """Function: Serializes the structure into GULP format.

        Function:
            Function: Serializes the structure into GULP format.
        Args:
            context: Export options; see write for coordinate modes and physical
                metadata.
        Returns:
            Serialized format text with numerical units stated by the target format.
        Usage:
            text = writer._to_gulp_string({})
        """
        context = dict(context)
        s = self._prepared_structure(context)

        coord_type = context.get("coord_type", "Fractional")
        lines = ["opti conp"]
        lines.append(
            f"title\n{self._single_line(s.comment) or 'Generated by ATOMKIT'}\nend"
        )

        coord_format = "16.9f"
        lines.append("vectors")
        for v in s.lattice_vectors:
            lines.append(
                f"  {v[0]:{coord_format}} {v[1]:{coord_format}} {v[2]:{coord_format}}"
            )

        if coord_type == "Fractional":
            lines.append("fractional")
            coords_to_write = s.frac_coords
        else:
            lines.append("cartesian")
            coords_to_write = s.cart_coords

        for symbol, c in zip(s.atomic_species, coords_to_write):
            lines.append(
                f"  {symbol:<4s} core {c[0]:{coord_format}} {c[1]:{coord_format}}"
                f" {c[2]:{coord_format}}"
            )

        return "\n".join(lines) + "\n"
