"""Exchange unweighted IFC2 (eV/Å²) and IFC3 (eV/Å³).

CANVAS takes a row-vector matrix M with L_supercell = M @ L_primitive.
Use M.T when constructing the equivalent Phonopy/Phono3py supercell. File
columns follow the supplied supercell site order. A compact row's p2s_map
anchor specifies both its primitive basis site and its reference image.

External files without geometry metadata require the corresponding primitive
and ordered supercell as inputs. Untagged datasets use the VASP-compatible
units above. Full tensors require periodic translation symmetry to fit the
CANVAS compact representation.
"""

from pathlib import Path
import warnings

import numpy as np

from canvas.phonon.force_constants import StrictForceConstants


class _SupercellMap:
    """Identify basis sites and translations modulo a row-vector supercell."""

    def __init__(self, primitive, supercell, transformation):
        matrix = np.asarray(transformation, dtype=float)
        if matrix.shape == (3,):
            matrix = np.diag(matrix)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.equal(matrix, np.rint(matrix)).all()):
            raise ValueError("Expected a finite integer 3×3 primitive-to-supercell matrix.")
        self.matrix = matrix.astype(int)
        self.repeats = abs(round(np.linalg.det(matrix)))
        self.n_prim = primitive.num_atoms
        self.n_sc = supercell.num_atoms
        pbc = np.asarray(primitive.pbc, dtype=bool)
        if tuple(supercell.pbc) != tuple(primitive.pbc):
            raise ValueError("Primitive and supercell must use the same periodic axes.")
        axes = np.flatnonzero(~pbc)
        identity = np.eye(3, dtype=int)
        if (not np.array_equal(matrix[axes], identity[axes])
                or not np.array_equal(matrix[:, axes], identity[:, axes])):
            raise ValueError("The IFC supercell mixes or replicates a nonperiodic axis.")
        if (not self.repeats or self.n_sc != self.repeats * self.n_prim
                or not np.allclose(matrix @ primitive.lattice, supercell.lattice,
                                   atol=1e-7, rtol=0)):
            raise ValueError("The supercell does not match the primitive and transformation.")
        self.primitive, self.supercell = primitive, supercell

        delta = supercell.frac_coords[:, None, :] @ matrix - primitive.frac_coords
        translation = np.rint(delta)
        translation[..., ~pbc] = 0
        residual = (delta - translation) @ primitive.lattice
        matched = ((np.linalg.norm(residual, axis=2) < 1e-6)
                   & np.equal.outer(supercell.elements, primitive.elements))
        if not np.all(matched.sum(axis=1) == 1):
            raise ValueError("The IFC supercell atoms do not uniquely match the primitive.")
        self.sites = np.argmax(matched, axis=1)
        translations = translation[np.arange(self.n_sc), self.sites].astype(int)
        self.shifts = translations @ primitive.lattice
        self.residues = self._residues(translations)
        self.lookup = {
            (site, *residue): i
            for i, (site, residue) in enumerate(zip(self.sites, self.residues))
        }
        if (len(self.lookup) != self.n_sc
                or np.any(np.bincount(self.sites, minlength=self.n_prim) != self.repeats)):
            raise ValueError("Missing or duplicate periodic images in the IFC supercell.")
        self.home = np.array([self.lookup[(site, 0, 0, 0)] for site in range(self.n_prim)])
        self.shifts[self.home] = 0.0

    def _residues(self, translations):
        numerators = translations @ np.linalg.inv(self.matrix) * self.repeats
        return np.rint(numerators).astype(int) % self.repeats

    def _translated_indices(self, residue):
        return np.array([
            self.lookup[(site, *shift)]
            for site, shift in zip(
                self.sites, (self.residues + residue) % self.repeats,
            )
        ])

    def verify_native_mapping(self, sites, shifts):
        """Check a native mapping, allowing whole supercell lattice shifts."""
        shifts = np.asarray(shifts)
        if not np.array_equal(sites, self.sites) or shifts.shape != (self.n_sc, 3):
            raise ValueError("IFC archive atom mapping differs from the supplied geometry.")
        delta = (shifts - self.shifts) @ np.linalg.inv(self.supercell.lattice)
        delta[:, self.primitive.pbc] -= np.rint(delta[:, self.primitive.pbc])
        if not np.allclose(delta @ self.supercell.lattice, 0, atol=1e-6, rtol=0):
            raise ValueError("IFC archive translations differ from the supplied geometry.")

    def checked_anchors(self, p2s):
        if p2s is None:
            return None
        p2s = np.asarray(p2s)
        if (p2s.shape != (self.n_prim,) or not np.issubdtype(p2s.dtype, np.integer)
                or np.any((p2s < 0) | (p2s >= self.n_sc))
                or len(set(self.sites[p2s])) != self.n_prim):
            raise ValueError("Invalid p2s_map: expected one anchor per primitive site.")
        return p2s

    def compact(self, tensor, order, p2s):
        """Translate each compact anchor to the home cell and order it by basis site."""
        full_shape = (self.n_sc,) * order + (3,) * order
        shape = (self.n_prim,) + full_shape[1:]
        p2s = self.checked_anchors(p2s)
        if tensor.shape == full_shape:
            return tensor[self.home]
        if tensor.shape != shape or p2s is None:
            raise ValueError(f"Expected full IFC{order} or compact IFC{order} with p2s_map.")
        result = np.empty_like(tensor)
        for row, anchor in enumerate(p2s):
            columns = self._translated_indices(self.residues[anchor])
            block = tensor[row][columns]
            if order == 3:
                block = block[:, columns]
            result[self.sites[anchor]] = block
        return result

    def full_row(self, compact, anchor, order):
        """Expand one first-atom slice using lattice translation symmetry."""
        columns = self._translated_indices(-self.residues[anchor])
        block = compact[self.sites[anchor]][columns]
        return block if order == 2 else block[:, columns]


def _finite(tensor):
    array = np.asarray(tensor)
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError("Force constants must be finite real numbers.")
    return np.asarray(array, dtype=np.float64)


def _read_text(path, mapping):
    """Parse official FC2 text and the original CANVAS compact text layout."""
    with path.open(encoding="utf-8") as stream:
        header_line = stream.readline()
        header = list(map(int, header_line.split()))
        ns, nprim = mapping.n_sc, mapping.n_prim
        legacy = header == [ns, nprim] and (
            ns != nprim or header_line.rstrip("\r\n") == f"{ns:8d} {nprim:8d}"
        )
        if legacy:
            first, second = ns, nprim
        elif header in ([ns], [ns, ns]):
            first, second = ns, ns
        elif header == [nprim, ns]:
            first, second = nprim, ns
        else:
            raise ValueError(f"{path}: force-constant dimensions do not match the cells.")

        full = not legacy and first == ns
        source_rows = {anchor: site for site, anchor in enumerate(mapping.home)}
        tensor = np.empty((nprim if full else first, second, 3, 3))
        anchors = {}
        start = stream.tell()

        def blocks():
            seen = np.zeros((first, second), dtype=bool)
            stream.seek(start)
            for _ in range(first * second):
                i, j = (int(item) - 1 for item in stream.readline().split())
                if not legacy and first != ns and 0 <= i < ns:
                    i = anchors.setdefault(i, len(anchors))
                if not (0 <= i < first and 0 <= j < second) or seen[i, j]:
                    raise ValueError(f"{path}: invalid or duplicate force-constant atom pair.")
                seen[i, j] = True
                block = np.array([
                    [float(x.replace("D", "E").replace("d", "e"))
                     for x in stream.readline().split()]
                    for _ in range(3)
                ])
                if block.shape != (3, 3) or not np.isfinite(block).all():
                    raise ValueError(f"{path}: expected a finite Cartesian 3×3 block.")
                yield i, j, block
            if any(line.strip() for line in stream):
                raise ValueError(f"{path}: unexpected records after the last IFC block.")

        for i, j, block in blocks():
            if not full or i in source_rows:
                tensor[source_rows[i] if full else i, j] = block
        if full and ns != nprim:
            for i, j, block in blocks():
                if i in source_rows:
                    continue
                relative = (mapping.residues[j] - mapping.residues[i]) % mapping.repeats
                column = mapping.lookup[(mapping.sites[j], *relative)]
                if not np.allclose(
                    block, tensor[mapping.sites[i], column], atol=1e-10, rtol=1e-8,
                ):
                    raise ValueError(f"{path}: full text IFC2 is inconsistent under translation.")
    if legacy:
        return tensor.transpose(1, 0, 2, 3)
    if full:
        return tensor
    return mapping.compact(tensor, 2, np.array(list(anchors)))


def _npz_geometry(primitive, supercell, order):
    fields = {"geometry_version": 1, "physical_unit": f"eV/angstrom^{order}"}
    for name, structure in (("primitive", primitive), ("supercell", supercell)):
        fields[f"{name}_elements"] = np.asarray(structure.elements, dtype=str)
        fields[f"{name}_pbc"] = np.asarray(structure.pbc, dtype=bool)
        fields[f"{name}_frac_coords"] = structure.frac_coords
        fields[f"{name}_masses"] = structure.masses
    return fields


def _read_npz(path, mapping, order):
    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["supercell_matrix"]
        if matrix.shape == (3,):
            matrix = np.diag(matrix)
        if not np.array_equal(matrix, mapping.matrix):
            raise ValueError("IFC archive supercell matrix differs from the supplied matrix.")
        versioned = "geometry_version" in archive
        if versioned and (
            archive["geometry_version"].item() != 1
            or archive["physical_unit"].item() != f"eV/angstrom^{order}"
        ):
            raise ValueError("Unsupported native IFC archive geometry version or unit.")
        if not versioned:
            warnings.warn(
                "Legacy IFC NPZ cannot verify elements, positions, PBC or masses.",
                UserWarning, stacklevel=3,
            )
        for name, structure in (("primitive", mapping.primitive),
                                ("supercell", mapping.supercell)):
            if not np.allclose(archive[f"{name}_lattice"], structure.lattice,
                               atol=1e-7, rtol=0):
                raise ValueError(f"IFC archive {name} lattice differs from supplied geometry.")
            if versioned:
                if (not np.array_equal(archive[f"{name}_elements"], structure.elements)
                        or not np.array_equal(archive[f"{name}_pbc"], structure.pbc)):
                    raise ValueError(f"IFC NPZ {name} elements or periodic axes differ.")
                coords = archive[f"{name}_frac_coords"]
                if coords.shape != structure.frac_coords.shape:
                    raise ValueError(f"IFC NPZ {name} atom count differs.")
                delta = coords - structure.frac_coords
                delta[:, structure.pbc] -= np.rint(delta[:, structure.pbc])
                if not np.allclose(delta @ structure.lattice, 0, atol=1e-6, rtol=0):
                    raise ValueError(f"IFC NPZ {name} positions or atom order differ.")
                if not np.allclose(archive[f"{name}_masses"], structure.masses,
                                   atol=1e-6, rtol=0):
                    warnings.warn(
                        f"IFC NPZ {name} masses differ. The unweighted IFCs are reused "
                        "with the supplied masses.",
                        UserWarning, stacklevel=3,
                    )
        shift_key = "r_lattice_shifts" if order == 2 else "r_shifts"
        shifts = archive[shift_key]
        mapping.verify_native_mapping(archive["prim_indices"], shifts)
        tensor = _finite(archive["ifc" if order == 2 else "ifc3"])
    shape = (mapping.n_prim, 3) + (mapping.n_sc, 3) * (order - 1)
    if tensor.shape != shape:
        raise ValueError(f"Expected native IFC{order} shape {shape}.")
    return tensor, shifts


def _validate_hdf5_geometry(metadata, mapping):
    if not np.array_equal(metadata["supercell_matrix"][:], mapping.matrix):
        raise ValueError("HDF5 supercell matrix differs from the supplied matrix.")
    for name, structure in (("primitive", mapping.primitive),
                            ("supercell", mapping.supercell)):
        group = metadata[name]
        if (not np.array_equal(group["elements"].asstr()[:], structure.elements)
                or not np.array_equal(group["pbc"][:], structure.pbc)
                or not np.allclose(group["lattice"][:], structure.lattice,
                                   atol=1e-7, rtol=0)):
            raise ValueError(f"HDF5 {name} atom order, cell, or periodic axes differ.")
        delta = group["fractional_positions"][:] - structure.frac_coords
        delta[:, structure.pbc] -= np.rint(delta[:, structure.pbc])
        if not np.allclose(delta @ structure.lattice, 0, atol=1e-6, rtol=0):
            raise ValueError(f"HDF5 {name} positions or atom order differ.")
        if not np.allclose(group["masses"][:], structure.masses, atol=1e-6, rtol=0):
            raise ValueError(f"HDF5 {name} masses differ from the supplied structure.")


def _hdf5():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("HDF5 force-constant exchange requires h5py.") from exc
    return h5py


def _read_hdf5(path, mapping, order):
    with _hdf5().File(path, "r") as source:
        if "canvas" in source:
            _validate_hdf5_geometry(source["canvas"], mapping)
        if "physical_unit" in source:
            unit = np.asarray(source["physical_unit"].asstr()[()]).item()
            unit = unit.lower().replace(" ", "").replace("å", "angstrom")
            unit = unit.replace("**", "^")
            if unit not in (f"ev/angstrom^{order}", f"ev/a^{order}"):
                raise ValueError(f"Unsupported IFC{order} physical unit: {unit}")
        key = "force_constants" if order == 2 else "fc3"
        if order == 2 and key not in source and "fc2" in source:
            key = "fc2"
        dataset = source[key]
        p2s = source["p2s_map"][:] if "p2s_map" in source else None
        mask = source.get("fc3_nonzero_indices") if order == 3 else None
        if mask is not None and mask.shape != dataset.shape[:3]:
            raise ValueError("Phono3py IFC3 support mask shape disagrees with the tensor.")

        def read_block(index):
            block = _finite(dataset[index])
            if mask is not None:
                support = mask[index]
                if not np.isin(support, [0, 1]).all() or np.any(block[support == 0] != 0):
                    raise ValueError("Phono3py IFC3 support mask disagrees with the tensor.")
            return block

        full_shape = (mapping.n_sc,) * order + (3,) * order
        if dataset.shape != full_shape:
            return mapping.compact(read_block(Ellipsis), order, p2s)

        mapping.checked_anchors(p2s)
        compact = np.array([read_block(i) for i in mapping.home])
        home = set(mapping.home)
        for i in range(mapping.n_sc):
            if i not in home and not np.allclose(
                read_block(i), mapping.full_row(compact, i, order), atol=1e-10, rtol=1e-8,
            ):
                raise ValueError(f"Full HDF5 IFC{order} is inconsistent under translation.")
        return compact


def _write_hdf5(filename, mapping, tensor, order, compact, *, triplet_cutoff=None):
    key = "force_constants" if order == 2 else "fc3"
    compact = compact and mapping.n_prim != mapping.n_sc
    with _hdf5().File(filename, "w") as out:
        if compact:
            out.create_dataset(key, data=tensor, compression="gzip")
        else:
            shape = (mapping.n_sc,) * order + (3,) * order
            dataset = out.create_dataset(key, shape=shape, dtype=np.float64,
                                         compression="gzip")
            for i in range(mapping.n_sc):
                dataset[i] = mapping.full_row(tensor, i, order)
        out["p2s_map"] = mapping.home
        out["physical_unit"] = [f"eV/angstrom^{order}"]
        metadata = out.create_group("canvas")
        if triplet_cutoff is not None:
            metadata.attrs["triplet_cutoff"] = float(triplet_cutoff)
        metadata["supercell_matrix"] = mapping.matrix
        for name, structure in (("primitive", mapping.primitive),
                                ("supercell", mapping.supercell)):
            group = metadata.create_group(name)
            group["lattice"] = structure.lattice
            group["fractional_positions"] = structure.frac_coords
            group["elements"] = [str(symbol) for symbol in structure.elements]
            group["pbc"] = structure.pbc
            group["masses"] = structure.masses


def read_force_constants(filename, primitive, supercell, transformation):
    """Import FC2 in eV/Å², using the input supercell order for file atoms."""
    mapping = _SupercellMap(primitive, supercell, transformation)
    path = Path(filename).expanduser()
    shifts = mapping.shifts
    if path.suffix.lower() == ".npz":
        blocks, shifts = _read_npz(path, mapping, 2)
    else:
        tensor = (_read_hdf5(path, mapping, 2)
                  if path.suffix.lower() in (".h5", ".hdf5") else _read_text(path, mapping))
        blocks = np.ascontiguousarray(tensor.transpose(0, 2, 1, 3))
    return StrictForceConstants(
        primitive, supercell, mapping.matrix, mapping.sites, shifts, blocks,
    )


def read_full_force_constants(filename, primitive, supercell, transformation):
    """Compatibility entry point for reading Phonopy IFC2."""
    return read_force_constants(filename, primitive, supercell, transformation)


def write_force_constants(filename, force_constants, *, compact=True):
    """Write standard Phonopy text or Phonopy/Phono3py FC2 HDF5."""
    path = Path(filename).expanduser()
    fc = force_constants
    mapping = _SupercellMap(fc.primitive, fc.supercell, fc.supercell_matrix)
    mapping.verify_native_mapping(fc.prim_indices, fc.r_lattice_shifts)
    tensor = _finite(fc.ifc).transpose(0, 2, 1, 3)
    if tensor.shape != (mapping.n_prim, mapping.n_sc, 3, 3):
        raise ValueError("Invalid CANVAS IFC2 dimensions.")
    if path.suffix.lower() == ".npz":
        raise ValueError("Use save_npz for the native FC2 NPZ format.")
    if path.suffix.lower() in (".hdf5", ".h5"):
        _write_hdf5(path, mapping, tensor, 2, compact)
    else:
        compact = compact and mapping.n_prim != mapping.n_sc
        indices = mapping.home if compact else np.arange(mapping.n_sc)
        with path.open("w", encoding="utf-8") as stream:
            stream.write(f"{len(indices)} {mapping.n_sc}\n")
            for k, i in enumerate(indices):
                row = tensor[k] if compact else mapping.full_row(tensor, i, 2)
                for j, block in enumerate(row):
                    stream.write(f"{i + 1} {j + 1}\n")
                    np.savetxt(stream, block, fmt="%.17e")


def read_third_order_force_constants(filename, primitive, supercell, transformation):
    """Read IFC3 in eV/Å³ and return tensor, primitive indices and image shifts."""
    mapping = _SupercellMap(primitive, supercell, transformation)
    path = Path(filename).expanduser()
    if path.suffix.lower() == ".npz":
        tensor, shifts = _read_npz(path, mapping, 3)
    elif path.suffix.lower() in (".h5", ".hdf5"):
        blocks = _read_hdf5(path, mapping, 3)
        tensor = np.ascontiguousarray(blocks.transpose(0, 3, 1, 4, 2, 5))
        shifts = mapping.shifts
    else:
        raise ValueError("IFC3 import requires Phono3py HDF5 or CANVAS NPZ.")
    return tensor, mapping.sites, shifts


def _read_native_triplet_cutoff(filename):
    """Recover CANVAS image-selection metadata when available."""
    path = Path(filename).expanduser()
    cutoff = None
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "triplet_cutoff" in archive:
                cutoff = float(archive["triplet_cutoff"])
    elif path.suffix.lower() in (".h5", ".hdf5"):
        with _hdf5().File(path, "r") as source:
            if "canvas" in source:
                cutoff = source["canvas"].attrs.get("triplet_cutoff")
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("Invalid CANVAS IFC3 triplet cutoff metadata.")
    return cutoff


def write_third_order_force_constants(filename, result, *, compact=True):
    """Write Phono3py FC3 HDF5 from a CANVAS anharmonic result."""
    path = Path(filename).expanduser()
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("Use an HDF5 extension for Phono3py IFC3.")
    mapping = _SupercellMap(result.primitive, result.supercell, result.supercell_matrix)
    mapping.verify_native_mapping(result.prim_indices, result.r_shifts)
    tensor = _finite(result.ifc3).transpose(0, 2, 4, 1, 3, 5)
    if tensor.shape != (mapping.n_prim, mapping.n_sc, mapping.n_sc, 3, 3, 3):
        raise ValueError("Invalid CANVAS IFC3 dimensions.")
    _write_hdf5(
        path, mapping, tensor, 3, compact, triplet_cutoff=result.triplet_cutoff,
    )
