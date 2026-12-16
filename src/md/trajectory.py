"""Native CANVAS ExtXYZ ingestion, concatenation, and coordinate unwrapping.

Cells use row-wise lattice vectors and coordinates are Cartesian Angstroms.
Frame metadata retains periodic boundaries, time, velocities, and forces.
"""

from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


# Native MD scalar metadata in the trajectory header, in eV, K and GPa.
THERMO_COLUMNS = {
    "potential_energies": "CanvasPotentialEnergyEV",
    "kinetic_energies": "CanvasKineticEnergyEV",
    "temperatures": "CanvasTemperatureK",
    "conserved_quantities": "CanvasConservedEnergyEV",
    "pressures": "CanvasPressureGPa",
}


def unwrap_trajectory_coordinates(
    coords: np.ndarray,
    cells: np.ndarray,
    pbc: Sequence[bool] = (True, True, True),
) -> np.ndarray:
    """Unwraps periodic boundary crossing discontinuities to form continuous Cartesian trajectories."""
    n_frames, _, _ = coords.shape
    flags = np.asarray(pbc, dtype=bool)
    if n_frames <= 1 or len(cells) == 0 or not flags.any():
        return coords.copy()

    unwrapped_coords = np.zeros_like(coords, dtype=np.float64)
    unwrapped_coords[0] = coords[0].copy()

    inv_cells = np.zeros_like(cells, dtype=np.float64)
    for i in range(n_frames):
        inv_cells[i] = np.linalg.inv(cells[i])

    curr_frac = coords[0] @ inv_cells[0]

    for k in range(1, n_frames):
        next_frac = coords[k] @ inv_cells[k]
        delta_frac = next_frac - (coords[k - 1] @ inv_cells[k - 1])
        delta_frac[:, flags] -= np.round(delta_frac[:, flags])
        curr_frac += delta_frac
        unwrapped_coords[k] = curr_frac @ cells[k]

    return unwrapped_coords


def _extxyz_layout(properties):
    """Return the column slices and row width declared in an ExtXYZ header."""
    tokens = properties.split(":")
    if len(tokens) % 3:
        raise ValueError("Malformed ExtXYZ Properties layout.")
    layout = {}
    offset = 0
    for name, _, value in zip(tokens[::3], tokens[1::3], tokens[2::3]):
        width = int(value)
        if width < 1:
            raise ValueError("ExtXYZ property widths must be positive.")
        layout[name] = slice(offset, offset + width)
        offset += width
    for key, width in (("species", 1), ("pos", 3)):
        if key not in layout or layout[key].stop - layout[key].start != width:
            raise ValueError("ExtXYZ requires species and pos properties.")
    return layout, offset


def _iter_extxyz_frames(filepath, skip_frames=0, stride=1, end_frame=None):
    """Yield one validated ExtXYZ frame at a time in source order."""
    elements = None
    boundary = None
    unwrapped = None
    path = Path(filepath).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        frame = 0
        while end_frame is None or frame < end_frame:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            count = int(line)
            if count <= 0:
                raise ValueError("Trajectory frames must contain atoms.")
            header = handle.readline()
            if not header:
                raise EOFError("Missing XYZ frame header.")
            meta = dict(token.split("=", 1) for token in shlex.split(header) if "=" in token)
            cell = np.array([float(x) for x in meta.get("Lattice", "1 0 0 0 1 0 0 0 1").split()]).reshape(3, 3)
            flags = tuple(x.upper() in ("T", "TRUE", "1") for x in meta.get("pbc", "T T T" if "Lattice" in meta else "F F F").split())
            if len(flags) != 3 or not np.all(np.isfinite(cell)) or abs(np.linalg.det(cell)) < 1e-10:
                raise ValueError("Invalid cell or PBC in trajectory.")
            current_unwrapped = meta.get("Unwrapped", "F").upper() in ("T", "TRUE", "1")
            if boundary is None:
                boundary, unwrapped = flags, current_unwrapped
            elif flags != boundary or current_unwrapped != unwrapped:
                raise ValueError("PBC or wrapping convention changes across trajectory frames.")
            layout, offset = _extxyz_layout(
                meta.get("Properties", "species:S:1:pos:R:3")
            )
            rows = []
            for _ in range(count):
                row = handle.readline().split()
                if len(row) < offset:
                    raise EOFError("Truncated XYZ atom record.")
                rows.append(row)
            elems = [row[layout["species"]][0] for row in rows]
            if elements is None:
                elements = elems
            elif elems != elements:
                raise ValueError("Atom identity or ordering changes across trajectory frames.")
            if frame >= skip_frames and (frame - skip_frames) % stride == 0:
                pos = np.array([[float(x) for x in row[layout["pos"]]] for row in rows])
                if pos.shape != (count, 3) or not np.all(np.isfinite(pos)):
                    raise ValueError("Invalid trajectory coordinates.")
                time = meta.get("Time", meta.get("time"))
                vectors = []
                for names in (("vel", "velo", "velocities"), ("forces",)):
                    field = next((layout[n] for n in names if n in layout), None)
                    vectors.append(
                        np.array([row[field] for row in rows], dtype=float)
                        if field is not None else None
                    )
                velocity, force = vectors
                if velocity is not None:
                    unit = meta.get("velocity_unit", "angstrom/fs")
                    if unit == "m/s":
                        velocity *= 1e-5
                    elif unit != "angstrom/fs":
                        raise ValueError(f"Unsupported trajectory velocity unit {unit!r}.")
                yield (
                    pos, cell, elements, flags, unwrapped, int(meta.get("Frame", frame+1)),
                    float(time) if time is not None else None, velocity, force, meta,
                )
            frame += 1


def _parse_extxyz_trajectory(
    filepath: Union[str, Path],
    skip_frames: int = 0,
    stride: int = 1,
    _metadata: Optional[Dict[str, Any]] = None,
    end_frame: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], List[Optional[float]]]:
    """Read ExtXYZ property layouts and validate atom identity across frames."""
    if int(stride) != stride or stride <= 0 or int(skip_frames) != skip_frames or skip_frames < 0:
        raise ValueError("Stride must be positive and skipped frames nonnegative integers.")
    coords, cells, times, velocities, forces, frame_ids = [], [], [], [], [], []
    thermo = {name: [] for name in THERMO_COLUMNS}
    for record in _iter_extxyz_frames(filepath, skip_frames, stride, end_frame):
        pos, cell, elements, boundary, unwrapped, index, time, vel, force, meta = record
        coords.append(pos)
        cells.append(cell)
        frame_ids.append(index)
        times.append(time)
        velocities.append(vel)
        forces.append(force)
        for name, key in THERMO_COLUMNS.items():
            thermo[name].append(float(meta[key]) if key in meta else np.nan)
    if not coords:
        raise ValueError("No trajectory frames selected.")
    if _metadata is not None:
        _metadata.update(pbc=boundary, unwrapped=unwrapped,frame_ids=np.asarray(frame_ids,int),
                         thermo={name:np.asarray(values) for name,values in thermo.items()
                                 if np.isfinite(values).all()})
        for key, values in (("velocities", velocities), ("forces", forces)):
            if any(v is not None for v in values) and not all(v is not None for v in values):
                raise ValueError("Trajectory properties must be present consistently in all frames.")
            data = np.array(values) if values[0] is not None else None
            if data is not None and (data.shape != np.shape(coords) or not np.all(np.isfinite(data))):
                raise ValueError(f"Invalid trajectory {key} array.")
            _metadata[key] = data
    return coords, cells, elements or [], times


def concat_extxyz_files(
    input_files: Sequence[Union[str, Path]],
    output_file: Union[str, Path],
    drop_first_frame_on_continuation: bool = True,
) -> None:
    """Concatenates multiple ExtXYZ trajectory files on disk using low-memory streaming I/O."""
    if not input_files:
        raise ValueError("input_files sequence cannot be empty.")

    out_p = Path(output_file).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ref_natoms: Optional[int] = None
    ref_elements: Optional[List[str]] = None

    if out_p in [Path(f).expanduser().resolve() for f in input_files]:
        raise ValueError("Concatenation output must differ from every input file.")
    with open(out_p, "w", encoding="utf-8") as out_f:
        for file_idx, fpath in enumerate(input_files):
            in_p = Path(fpath).expanduser().resolve()
            if not in_p.is_file():
                raise FileNotFoundError(f"Trajectory file does not exist: '{in_p}'")

            with open(in_p, "r", encoding="utf-8") as in_f:
                frame_count = 0
                while True:
                    line_natoms = in_f.readline()
                    if not line_natoms:
                        break

                    line_str = line_natoms.strip()
                    if not line_str:
                        continue

                    natoms = int(line_str)
                    comment_line = in_f.readline()
                    if not comment_line:
                        raise EOFError("Missing continuation frame header.")

                    if ref_natoms is None:
                        ref_natoms = natoms
                    elif natoms != ref_natoms:
                        raise ValueError(
                            f"Isomorphous mismatch: File '{in_p.name}' contains {natoms} atoms, "
                            f"expected {ref_natoms} atoms."
                        )

                    species_column, row_width = 0, 4
                    if "Properties=" in comment_line:
                        metadata = dict(
                            token.split("=", 1) for token in shlex.split(comment_line)
                            if "=" in token
                        )
                        if "Properties" in metadata:
                            layout, row_width = _extxyz_layout(metadata["Properties"])
                            species_column = layout["species"].start

                    atom_lines = []
                    curr_elements = []
                    for _ in range(natoms):
                        aline = in_f.readline()
                        values = aline.split()
                        if len(values) < row_width:
                            raise EOFError("Truncated continuation atom record.")
                        atom_lines.append(aline)
                        curr_elements.append(values[species_column])

                    if ref_elements is None:
                        ref_elements = curr_elements
                    elif curr_elements != ref_elements:
                        raise ValueError(
                            f"Element sequence mismatch: File '{in_p.name}' at frame {frame_count} "
                            f"does not match reference element ordering."
                        )

                    if file_idx > 0 and frame_count == 0 and drop_first_frame_on_continuation:
                        frame_count += 1
                        continue

                    out_f.write(line_natoms)
                    out_f.write(comment_line)
                    out_f.writelines(atom_lines)

                    frame_count += 1


def read_xdatcar(filename, end_frame=None):
    """Return Cartesian positions, row cells, symbols and original XDATCAR frame IDs.

    Supports VASP 5 Direct/Cartesian frames and repeated cell headers. A
    Cartesian block uses the POSCAR scale; a Direct block uses the full cell.
    """
    import re

    def read_header(first, stream):
        if not first:
            raise ValueError("Missing XDATCAR header.")
        scale = np.asarray(stream.readline().split(),float)
        lattice = np.array([stream.readline().split() for _ in range(3)],float)
        if scale.shape == (1,) and scale[0]<0:
            scale = np.array([np.cbrt(-scale[0]/abs(np.linalg.det(lattice)))])
        if scale.shape not in ((1,),(3,)) or np.any(scale<=0):
            raise ValueError("XDATCAR scale must be positive or a nonzero target volume.")
        symbols = stream.readline().split()
        counts = [int(entry) for entry in stream.readline().split()]
        if len(symbols)!=len(counts) or not counts or any(c<0 for c in counts) or sum(counts)<1:
            raise ValueError("XDATCAR requires a VASP 5 element/count header.")
        return lattice*scale,scale,[s for s,n in zip(symbols,counts) for _ in range(n)]

    coords, cells, frame_ids = [], [], []
    mode_pattern = re.compile(r"^\s*(Direct|Cartesian)\s+configuration\s*=\s*(\d+)\s*$",re.I)
    with Path(filename).open(encoding="utf-8") as stream:
        cell, scale, elements = read_header(stream.readline(),stream)
        for line in stream:
            if not line.strip():
                continue
            match = mode_pattern.fullmatch(line)
            if match is None:
                cell,scale,sequence = read_header(line,stream)
                if sequence != elements:
                    raise ValueError("Element order changes in XDATCAR.")
                match = mode_pattern.fullmatch(stream.readline())
            if match is None:
                raise ValueError("Expected an XDATCAR configuration marker.")
            values = np.array([stream.readline().split()[:3] for _ in elements],float)
            if values.shape != (len(elements),3) or not np.isfinite(values).all():
                raise ValueError("Incomplete or invalid XDATCAR coordinates.")
            coords.append(values@cell if match[1].lower()=="direct" else values*scale)
            cells.append(cell)
            frame_ids.append(int(match[2]))
            if end_frame is not None and len(coords)>=end_frame:
                break
    if not coords:
        raise ValueError("XDATCAR contains no frames.")
    return np.array(coords),np.array(cells),elements,np.array(frame_ids)


def read_pcdat(filename):
    """Read the first PCDAT RDF block, using the native distance conversion."""
    with Path(filename).open(encoding="utf-8") as stream:
        for _ in range(6):
            stream.readline()
        count = int(stream.readline().split()[0])
        unit = float(stream.readline().split()[0])
        increment = float(stream.readline().split()[0])
        if not 1 <= count <= 10_000_000 or not np.isfinite([unit,increment]).all() or min(unit,increment)<=0:
            raise ValueError("Invalid PCDAT count or distance units.")
        for _ in range(3):
            stream.readline()
        values = np.array([float(stream.readline().split()[0]) for _ in range(count)])
    if not np.isfinite(values).all():
        raise ValueError("PCDAT RDF contains non-finite values.")
    return dict(distance_a=np.arange(count)*increment/unit, rdf=values)


def read_indexed_velocities(filename, frames, atoms):
    """Read ordered one-based frame/atom rows with Cartesian velocity in Å/ps."""
    rows = np.loadtxt(filename,ndmin=2)
    expected = np.column_stack((np.repeat(np.arange(1,frames+1),atoms),
                                np.tile(np.arange(1,atoms+1),frames)))
    if rows.shape != (frames*atoms,5) or not np.array_equal(rows[:,:2],expected) or not np.isfinite(rows).all():
        raise ValueError("Velocity file must contain every original frame and atom in order.")
    return rows[:,2:].reshape(frames,atoms,3)/1000


def export_trajectory(coords, cells, elements, pbc, source_frames, atom_ids,
                      format, output, unwrapped):
    """Export selected frames, preserving source IDs in ExtXYZ and metadata."""
    from canvas.core.structure import Structure

    target = Path(output)
    def structure(xyz,cell,labels):
        return Structure._from_native(lattice=cell,frac_coords=xyz@np.linalg.inv(cell),
                         elements=list(labels),pbc_dimension=sum(pbc))

    if format == "frames":
        target.mkdir(parents=True,exist_ok=True)
        files = []
        for frame,x,h in zip(source_frames,coords,cells):
            path = target/f"TRAJECTORY_{frame:05d}.vasp"
            frac = x@np.linalg.inv(h)
            frac[:,np.asarray(pbc,bool)] %= 1
            structure(frac@h,h,elements).to_poscar(path)
            files.append(str(path))
        return files
    target.parent.mkdir(parents=True,exist_ok=True)
    if format == "poscar":
        # The aggregate POSCAR holds one cell with each atom's path in adjacent rows.
        cartesian = coords.transpose(1,0,2).reshape(-1,3)
        structure(cartesian,cells[0],np.repeat(elements,len(coords))).to_poscar(target,direct=False)
    elif format == "extxyz":
        with target.open("w",encoding="utf-8") as out:
            for frame,x,h in zip(source_frames,coords,cells):
                cell = " ".join(f"{v:.16g}" for v in h.ravel())
                flags = " ".join("T" if v else "F" for v in pbc)
                out.write(f'{len(elements)}\nLattice="{cell}" pbc="{flags}" Frame={frame} '
                          f'Unwrapped={"T" if unwrapped else "F"} Properties=species:S:1:pos:R:3:id:I:1\n')
                for symbol, row, i in zip(elements,x,atom_ids):
                    out.write(f'{symbol} {row[0]:.16g} {row[1]:.16g} {row[2]:.16g} {i}\n')
    elif format == "pdb":
        if len(elements)>99999 or np.any(coords<-999.999) or np.any(coords>9999.999):
            raise ValueError("PDB serial or coordinate would exceed its fixed-width field.")
        with target.open("w",encoding="utf-8") as out:
            for index,(x,h) in enumerate(zip(coords,cells),1):
                lens = np.linalg.norm(h,axis=1)
                unit = h/lens[:,None]
                angles = np.degrees(np.arccos(np.clip(np.sum(unit*np.roll(unit,1,axis=0),axis=1),-1,1)))[[2,0,1]]
                out.write(f'MODEL     {index:4d}\n')
                out.write('CRYST1'+''.join(f'{v:9.3f}' for v in lens)+''.join(f'{v:7.2f}' for v in angles)+' P 1           1\n')
                for j,(symbol,row) in enumerate(zip(elements,x),1):
                    position = ''.join(f'{v:8.3f}' for v in row)
                    out.write(f'ATOM  {j:5d} {symbol:>4s} MOL A   1    {position}  1.00  0.00          {symbol:>2s}\n')
                out.write('TER\nENDMDL\n')
    else:
        raise ValueError("Trajectory export format must be frames, poscar, pdb or extxyz.")
    return [str(target)]
