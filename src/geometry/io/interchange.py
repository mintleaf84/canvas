"""Explicit dispatch for new scientific structure interchange formats."""

from __future__ import annotations

import io
import operator

import numpy as np

from .additional_readers import READ_FORMATS as ADDITIONAL_FORMATS
from .output_readers import READ_FORMATS as OUTPUT_FORMATS
from .specialized_readers import READ_FORMATS as SPECIALIZED_FORMATS
from .complex_exchange import READ_FORMATS as COMPLEX_FORMATS
from .cif_variants import READ_FORMATS as CIF_FORMATS
from .optional_trajectories import READ_FORMATS as OPTIONAL_FORMATS

READ_FORMATS = ('lammps', 'lammps-dump', 'xdatcar', 'castep', 'fhi-aims',
                'siesta', 'dftbplus', 'xsd', 'car', 'arc', 'traj', 'mol',
                'sdf', 'gro', 'res') + ADDITIONAL_FORMATS + OUTPUT_FORMATS + SPECIALIZED_FORMATS + COMPLEX_FORMATS + CIF_FORMATS + OPTIONAL_FORMATS
WRITE_FORMATS = ('lammps-dump', 'xdatcar', 'xsd', 'car', 'arc', 'traj',
                 'mol', 'sdf', 'gro', 'res')
WRITE_MULTIFRAME_FORMATS = ('xyz', 'lammps-dump', 'xdatcar', 'arc', 'traj', 'sdf')
MULTIFRAME_FORMATS = ('xyz', 'xsf', 'pdb', 'ase-json', 'nwchem', 'lammps-dump', 'xdatcar', 'arc', 'traj', 'sdf', 'mol2', 'xtd', 'cif', 'mcif', 'mmcif') + tuple(f for f in OUTPUT_FORMATS if f != 'cp2k-restart') + OPTIONAL_FORMATS
ALIASES = {'atomkit-json': 'json', 'lammps-data': 'lammps', 'lammps-dump-text': 'lammps-dump',
           'dump': 'lammps-dump', 'lammpstrj': 'lammps-dump',
           'vasp-xdatcar': 'xdatcar', 'ase-traj': 'traj', 'trajectory': 'traj',
           'gromacs': 'gro', 'shelx': 'res', 'dmol-car': 'car', 'dmol-arc': 'arc',
           'gen': 'dftbplus', 'hsd': 'dftbplus', 'aims': 'fhi-aims', 'fdf': 'siesta'}
DEFAULT_FILENAMES = {'lammps-dump': 'trajectory.lammpstrj', 'xdatcar': 'XDATCAR',
                     'xsd': 'structure.xsd', 'car': 'structure.car',
                     'arc': 'trajectory.arc', 'traj': 'trajectory.traj',
                     'mol': 'molecule.mol', 'sdf': 'molecules.sdf',
                     'gro': 'structure.gro', 'res': 'structure.res'}
SUFFIXES = {'.abi': 'abinit', '.xv': 'siesta-xv', '.data': 'lammps', '.dump': 'lammps-dump', '.lammpstrj': 'lammps-dump',
            '.xdatcar': 'xdatcar', '.gen': 'dftbplus', '.fdf': 'siesta',
            '.xsd': 'xsd', '.car': 'car', '.arc': 'arc', '.traj': 'traj',
            '.mol': 'mol', '.sdf': 'sdf', '.gro': 'gro', '.res': 'res'}


def read_xdatcar_atoms(filename, index):
    """Read XDATCAR directly for both structure and compact trajectory consumers."""
    from .series import read_xdatcar

    if index is not None:
        if isinstance(index, (bool, np.bool_)):
            raise TypeError('Frame index must be an integer or None.')
        index = operator.index(index)
    frames = read_xdatcar(filename)
    return frames if index is None else frames[index]


def read(filename, format_name, structure_class, **options):
    """Function: Read a selected frame using an explicitly chosen protocol.

    Args:
        filename: Input path, including binary paths for ASE trajectory.
        format_name: Canonical interchange format.
        structure_class: Core structure constructor.
        **options: index=0 by default; None selects all; negative integers allowed.
    Returns:
        Selected structure or ordered list.
    Usage:
        structure = read(path, 'xdatcar', Structure, index=-1)
    """
    if format_name in OPTIONAL_FORMATS:
        from .optional_trajectories import read as parse
    elif format_name in CIF_FORMATS:
        from .cif_variants import read as parse
    elif format_name in COMPLEX_FORMATS:
        from .complex_exchange import read as parse
    elif format_name in SPECIALIZED_FORMATS:
        from .specialized_readers import read as parse
    elif format_name in OUTPUT_FORMATS:
        from .output_readers import read as parse
    elif format_name in ADDITIONAL_FORMATS:
        from .additional_readers import read as parse
    elif format_name in ('lammps', 'lammps-dump'):
        from canvas.geometry.io.lammps import read as parse
    elif format_name in ('castep', 'fhi-aims', 'siesta', 'dftbplus'):
        from canvas.geometry.io.solver_readers import read as parse
    elif format_name == 'xdatcar':
        from canvas.geometry.io.ase_bridge import from_ase
        index = options.pop('index', 0)
        atoms = read_xdatcar_atoms(filename, index)
        return ([from_ase(frame, structure_class) for frame in atoms]
                if index is None else from_ase(atoms, structure_class))
    else:
        from canvas.geometry.io.exchange import read as parse
    return parse(filename, format_name, structure_class, **options)


def write(frames, format_name, **options):
    """Function: Serialize a fully validated ordered structure series in memory.

    Args:
        frames: Nonempty ordered core structures, never mutated.
        format_name: Canonical protocol identifier.
        **options: Format-specific explicit settings.
    Returns:
        UTF-8 text or native binary trajectory bytes.
    Usage:
        content = write(frames, 'traj')
    """
    if not frames:
        raise ValueError('Export requires at least one frame.')
    if len(frames) > 1 and format_name not in WRITE_MULTIFRAME_FORMATS:
        raise ValueError(f'{format_name} does not support a frame series.')
    if format_name == 'lammps-dump':
        from canvas.geometry.io.lammps import write as serialize
    elif format_name == 'xdatcar':
        from .series import write_vasp_xdatcar
        from canvas.geometry.io.ase_bridge import to_ase
        reference = frames[0]
        for frame in frames:
            if (frame.atomic_species != reference.atomic_species or
                    not np.allclose(frame.lattice_vectors, reference.lattice_vectors,
                                    rtol=0, atol=1e-10)):
                raise ValueError('XDATCAR requires identical cell, species and atom ordering in every frame.')
            if not np.all(getattr(frame, 'pbc', [frame.is_crystal] * 3)):
                raise ValueError('XDATCAR requires three periodic directions.')
            if frame.fixed_atoms is not None and np.any(frame.fixed_atoms):
                raise ValueError('XDATCAR cannot preserve fixed_atoms constraints.')
        buffer = io.StringIO()
        write_vasp_xdatcar(buffer, [to_ase(frame, options) for frame in frames])
        return buffer.getvalue()
    else:
        from canvas.geometry.io.exchange import write as serialize
    return serialize(frames, format_name, **options)
