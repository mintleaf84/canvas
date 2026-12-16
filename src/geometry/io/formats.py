# backend/core/structure_config.py
# PRESERVED CODE NOTICE - DO NOT DELETE: Format Metadata & Writer Mapping Config

from canvas.geometry.configuration import get_settings as _get_settings

# ==============================================================================
# 1. 格式元数据 (用于 UI 显示)
# ==============================================================================
FORMAT_METADATA = {
    "vasp":     {"name": "VASP", "ext": ".vasp"},
    "qe":       {"name": "Quantum Espresso", "ext": ".in"},
    "cif":      {"name": "CIF", "ext": ".cif"},
    "xyz":      {"name": "XYZ", "ext": ".xyz"},
    "pdb":      {"name": "PDB", "ext": ".pdb"},
    "gjf":      {"name": "Gaussian", "ext": ".gjf"},
    "cp2k":     {"name": "CP2K", "ext": ".inp"},
    "xsf":      {"name": "XCrySDen", "ext": ".xsf"},
    "abacus":   {"name": "ABACUS", "ext": ".stru"},
    "lammps": {"name": "LAMMPS Data", "ext": ".data"},
    "lammps-dump": {"name": "LAMMPS Dump", "ext": ".lammpstrj"},
    "xdatcar": {"name": "VASP XDATCAR", "ext": ".xdatcar"},
    "castep": {"name": "CASTEP Cell", "ext": ".cell"},
    "fhi-aims": {"name": "FHI-aims Geometry", "ext": ".in"},
    "siesta": {"name": "SIESTA FDF", "ext": ".fdf"},
    "dftbplus": {"name": "DFTB+ GEN/HSD", "ext": ".gen"},
    "xsd": {"name": "Materials Studio XSD", "ext": ".xsd"},
    "car": {"name": "BIOSYM CAR", "ext": ".car"},
    "arc": {"name": "BIOSYM ARC", "ext": ".arc"},
    "traj": {"name": "ASE Trajectory", "ext": ".traj"},
    "mol": {"name": "MDL MOL", "ext": ".mol"},
    "sdf": {"name": "MDL SDF", "ext": ".sdf"},
    "gro": {"name": "GROMACS GRO", "ext": ".gro"},
    "res": {"name": "SHELX/AIRSS RES", "ext": ".res"},
}

# 别名，将它们映射到主格式名称
ALIASES = {"gaussian": "gjf"}


# ==============================================================================
# 2. 格式写入器配置 (用于后端逻辑)
# ==============================================================================

# 映射格式名称到 StructureWriter 类中的写入方法名称
FORMAT_WRITERS_MAP = {
    'vasp': '_to_vasp_string', 'qe': '_to_qe_string', 'lammps': '_to_lammps_string',
    'cif': '_to_cif_string', 'xyz': '_to_extxyz_string', 'cp2k': '_to_cp2k_string',
    'nwchem': '_to_nwchem_string', 'crystal': '_to_crystal_string', 'json': '_to_json_string',
    'castep': '_to_castep_string', 'gjf': '_to_gaussian_string', 'gaussian': '_to_gaussian_string',
    'pdb': '_to_pdb_string', 'elk': '_to_elk_string', 'abacus': '_to_abacus_string',
    'abinit': '_to_abinit_string', 'atat': '_to_atat_string', 'jdftx': '_to_jdftx_string',
    'cpmd': '_to_cpmd_string', 'fhi-aims': '_to_fhi_aims_string', 'orca': '_to_orca_string',
    'rspt': '_to_rspt_string', 'wannier90': '_to_wannier90_string', 'fleur': '_to_fleur_string',
    'openmx': '_to_openmx_string', 'dftbplus': '_to_dftbplus_string', 'dmol3': '_to_dmol3_string',
    'ase': '_to_ase_string', 'exciting': '_to_exciting_string', 'wien2k': '_to_wien2k_string',
    'cfg': '_to_cfg_string',
}

# 定义哪些格式有特定的坐标系偏好
COORD_PREFERENCES_MAP = {
    'cif': ['Fractional'],
    'xyz': ['Cartesian'],
    'pdb': ['Cartesian'],
    'lammps': ['Cartesian'],
    'gaussian': ['Cartesian'],
    'gjf': ['Cartesian'],
    'orca': ['Cartesian'],
}


FORMAT_READERS_MAP = {
    'vasp': '_from_vasp_string',
#    'cif': '_from_cif_string',
    'xyz': '_from_xyz_string',
}




__all__ = [
    "FORMAT_METADATA", "ALIASES", "FORMAT_WRITERS_MAP", "COORD_PREFERENCES_MAP",
    "MP_API_KEY", "DEFAULT_VACUUM_SIZE",
]


def __getattr__(name):
    """Function: Preserve legacy configuration attributes as current core defaults.

    Args: name: MP_API_KEY or DEFAULT_VACUUM_SIZE.
    Returns: The configured key or vacuum length in angstroms.
    Usage: from canvas.geometry.io.formats import DEFAULT_VACUUM_SIZE.
    """
    if name == "MP_API_KEY":
        return _get_settings().mp_api_key
    if name == "DEFAULT_VACUUM_SIZE":
        return _get_settings().default_vacuum_size
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Function: Keep legacy defaults discoverable without importing application code.

    Args: None. Returns: Sorted module attribute names. Usage: dir(formats).
    """
    return sorted(set(globals()) | set(__all__))
