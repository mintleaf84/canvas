"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Multi-Atomic Harmonic Lattice Dynamics, Strict Phase Phonon Engine,
Spectral Band Unfolding, Non-Linear Mechanics, MD Interoperability,
Quasi-Harmonic Thermodynamics, Neural Network Potential Training &
Multi-Dimensional Symmetry-Constrained Structure Prediction (Crystor).
"""

import logging
import warnings

# Suppress benign third-party tensor warnings during initialization
warnings.filterwarnings("ignore", category=UserWarning, module="e3nn")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", message=".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*")
warnings.filterwarnings("ignore", message=".*cuequivariance.*")

for logger_name in ("e3nn", "mace", "cuequivariance"):
    logging.getLogger(logger_name).setLevel(logging.ERROR)

# -----------------------------------------------------------------------------
# 1. Package Metadata & Physical Constants
# -----------------------------------------------------------------------------
from canvas.settings import (
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_LOG,
    DEFAULT_OUTPUT_TRAJ,
    DEFAULT_PBC_DIMENSION,
    DEFAULT_PREFIX,
    DEFAULT_RELAXED_STRUCTURE,
    DEFAULT_STRUCTURE,
    __affiliation__,
    __author__,
    __date__,
    __description__,
    __url__,
    __version__,
)
from canvas.constants import (
    ACCELERATION_FACTOR,
    ATOMIC_MASS_MAP,
    BOLTZMANN_CONSTANT_EV_K,
    EV_AMU_ANG2_TO_THZ,
    EV_PER_ANGSTROM_CUBED_TO_GPA,
    HBAR_PLANCK_EV_PER_THZ,
    THZ_TO_CM_MINUS_ONE,
    VELOCITY_SQUARED_TO_EV,
)

_META_AND_CONSTANTS = [
    "__version__",
    "__date__",
    "__author__",
    "__affiliation__",
    "__url__",
    "__description__",
    "DEFAULT_MANIFEST",
    "DEFAULT_STRUCTURE",
    "DEFAULT_RELAXED_STRUCTURE",
    "DEFAULT_PREFIX",
    "DEFAULT_OUTPUT_LOG",
    "DEFAULT_OUTPUT_TRAJ",
    "DEFAULT_DEVICE",
    "DEFAULT_DTYPE",
    "DEFAULT_PBC_DIMENSION",
    "EV_PER_ANGSTROM_CUBED_TO_GPA",
    "BOLTZMANN_CONSTANT_EV_K",
    "ACCELERATION_FACTOR",
    "VELOCITY_SQUARED_TO_EV",
    "EV_AMU_ANG2_TO_THZ",
    "THZ_TO_CM_MINUS_ONE",
    "HBAR_PLANCK_EV_PER_THZ",
    "ATOMIC_MASS_MAP",
]

# -----------------------------------------------------------------------------
# 2. Core Entities & Controller Architecture
# -----------------------------------------------------------------------------
from canvas.core.structure import (
    ExtXYZWriter,
    Structure,
    read_extxyz,
    read_poscar,
    write_extxyz,
    write_poscar,
)
from canvas.core.builder import StructureBuilder
from canvas.core.selector import AtomGroup, AtomSelector
from canvas.controller import CalculateController
from canvas.exceptions import CANVASException, ConvergenceReached, GeometryError

_CORE_EXPORTS = [
    "Structure",
    "StructureBuilder",
    "AtomSelector",
    "AtomGroup",
    "CalculateController",
    "CANVASException",
    "GeometryError",
    "ConvergenceReached",
    "read_poscar",
    "write_poscar",
    "read_extxyz",
    "write_extxyz",
    "ExtXYZWriter",
]

# -----------------------------------------------------------------------------
# 3. Interatomic Potentials
# -----------------------------------------------------------------------------
from canvas.potentials.base import BasePotential
from canvas.potentials.eam import EAMPotential
from canvas.potentials.sw import SWPotential
from canvas.potentials.meam import MEAMPotential
from canvas.potentials.tersoff import TersoffPotential
from canvas.potentials.lennard_jones import LennardJonesPotential
from canvas.potentials.mace import MACEPotential

_POT_EXPORTS = [
    "BasePotential",
    "EAMPotential",
    "SWPotential",
    "MEAMPotential",
    "TersoffPotential",
    "LennardJonesPotential",
    "MACEPotential",
]

# -----------------------------------------------------------------------------
# 4. Functional Engines (Unified Subpackage Cascade Assembly)
# -----------------------------------------------------------------------------
# Structural Relaxation & Geometry Optimization
from canvas.relax import *
from canvas.relax import __all__ as _relax_all

# Lattice Dynamics (Phonon)
from canvas.phonon import *
from canvas.phonon import __all__ as _phonon_all

# Anharmonic Lattice Dynamics & Three-Phonon Scattering (Anharmonic)
from canvas.anharmonic import *
from canvas.anharmonic import __all__ as _anharmonic_all

# Self-Consistent Harmonic Approximation (SSCHA Quantum Renormalization)
from canvas.sscha import *
from canvas.sscha import __all__ as _sscha_all

# Band Unfolding
from canvas.unfolding import *
from canvas.unfolding import __all__ as _unfolding_all

# Molecular Dynamics
from canvas.md import *
from canvas.md import __all__ as _md_all

# Lattice Monte Carlo & Simulated Annealing
from canvas.mc import *
from canvas.mc import __all__ as _mc_all

# Second-Order Elastic Properties (SOEC)
from canvas.soec import *
from canvas.soec import __all__ as _soec_all

# Third-Order Elastic Properties (TOEC)
from canvas.toec import *
from canvas.toec import __all__ as _toec_all

# Equation of State (EOS)
from canvas.eos import *
from canvas.eos import __all__ as _eos_all

# Quasi-Static Tensile & Shear Deformation
from canvas.tensile import *
from canvas.tensile import __all__ as _tensile_all

# Generalized Stacking Fault Energy (GSFE)
from canvas.gsfe import *
from canvas.gsfe import __all__ as _gsfe_all

# Nudged Elastic Band (NEB)
from canvas.fracture import *
from canvas.fracture import __all__ as _fracture_all
from canvas.segregation import *
from canvas.segregation import __all__ as _segregation_all
from canvas.interface import *
from canvas.interface import __all__ as _interface_all
from canvas.surface import *
from canvas.surface import __all__ as _surface_all
from canvas.defect import *
from canvas.defect import __all__ as _defect_all
from canvas.neb import *
from canvas.neb import __all__ as _neb_all

# Quasi-Harmonic Approximation (QHA Thermodynamics)
from canvas.qha import *
from canvas.qha import __all__ as _qha_all

# Neural Network Potential Training & Fine-Tuning
from canvas.train import *
from canvas.train import __all__ as _train_all

# Crystal Structure Prediction & Symmetry Generation (Crystor)
from canvas.crystor import *
from canvas.crystor import __all__ as _crystor_all

# -----------------------------------------------------------------------------
# 5. I/O Utilities & Checkpoint Persistence
# -----------------------------------------------------------------------------
from canvas.io.checkpoint import atomic_dump_json, load_checkpoint
from canvas.io.config import (
    from_config,
    parse_qpath_segments,
    parse_task_types,
    read_input,
)
from canvas.io.logger import OutputManager

_IO_EXPORTS = [
    "atomic_dump_json",
    "load_checkpoint",
    "read_input",
    "from_config",
    "parse_task_types",
    "parse_qpath_segments",
    "OutputManager",
]

# -----------------------------------------------------------------------------
# 6. Unified Dynamic Cascade Export Assembly
# -----------------------------------------------------------------------------
__all__ = [
    *_META_AND_CONSTANTS,
    *_CORE_EXPORTS,
    *_POT_EXPORTS,
    *_relax_all,
    *_phonon_all,
    *_anharmonic_all,
    *_sscha_all,
    *_unfolding_all,
    *_md_all,
    *_mc_all,
    *_soec_all,
    *_toec_all,
    *_eos_all,
    *_tensile_all,
    *_gsfe_all,
    *_interface_all,
    *_fracture_all,
    *_segregation_all,
    *_surface_all,
    *_defect_all,
    *_neb_all,
    *_qha_all,
    *_train_all,
    *_crystor_all,
    *_IO_EXPORTS,
]