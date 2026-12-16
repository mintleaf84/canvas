"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Elastic Constants and Constitutive Mechanics Subpackage.
"""

from canvas.soec.deformations import (
    apply_affine_strain,
    elastic_tensor_to_voigt,
    voigt_to_elastic_tensor,
    get_energy_strain_modes,
    get_stress_strain_modes,
    stress_tensor_to_voigt,
    voigt_to_strain_tensor,
)
from canvas.soec.directional import DirectionalElasticity
from canvas.soec.engine import SOECEngine
from canvas.soec.plotter import SOECPlotter, plot_soec, plot_soec_fits
from canvas.soec.result import SOECResult
from canvas.soec.schema import (
    DEFAULT_ELASTIC_PARAMS,
    DEFAULT_SOEC_PARAMS,
    ELASTIC_ALIASES,
    SOEC_ALIASES,
    SOEC_SPECS,
    generate_template,
    resolve_elastic_params,
    resolve_soec_params,
)
from canvas.soec.thermal import ThermalSOECEngine

__all__ = [
    # Execution Engines
    "SOECEngine",
    "DirectionalElasticity",
    "ThermalSOECEngine",
    # Results & Visualization
    "SOECResult",
    "SOECPlotter",
    "plot_soec",
    "plot_soec_fits",
    # Kinematics & Strain Generators
    "apply_affine_strain",
    "elastic_tensor_to_voigt",
    "voigt_to_elastic_tensor",
    "voigt_to_strain_tensor",
    "stress_tensor_to_voigt",
    "get_stress_strain_modes",
    "get_energy_strain_modes",
    # Parameter Schemas & Templates
    "SOEC_SPECS",
    "DEFAULT_SOEC_PARAMS",
    "SOEC_ALIASES",
    "DEFAULT_ELASTIC_PARAMS",
    "ELASTIC_ALIASES",
    "resolve_soec_params",
    "resolve_elastic_params",
    "generate_template",
]