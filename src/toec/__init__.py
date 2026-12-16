"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Elastic Constants and Constitutive Mechanics Subpackage.
"""

from canvas.soec.deformations import (
    apply_affine_strain,
    get_energy_strain_modes,
    get_stress_strain_modes,
    stress_tensor_to_voigt,
    voigt_to_strain_tensor,
)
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
    # Engines & Execution
    "SOECEngine",
    "ThermalSOECEngine",
    # Results & Visualization
    "SOECResult",
    "SOECPlotter",
    "plot_soec",
    "plot_soec_fits",
    # Kinematics & Strain Generators
    "apply_affine_strain",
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

# Preserve the historical SOEC re-exports while exposing the actual TOEC API.
# The package template entry belongs to TOEC; SOEC's remains in canvas.soec.
from canvas.toec.deformations import (
    apply_finite_strain,
    cauchy_to_second_piola_kirchhoff,
    get_toec_energy_modes,
    get_toec_stress_modes,
    strain_tensor_to_deformation_gradient,
    stress_tensor_to_voigt_2nd_pk,
)
from canvas.toec.engine import TOECEngine
from canvas.toec.plotter import TOECPlotter, plot_toec, plot_toec_fits
from canvas.toec.result import TOECResult
from canvas.toec.schema import (
    DEFAULT_TOEC_PARAMS,
    TOEC_ALIASES,
    TOEC_SPECS,
    generate_template,
    resolve_toec_params,
)

__all__ += [
    "TOECEngine", "TOECResult", "TOECPlotter", "plot_toec", "plot_toec_fits",
    "apply_finite_strain", "cauchy_to_second_piola_kirchhoff",
    "get_toec_energy_modes", "get_toec_stress_modes",
    "strain_tensor_to_deformation_gradient", "stress_tensor_to_voigt_2nd_pk",
    "DEFAULT_TOEC_PARAMS", "TOEC_ALIASES", "TOEC_SPECS", "resolve_toec_params",
]
