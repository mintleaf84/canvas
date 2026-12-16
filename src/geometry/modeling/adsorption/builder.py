"""Combined adsorption operations with independent implementation roles."""

from .sites import Adsorption as AdsorptionSites
from .placement import Adsorption as AdsorptionPlacement
from . import placement as _placement


class Adsorption(AdsorptionSites, AdsorptionPlacement):
    """Related scientific operations with independent feature ownership."""


# Retain original static-method dispatch through the combined public class.
_placement.Adsorption = Adsorption
