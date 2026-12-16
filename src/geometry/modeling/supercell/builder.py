"""Combined scientific operations for supercell."""

from .roots import SupercellRoots
from .search import SupercellSearch
from .transforms import SupercellTransforms
from .reduction import SupercellReduction
from . import roots as _roots


class Supercell(SupercellRoots, SupercellSearch, SupercellTransforms, SupercellReduction):
    """Related scientific operations with independent feature ownership."""


# Retain original static-method dispatch through the combined public class.
_roots.Supercell = Supercell
