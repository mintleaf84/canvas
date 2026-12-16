"""Combined slab operations with independent implementation roles."""

from .terminations import Slab as SlabTerminations
from .layers import Slab as SlabLayers
from . import cleave as _cleave
from . import terminations as _terminations


class Slab(SlabTerminations, SlabLayers):
    """Related scientific operations with independent feature ownership."""


# Retain original static-method dispatch through the combined public class.
_cleave.Slab = Slab
_terminations.Slab = Slab
