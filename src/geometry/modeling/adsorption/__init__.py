"""Scientific feature implementations load on demand."""

from importlib import import_module

__all__ = ['Adsorption', '_scalar', '_geometry', '_orientations', '_own_image_clash', '_rotated_guest', '_top_slab_symmetry', '_molecule_preserving_symmetry']

_OWNERS = {'Adsorption': 'builder', '_scalar': 'shared', '_geometry': 'shared', '_orientations': 'shared', '_own_image_clash': 'geometry', '_rotated_guest': 'geometry', '_top_slab_symmetry': 'sites', '_molecule_preserving_symmetry': 'sites'}


def __getattr__(name):
    if name not in _OWNERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_OWNERS[name]}"), name)
