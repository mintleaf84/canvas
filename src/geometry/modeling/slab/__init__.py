"""Scientific feature implementations load on demand."""

from importlib import import_module

__all__ = ['Slab']

_OWNERS = {'Slab': 'builder'}


def __getattr__(name):
    if name not in _OWNERS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_OWNERS[name]}"), name)
