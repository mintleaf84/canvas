"""Explicit optional scientific features; no import aliases."""
from importlib import import_module
from pathlib import Path

class UnavailableFeature:
    """Represent an omitted optional dependency without preventing module import."""

    def __init__(self, module):
        """Function: Store the omitted module path.

        Args: module: Canonical module path.
        Returns: None.
        Usage: dependency = UnavailableFeature(module)
        """
        self.module = module

    def __call__(self, *args, **kwargs):
        """Function: Reject an operation requiring the omitted dependency.

        Args: args, kwargs: Original call arguments.
        Returns: Never; raises ImportError.
        Usage: dependency(structure)
        """
        raise ImportError(f"Scientific feature '{self.module}' is not installed.")

    def __getattr__(self, name):
        """Function: Reject member access requiring the omitted dependency.

        Args: name: Requested member name.
        Returns: Never; raises ImportError.
        Usage: dependency.calculate
        """
        return self()


def optional_attribute(module, name):
    """Function: Resolve an installed dependency without masking broken imports.

    Args:
        module: Canonical module below canvas.geometry.
        name: Requested export.
    Returns:
        object: Original export, or an unavailable-feature sentinel.
    Raises:
        AttributeError: A missing export has a neutral message with the actual
            module diagnostic as cause. The portable failure contract is type, message
            and name; obj and __cause__ retain the actual provider module and traceback.
            Dynamic module attribute failures propagate unchanged.
        ImportError/OSError/RuntimeError: Installed import/dependency failures propagate;
            only an absent owner returns an unavailable-feature sentinel.
    Usage:
        engine = optional_attribute('canvas.geometry.analysis.structure_kpath', 'KPath')
    """
    relative = module.removeprefix("canvas.geometry.").split(".")
    if not Path(__file__).parents[1].joinpath(*relative).with_suffix(".py").is_file():
        return UnavailableFeature(module)
    installed = import_module(module)
    try:
        return getattr(installed, name)
    except AttributeError as error:
        if ("__getattr__" in vars(installed)
                or error.name != name or error.obj is not installed):
            raise
        raise AttributeError(
            f"Optional scientific feature has no attribute '{name}'.", name=name, obj=installed
        ) from error
