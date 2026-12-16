"""Resolve optional scientific operations without importing unrelated features."""

from importlib import import_module
from pathlib import Path
from typing import Callable

from canvas.geometry.operations.catalog import OPERATIONS


class FeatureUnavailableError(ValueError):
    """An explicitly requested feature implementation is not installed."""


def is_available(operation: str) -> bool:
    """Function: Inspect an implementation path without executing its module.

    Args:
        operation: Stable qualified operation key, such as models.generate_sqs.
    Returns:
        bool: Whether the declared implementation file is installed.
    Usage:
        is_available('models.generate_sqs')
    """
    entry = OPERATIONS.get(operation)
    if entry is None:
        return False
    relative = entry[0].removeprefix("canvas.geometry.").split(".")
    return Path(__file__).parents[1].joinpath(*relative).with_suffix(".py").is_file()


def available_operations() -> tuple[str, ...]:
    """Function: List installed operations in stable catalog order.

    Args:
        None.
    Returns:
        tuple[str, ...]: Operation keys whose implementation files exist.
    Usage:
        installed = available_operations()
    """
    return tuple(key for key in OPERATIONS if is_available(key))


def resolve_operation(operation: str) -> Callable:
    """Function: Load only the implementation requested through a legacy API.

    Args:
        operation: Qualified operation key declared in the catalog.
    Returns:
        Callable: Bound scientific method with its original signature.
    Usage:
        build = resolve_operation('builder.create_supercell')

    Missing files raise FeatureUnavailableError. Exceptions inside installed
    implementations propagate unchanged, including missing third-party libraries.
    """
    if not is_available(operation):
        raise FeatureUnavailableError(f"Feature '{operation}' is not installed.")
    module_name, class_name, method_name = OPERATIONS[operation]
    module = import_module(module_name)
    return getattr(getattr(module, class_name), method_name)
