"""Resolve legacy imports and pickles to the shared geometry classes."""

import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader


class _GeometryAlias(MetaPathFinder, Loader):
    """Redirect only the former private package and its descendants."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(__name__ + "."):
            return None
        module = import_module("canvas.geometry" + fullname[len(__name__):])
        spec = spec_from_loader(fullname, self, is_package=hasattr(module, "__path__"))
        spec.loader_state = module
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        sys.modules[module.__name__] = module.__spec__.loader_state


sys.meta_path.insert(0, _GeometryAlias())
sys.modules[__name__] = import_module("canvas.geometry")
