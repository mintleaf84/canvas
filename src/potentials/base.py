"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.potentials.base
Author: CANVAS Core Development Team

Description:
============
Abstract Base Class (ABC) contract defining the universal potential energy surface
(PES) evaluator interface across classical empirical force fields and machine-learning
interatomic potentials (MLIPs).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

from canvas.core.structure import Structure


class BasePotential(ABC):
    """
    Abstract base class for all potential evaluators in CANVAS.

    Guarantees a unified evaluation signature across classical models (e.g.,
    Lennard-Jones, Morse, EAM) and neural network potentials (e.g., MACE, CHGNet, NEP).
    All subclasses must implement the `compute` method.
    """

    def __init__(self, **kwargs: Any) -> None:
        """
        Initializes the base potential state and stores arbitrary configuration metadata.

        Args:
            **kwargs (Any): Hyperparameters, file paths, hardware targets, or execution options.
        """
        self.config: Dict[str, Any] = dict(kwargs)

    @staticmethod
    def require_potential_file(
        filepath: Optional[Union[str, Path]], *, owner: str = "Potential"
    ) -> Path:
        """Resolve an explicit local file or fail before backend initialization.

        No default model selection or downloading is performed. File-based
        backends should use this guard before loading and when reopening files.
        Analytic potentials do not need to call it.
        """
        if filepath is None or (isinstance(filepath, str) and not filepath.strip()):
            raise FileNotFoundError(f"[{owner}] Potential file was not specified: {filepath!r}")
        path = Path(filepath).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"[{owner}] Potential file does not exist or is not a regular file: '{path}'"
            )
        return path

    @staticmethod
    def _model_file_digest(path: Path) -> str:
        """Hash an artifact without loading a second model into memory."""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @contextmanager
    def _model_file_load(self, filepath):
        """Bind checkpoint identity to the artifact actually loaded.

        A changed file during loading cannot certify a reproducible evaluator.
        No force evaluation or numerical model transformation occurs here.
        """
        self._loaded_model_file_identity = None
        path = self.require_potential_file(filepath)
        digest = self._model_file_digest(path)
        yield path
        if self._model_file_digest(path) != digest:
            raise ValueError("Potential file changed while the model was loading")
        self._loaded_model_file_identity = {"path": str(path), "sha256": digest}

    def _checkpoint_model_file(self):
        """Return the loaded artifact identity, or reject uncertified caching."""
        path = self.require_potential_file(self.model_path)
        identity = getattr(self, "_loaded_model_file_identity", None)
        if not identity or identity["path"] != str(path):
            raise ValueError("Loaded potential artifact identity is unavailable")
        return dict(identity)

    @abstractmethod
    def compute(
        self,
        struct: Structure,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Evaluates potential energy, Cartesian forces, and Cauchy stress tensor for a target structure.

        Args:
            struct (Structure): Validated atomic or crystalline configuration.
            compute_forces (bool): Whether to calculate and return analytical forces on atoms.
            compute_stress (bool): Whether to calculate and return the symmetric Cauchy stress tensor.

        Returns:
            Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
                - energy (float): Total potential energy in electron-volts (eV).
                - forces (Optional[np.ndarray]): Cartesian forces of shape (N, 3) in eV/Angstrom.
                  Returns None if `compute_forces` is False.
                - stress (Optional[np.ndarray]): Symmetric Cauchy stress tensor of shape (3, 3)
                  in eV/Angstrom^3. Returns None if `compute_stress` is False or if the structure
                  is non-periodic.
        """
        pass

    native_batch = False

    def validate_batch_forces(self):
        """Check that the ordered fallback can use the scalar compute contract."""
        if not callable(self.compute):
            raise TypeError("Batch evaluation requires a callable compute method")

    def compute_batch(self, structures, compute_forces=True, compute_stress=True):
        """Return one standard compute tuple per frame, in input order."""
        return [
            self.compute(cell, compute_forces=compute_forces, compute_stress=compute_stress)
            for cell in structures
        ]

    def compute_batch_forces(self, structures):
        """Evaluate independent frames without requiring a stress calculation."""
        return [self.get_forces(cell) for cell in structures]

    def get_virial(self, struct: Structure) -> np.ndarray:
        """Return the total configurational virial in eV, positive in compression."""
        if not any(struct.pbc) or not np.isfinite(struct.volume) or struct.volume <= 0:
            raise ValueError("Virial from stress requires a positive periodic volume")
        return -struct.volume * self.get_stress(struct)

    def get_energy(self, struct: Structure) -> float:
        """
        Convenience accessor to calculate purely the scalar potential energy.

        Args:
            struct (Structure): Target atomic configuration.

        Returns:
            float: Total potential energy in eV.
        """
        energy, _, _ = self.compute(struct, compute_forces=False, compute_stress=False)
        return energy

    def get_forces(self, struct: Structure) -> np.ndarray:
        """
        Convenience accessor to calculate purely the Cartesian forces array.

        Args:
            struct (Structure): Target atomic configuration.

        Returns:
            np.ndarray: Cartesian forces of shape (N, 3) in eV/Angstrom.

        Raises:
            RuntimeError: If force evaluation returns None unexpectedly.
        """
        _, forces, _ = self.compute(struct, compute_forces=True, compute_stress=False)
        if forces is None:
            raise RuntimeError(f"[{self.__class__.__name__}] Failed to evaluate Cartesian forces.")
        return forces

    def get_stress(self, struct: Structure) -> np.ndarray:
        """
        Convenience accessor to calculate purely the Cauchy stress tensor.

        Args:
            struct (Structure): Target atomic configuration.

        Returns:
            np.ndarray: Cauchy stress tensor of shape (3, 3) in eV/Angstrom^3.

        Raises:
            RuntimeError: If stress evaluation returns None unexpectedly.
        """
        _, _, stress = self.compute(struct, compute_forces=False, compute_stress=True)
        if stress is None:
            raise RuntimeError(f"[{self.__class__.__name__}] Failed to evaluate Cauchy stress tensor.")
        return stress


__all__ = ["BasePotential"]
