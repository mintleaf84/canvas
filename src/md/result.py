"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.result
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. High-Capacity Trajectory Storage Container (MDResult):
   - Stores time series for potential/kinetic energy, temperature, pressure, volume,
     conserved Hamiltonian, continuous Cartesian coordinates, and cell tensors.
   - Dynamic facade delegating directly to TrajectoryAnalyzer.
2. Trajectory Ingestion & Reconstruction:
   - from_extxyz: Reconstructs MDResult from a single Extended XYZ file.
   - from_multiple_extxyz: Seamlessly stitches multi-part continuation runs without duplicate restart frames.
   - unwrap_trajectory_coordinates: Resolves periodic boundary crossing jumps into continuous diffusion paths.
   - concat_extxyz_files: Low-memory streaming disk-level concatenator for huge files.
3. Transport Kinetics & Structural Analytics Facade:
   - calculate_msd, calculate_diffusion_coefficient, calculate_rdf, calculate_coordination_number,
     calculate_angle_distribution, calculate_van_hove, calculate_non_gaussian, calculate_vdos.
   - extract_thermodynamic_properties: Single-pass second-order response property extraction.
4. Serialization & Diagnostics:
   - summary, save_ascii_summary, save_dat, export_extxyz.

Mathematical & Theoretical Foundations:
========================================
1. Periodic Boundary Coordinate Unwrapping:
       s_k = r_k * H_k^(-1)
       Delta s_k = s_k - s_{k-1}
       Delta s_k^{corr} = Delta s_k - round( Delta s_k )
       s_k^{unwrapped} = s_{k-1}^{unwrapped} + Delta s_k^{corr}
       r_k^{unwrapped} = s_k^{unwrapped} * H_k

2. Self-Diffusion Coefficient (Einstein Formulation):
       D = (1 / 6) * lim_{t -> inf} [ d <||r_i(t) - r_i(0)||^2> / dt ]
       Unit Conversion: 1 Angstrom^2 / ps = 1e-4 cm^2 / s

3. Partial Radial Distribution Function:
       g_{alpha, beta}(r) = [ V / (N_alpha * N_beta * 4 * pi * r^2 * dr) ] * sum_{i in alpha, j in beta, j != i} < delta(r - ||r_ij||) >

4. Fluctuation Ensembles for Heat Capacities:
       C_V = [ <E^2> - <E>^2 ] / (k_B * T^2 * N_mol)   (NVT)
       C_P = [ <H^2> - <H>^2 ] / (k_B * T^2 * N_mol)   (NPT, H = E + P*V)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from canvas.core.structure import Structure
from canvas.md.analysis import TrajectoryAnalyzer
from canvas.md.base import copy_md_structure
from canvas.md.thermo import extract_thermodynamic_properties
from canvas.md.trajectory import (
    _parse_extxyz_trajectory,
    concat_extxyz_files,
    unwrap_trajectory_coordinates,
)


# =============================================================================
# Master Data Contract: MDResult Dataclass
# =============================================================================

@dataclass
class MDResult:
    """Canonical data container holding simulated molecular dynamics trajectory properties."""

    ensemble: str
    time_points_fs: np.ndarray
    potential_energies: np.ndarray
    kinetic_energies: np.ndarray
    temperatures: np.ndarray
    pressures: np.ndarray
    volumes: np.ndarray
    conserved_quantities: np.ndarray
    trajectory_coords: np.ndarray
    trajectory_cells: np.ndarray
    elements: List[str]
    final_structure: Optional[Structure] = None
    trajectory_velocities: Optional[np.ndarray] = None
    trajectory_forces: Optional[np.ndarray] = None
    trajectory_times_fs: Optional[np.ndarray] = None
    target_pressure_gpa: Optional[float] = None
    target_temperature_k: Optional[float] = None
    pbc: Tuple[bool, bool, bool] = (True, True, True)
    coordinates_unwrapped: bool = True
    thermodynamic_data_available: bool = True
    cell_mode: str = "isotropic"
    pressure_tensors_gpa: Optional[np.ndarray] = None
    source_frames: Optional[np.ndarray] = None

    # Legacy direct constructors default to Å/fs; engines/importers use m/s.
    velocity_unit: str = "angstrom/fs"

    thermal_conductivity: Optional[dict] = field(init=False, default=None, repr=False)

    @property
    def velocities_m_s(self):
        """Return an independent [frame, atom, xyz] velocity array in m/s.

        One Å/fs equals 1e5 m/s. Untagged historical constructors retain
        their Å/fs meaning; exports always declare SI explicitly.
        """
        if self.velocity_unit not in ("m/s", "angstrom/fs"):
            raise ValueError(f"Unsupported MD velocity unit {self.velocity_unit!r}.")
        if self.trajectory_velocities is None:
            return None
        factor = 1.0 if self.velocity_unit == "m/s" else 1e5
        return np.asarray(self.trajectory_velocities, dtype=float) * factor

    _analyzer_instance: Optional[TrajectoryAnalyzer] = field(init=False, default=None, repr=False)

    # -------------------------------------------------------------------------
    # Offline Factory Constructors
    # -------------------------------------------------------------------------
    def _record_trajectory_sources(self, paths):
        """Remember file identities across path aliases for replica pooling."""
        stats = (Path(path).stat() for path in paths)
        self._trajectory_sources = frozenset(
            (stat.st_dev, stat.st_ino, stat.st_mtime_ns) for stat in stats
        )
        return self

    @classmethod
    def from_xdatcar(cls, filename, timestep_fs, skip_frames=0, stride=1, velocity_file=None, end_frame=None):
        """Read VASP trajectory and optional indexed Å/ps velocities for offline analysis."""
        from .trajectory import read_xdatcar, read_indexed_velocities

        if not np.isfinite(timestep_fs) or timestep_fs<=0 or skip_frames<0 or stride<1:
            raise ValueError("XDATCAR needs positive frame spacing/stride and nonnegative skip.")
        coords,cells,elements,source = read_xdatcar(filename,end_frame if velocity_file is None else None)
        stop = len(coords) if end_frame is None else end_frame
        retained = slice(skip_frames,stop,stride)
        if not skip_frames<stop<=len(coords):
            raise ValueError("Frame selection discarded the entire XDATCAR.")
        velocities = None if velocity_file is None else read_indexed_velocities(
            velocity_file,len(coords),len(elements))[retained]
        # Reconstruct before decimation so a saved interval never combines images.
        coords = unwrap_trajectory_coordinates(coords[skip_frames:stop],cells[skip_frames:stop])[::stride]
        cells = cells[retained]
        source = source[retained]
        times = np.arange(len(cells))*timestep_fs*stride
        zeros = np.zeros(len(times))
        final = Structure._from_native(lattice=cells[-1],frac_coords=coords[-1]@np.linalg.inv(cells[-1]),
                          elements=elements,comment="Final XDATCAR snapshot",pbc_dimension=3)
        return cls(ensemble="unknown",time_points_fs=times,potential_energies=zeros.copy(),
                   kinetic_energies=zeros.copy(),temperatures=zeros.copy(),pressures=zeros.copy(),
                   volumes=np.abs(np.linalg.det(cells)),conserved_quantities=zeros.copy(),
                   trajectory_coords=coords,trajectory_cells=cells,elements=elements,
                   final_structure=final,trajectory_velocities=(
                       None if velocities is None else velocities * 1e5),
                   velocity_unit="m/s",source_frames=source,
                   thermodynamic_data_available=False)._record_trajectory_sources([filename])

    @classmethod
    def from_extxyz(
        cls,
        filename: Union[str, Path],
        timestep_fs: float = 1.0,
        trajectory_interval: int = 1,
        skip_steps: int = 0,
        skip_frames: Optional[int] = None,
        stride: int = 1,
        ensemble: str = "nvt",
        unwrap_pbc: bool = True,
        end_frame: Optional[int] = None,
    ) -> MDResult:
        """Reconstructs an MDResult instance directly from an Extended XYZ (.extxyz / .xyz) file."""
        if skip_frames is None:
            if trajectory_interval <= 0:
                raise ValueError("Parameter 'trajectory_interval' must be a positive integer.")
            effective_skip_frames = int(skip_steps // trajectory_interval)
        else:
            effective_skip_frames = max(0, int(skip_frames))

        metadata = {}
        raw_coords, raw_cells, elements, raw_times = _parse_extxyz_trajectory(
            filepath=filename,
            skip_frames=effective_skip_frames,
            stride=1 if unwrap_pbc else stride,
            _metadata=metadata,end_frame=end_frame,
        )

        if stride<1 or int(stride)!=stride:
            raise ValueError("Frame stride must be a positive integer.")
        coords_arr = np.array(raw_coords, dtype=np.float64)
        cells_arr = np.array(raw_cells, dtype=np.float64)

        if unwrap_pbc and not metadata["unwrapped"]:
            coords_arr = unwrap_trajectory_coordinates(coords_arr, cells_arr, metadata["pbc"])
        if unwrap_pbc:
            coords_arr,cells_arr,raw_times = coords_arr[::stride],cells_arr[::stride],raw_times[::stride]
            for key in ("velocities","forces","frame_ids"):
                if metadata[key] is not None:
                    metadata[key] = metadata[key][::stride]
        thermo = metadata["thermo"]
        if unwrap_pbc:
            thermo = {name:values[::stride] for name,values in thermo.items()}
        has_thermo = {"potential_energies","kinetic_energies","temperatures","conserved_quantities"} <= thermo.keys()
        n_frames = len(coords_arr)


        if raw_times and raw_times[0] is not None and all(t is not None for t in raw_times):
            t0 = float(raw_times[0])
            time_points_fs = np.array([float(t) - t0 for t in raw_times], dtype=np.float64)
        else:
            dt_eff = float(timestep_fs * trajectory_interval * stride)
            time_points_fs = np.arange(n_frames, dtype=np.float64) * dt_eff

        volumes = np.array([abs(float(np.linalg.det(c))) for c in cells_arr], dtype=np.float64)
        dummy_zeros = np.zeros(n_frames, dtype=np.float64)

        final_struct = Structure._from_native(
            lattice=cells_arr[-1].copy(),
            frac_coords=coords_arr[-1] @ np.linalg.inv(cells_arr[-1]),
            elements=elements,
            comment=f"Snapshot from {Path(filename).name}",
            pbc_dimension=sum(metadata["pbc"]),
        ) if len(elements) > 0 else None

        if final_struct is not None:
            final_struct = copy_md_structure(final_struct, metadata["pbc"])
        return cls(
            ensemble=ensemble,
            time_points_fs=time_points_fs,
            potential_energies=thermo.get("potential_energies", dummy_zeros.copy()),
            kinetic_energies=thermo.get("kinetic_energies", dummy_zeros.copy()),
            temperatures=thermo.get("temperatures", dummy_zeros.copy()),
            pressures=thermo.get("pressures", np.full(n_frames,np.nan)),
            volumes=volumes,
            conserved_quantities=thermo.get("conserved_quantities", dummy_zeros.copy()),
            trajectory_coords=coords_arr,
            trajectory_cells=cells_arr,
            elements=elements,
            final_structure=final_struct,
            trajectory_velocities=(None if metadata["velocities"] is None
                                   else metadata["velocities"] * 1e5),
            velocity_unit="m/s",
            trajectory_forces=metadata["forces"],
            pbc=metadata["pbc"],
            coordinates_unwrapped=bool(unwrap_pbc or metadata["unwrapped"]),
            source_frames=metadata["frame_ids"],
            thermodynamic_data_available=has_thermo,
        )._record_trajectory_sources([filename])

    @classmethod
    def from_multiple_extxyz(
        cls,
        filenames: Sequence[Union[str, Path]],
        timestep_fs: float = 1.0,
        trajectory_interval: int = 1,
        skip_steps_initial: int = 0,
        stride: int = 1,
        drop_overlap: bool = True,
        unwrap_pbc: bool = True,
        ensemble: str = "nvt",
    ) -> MDResult:
        """Sequentially concatenates multiple ExtXYZ trajectory files into a unified MDResult instance."""
        if not filenames:
            raise ValueError("filenames sequence cannot be empty.")

        all_coords: List[np.ndarray] = []
        all_cells: List[np.ndarray] = []
        global_elements: Optional[List[str]] = None
        all_velocities, all_forces, all_times = [], [], []
        global_boundary = None
        all_thermo = {}
        if trajectory_interval < 1 or stride < 1 or timestep_fs <= 0:
            raise ValueError("Trajectory intervals and timestep must be positive.")

        for idx, fname in enumerate(filenames):
            curr_skip = skip_steps_initial if idx == 0 else 0

            metadata = {}
            raw_c, raw_cells, elems, raw_times = _parse_extxyz_trajectory(
                filepath=fname,
                skip_frames=int(curr_skip // trajectory_interval),
                stride=1,
                _metadata=metadata,
            )
            if global_boundary is None:
                global_boundary = metadata["pbc"]
            elif global_boundary != metadata["pbc"]:
                raise ValueError("Cannot concatenate trajectories with different PBC.")
            if unwrap_pbc and not metadata["unwrapped"]:
                raw_c = list(unwrap_trajectory_coordinates(np.array(raw_c), np.array(raw_cells), global_boundary))

            if global_elements is None:
                global_elements = elems
            else:
                if elems != global_elements:
                    raise ValueError(
                        f"Concatenation aborted: Element sequence in '{Path(fname).name}' "
                        f"does not match primary trajectory."
                    )

            start_f = 0
            if idx > 0 and drop_overlap and np.allclose(all_cells[-1], raw_cells[0]):
                displacement = raw_c[0] - all_coords[-1]
                frac = displacement @ np.linalg.inv(raw_cells[0])
                flags = np.array(global_boundary)
                if unwrap_pbc:
                    frac[:, flags] -= np.round(frac[:, flags])
                if np.allclose(frac @ raw_cells[0], 0., atol=1e-8):
                    start_f = 1
            # Align independently unwrapped segment images at the boundary.
            if idx > 0 and unwrap_pbc and not metadata["unwrapped"]:
                shift = (raw_c[0] - all_coords[-1]) @ np.linalg.inv(raw_cells[0])
                shift[:, ~np.array(global_boundary)] = 0.
                shift = np.round(shift)
                raw_c = [c - shift @ cell for c, cell in zip(raw_c, raw_cells)]
            for key, target in (("velocities", all_velocities), ("forces", all_forces)):
                values = metadata[key]
                target.extend([None] * (len(raw_c) - start_f) if values is None else list(values[start_f:]))
            if all(t is not None for t in raw_times):
                local_times = np.asarray(raw_times, dtype=float)
                spacing = float(local_times[1] - local_times[0]) if len(local_times) > 1 else timestep_fs * trajectory_interval
                if not np.all(np.isfinite(local_times)) or spacing <= 0 or not np.allclose(np.diff(local_times), spacing):
                    raise ValueError("Segment timestamps must be finite, increasing and uniformly spaced.")
            else:
                spacing = timestep_fs * trajectory_interval
                local_times = np.arange(len(raw_c)) * spacing
            if all_times and local_times[0] <= all_times[-1]:
                local_times = local_times - local_times[0] + all_times[-1] + (0 if start_f else spacing)
            if idx == 0:
                all_thermo = {name:list(values[start_f:]) for name,values in metadata["thermo"].items()}
            else:
                for name in list(all_thermo):
                    if name in metadata["thermo"]:
                        all_thermo[name].extend(metadata["thermo"][name][start_f:])
                    else:
                        all_thermo.pop(name)
            all_times.extend(local_times[start_f:])
            all_coords.extend(raw_c[start_f:])
            all_cells.extend(raw_cells[start_f:])

        # Keep actual continuation boundaries and recover each image before global sampling.
        coords_arr = np.array(all_coords[::stride],dtype=np.float64)
        cells_arr = np.array(all_cells[::stride],dtype=np.float64)
        all_velocities = all_velocities[::stride]
        all_forces = all_forces[::stride]
        thermo = {name:np.asarray(values[::stride]) for name,values in all_thermo.items()}
        has_thermo = {"potential_energies","kinetic_energies","temperatures","conserved_quantities"} <= thermo.keys()
        n_frames = len(coords_arr)

        time_points_fs = np.asarray(all_times[::stride],dtype=float)
        time_points_fs -= time_points_fs[0]
        volumes = np.array([abs(float(np.linalg.det(c))) for c in cells_arr], dtype=np.float64)
        dummy_zeros = np.zeros(n_frames, dtype=np.float64)

        final_struct = Structure._from_native(
            lattice=cells_arr[-1].copy(),
            frac_coords=coords_arr[-1] @ np.linalg.inv(cells_arr[-1]),
            elements=global_elements,
            comment="Merged trajectory final frame",
            pbc_dimension=sum(global_boundary),
        ) if global_elements and len(global_elements) > 0 else None

        if final_struct is not None:
            final_struct = copy_md_structure(final_struct, global_boundary)
        return cls(
            ensemble=ensemble,
            time_points_fs=time_points_fs,
            potential_energies=thermo.get("potential_energies", dummy_zeros.copy()),
            kinetic_energies=thermo.get("kinetic_energies", dummy_zeros.copy()),
            temperatures=thermo.get("temperatures", dummy_zeros.copy()),
            pressures=thermo.get("pressures", np.full(n_frames,np.nan)),
            volumes=volumes,
            conserved_quantities=thermo.get("conserved_quantities", dummy_zeros.copy()),
            trajectory_coords=coords_arr,
            trajectory_cells=cells_arr,
            elements=global_elements or [],
            final_structure=final_struct,
            trajectory_velocities=np.array(all_velocities) if all(v is not None for v in all_velocities) else None,
            velocity_unit="m/s",
            trajectory_forces=np.array(all_forces) if all(v is not None for v in all_forces) else None,
            pbc=global_boundary,
            coordinates_unwrapped=bool(unwrap_pbc),
            thermodynamic_data_available=has_thermo,
        )._record_trajectory_sources(filenames)

    # -------------------------------------------------------------------------
    # Properties & Aliases
    # -------------------------------------------------------------------------
    @property
    def total_energies(self) -> np.ndarray:
        """Returns total thermodynamic energy array (E_pot + E_kin)."""
        return self.potential_energies + self.kinetic_energies

    @property
    def times_fs(self) -> np.ndarray:
        """Backward-compatible alias for time_points_fs."""
        return self.time_points_fs

    @property
    def lattice(self) -> np.ndarray:
        """Returns reference simulation cell lattice tensor (3, 3)."""
        if len(self.trajectory_cells) > 0:
            return self.trajectory_cells[-1]
        if self.final_structure is not None:
            return self.final_structure.lattice
        return np.eye(3, dtype=np.float64)

    @property
    def analyzer(self) -> TrajectoryAnalyzer:
        """Lazily instantiates the underlying TrajectoryAnalyzer upon first request."""
        if self._analyzer_instance is None:
            times = self.trajectory_times_fs
            if times is None:
                if len(self.time_points_fs) != len(self.trajectory_coords):
                    raise ValueError("Separate trajectory frame times are required when sampling intervals differ.")
                times = self.time_points_fs
            times = np.asarray(times, dtype=float)
            if len(times) != len(self.trajectory_coords):
                raise ValueError("Trajectory times and frames must have the same length.")
            dt = float(times[1] - times[0]) if len(times) > 1 else 1.0
            if len(times) > 1 and (dt <= 0 or not np.allclose(np.diff(times), dt)):
                raise ValueError("Trajectory analysis requires uniformly spaced increasing times.")
            self._analyzer_instance = TrajectoryAnalyzer(
                trajectory_coords=self.trajectory_coords,
                elements=self.elements,
                lattice=self.lattice,
                timestep_fs=dt,
                velocities=(None if self.trajectory_velocities is None
                            else self.velocities_m_s * 1e-5),
                trajectory_cells=self.trajectory_cells,
                pbc=self.pbc,
                coordinates_unwrapped=self.coordinates_unwrapped,
            )
            if self.source_frames is not None:
                self._analyzer_instance.source_frames = self.source_frames
        return self._analyzer_instance

    # -------------------------------------------------------------------------
    # Post-Processing & Transport Analysis Delegations
    # -------------------------------------------------------------------------
    def calculate_msd(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        return_components: bool = False,
        method: str = "fft",
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Calculates isotropic and optional anisotropic component MSD."""
        return self.analyzer.calculate_msd(selection,return_components=return_components,method=method)

    def calculate_atomic_msd(self, selection="all", method="fft"):
        """Return one multi-origin MSD curve for each selected atom."""
        return self.analyzer.calculate_atomic_msd(selection, method=method)

    def calculate_pair_distances(self, pairs, cutoff=None):
        """Return distances and optional contact flags for zero-based atom pairs."""
        return self.analyzer.calculate_pair_distances(pairs, cutoff=cutoff)

    def calculate_diffusion_coefficient(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        fit_range: Tuple[float, float] = (0.2, 0.8),
        dim: int = 3,
        axes: Optional[Sequence[int]] = None,
    ) -> Tuple[float, float]:
        """Extracts self-diffusion coefficient D (cm^2/s) and linear R^2 fit score."""
        return self.analyzer.calculate_diffusion_coefficient(selection, fit_range=fit_range, dim=dim, axes=axes)

    def calculate_diffusion_diagnostics(
        self, selection="all", fit_range=None, dim=3, axes=None, *, block_frames=None,
    ):
        """Analyze the fitted window, block uncertainty and sensitivity of D."""
        return self.analyzer.calculate_diffusion_diagnostics(
            selection, fit_range, dim, axes, block_frames=block_frames,
        )

    def calculate_rdf(
        self,
        center_selection: Union[str, Sequence[int], np.ndarray],
        neighbor_selection: Union[str, Sequence[int], np.ndarray],
        r_max: float = 6.0,
        cutoff: Optional[float] = None,
        bin_width: Optional[float] = 0.02,
        n_bins: Optional[int] = None,
        stride: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes partial pair correlation function g(r) with dual r_max/cutoff compatibility."""
        return self.analyzer.calculate_rdf(
            center_selection=center_selection,
            neighbor_selection=neighbor_selection,
            r_max=r_max,
            cutoff=cutoff,
            bin_width=bin_width,
            n_bins=n_bins,
            stride=stride,
        )

    def calculate_coordination_number(
        self,
        center_selection: Union[str, Sequence[int], np.ndarray],
        neighbor_selection: Union[str, Sequence[int], np.ndarray],
        r_max: float = 6.0,
        cutoff: Optional[float] = None,
        stride: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes radial distance and cumulative coordination number N(r)."""
        return self.analyzer.calculate_coordination_number(
            center_selection=center_selection,
            neighbor_selection=neighbor_selection,
            r_max=r_max,
            cutoff=cutoff,
            stride=stride,
        )

    def calculate_angle_distribution(
        self,
        center_selection: Union[str, Sequence[int], np.ndarray],
        neighbor_selection: Union[str, Sequence[int], np.ndarray],
        r_cut: float = 3.2,
        n_bins: int = 180,
        stride: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes 3-body bond angle probability distribution P(theta)."""
        return self.analyzer.calculate_angle_distribution(
            center_selection=center_selection,
            neighbor_selection=neighbor_selection,
            r_cut=r_cut,
            n_bins=n_bins,
            stride=stride,
        )

    def calculate_van_hove(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        lag_frame: int,
        r_max: float = 6.0,
        n_bins: int = 150,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes self van Hove correlation function G_s(r, t)."""
        return self.analyzer.calculate_van_hove(
            selection=selection, lag_frame=lag_frame, r_max=r_max, n_bins=n_bins
        )

    def calculate_non_gaussian(
        self,
        selection: Union[str, Sequence[int], np.ndarray],
        stride: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes non-Gaussian dynamical heterogeneity parameter alpha_2(t)."""
        return self.analyzer.calculate_non_gaussian(selection=selection, stride=stride)

    def calculate_vdos(
        self,
        selection: Optional[Union[str, Sequence[int], np.ndarray]] = None,
        max_freq_thz: float = 30.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes Vibrational Density of States (VDOS) via Fourier transform of the VACF."""
        return self.analyzer.calculate_vdos(selection=selection, max_freq_thz=max_freq_thz)

    # Additional MD analysis delegations; original MDResult public API retained.
    def calculate_distinct_van_hove(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_distinct_van_hove(*args, **kwargs)

    def calculate_isf(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_isf(*args, **kwargs)

    def calculate_dsf(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_dsf(*args, **kwargs)

    def calculate_four_point_susceptibility(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_four_point_susceptibility(*args, **kwargs)

    def calculate_residence(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_residence(*args, **kwargs)

    def calculate_hydrogen_bonds(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_hydrogen_bonds(*args, **kwargs)

    def calculate_time_resolved_rdf(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_time_resolved_rdf(*args, **kwargs)

    def calculate_rdf_2d(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_rdf_2d(*args, **kwargs)

    def calculate_dynamic_coordination(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_dynamic_coordination(*args, **kwargs)

    def calculate_sro(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_sro(*args, **kwargs)

    def calculate_diffusion_decomposition(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_diffusion_decomposition(*args, **kwargs)

    def calculate_ionic_conductivity(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_ionic_conductivity(*args, **kwargs)

    def calculate_haven_ratio(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_haven_ratio(*args, **kwargs)

    def calculate_green_kubo_conductivity(self, *args, **kwargs):
        """Return the cumulative Green–Kubo conductivity and plateau diagnostics."""
        return self.analyzer.calculate_green_kubo_conductivity(*args, **kwargs)

    def calculate_green_kubo_species(self, *args, **kwargs):
        """Return species-resolved Green–Kubo current and conductivity curves."""
        return self.analyzer.calculate_green_kubo_species(*args, **kwargs)

    def calculate_transport_convergence(self, *args, **kwargs):
        """Scan nested lengths of this saved trajectory with fixed transport windows."""
        from canvas.md.transport_convergence import scan_transport

        return scan_transport(self, *args, **kwargs)

    def calculate_arrhenius(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_arrhenius(*args, **kwargs)

    def calculate_ion_hopping(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_ion_hopping(*args, **kwargs)

    def calculate_site_occupancy(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_site_occupancy(*args, **kwargs)

    def calculate_migration_network(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_migration_network(*args, **kwargs)

    def calculate_steinhardt(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_steinhardt(*args, **kwargs)

    def calculate_crystallinity(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_crystallinity(*args, **kwargs)

    def calculate_non_affine(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_non_affine(*args, **kwargs)

    def calculate_vacf(self, *args, **kwargs):
        """Forward additional analysis to the canonical TrajectoryAnalyzer."""
        return self.analyzer.calculate_vacf(*args, **kwargs)

    def _trajectory_history_indices(self):
        """Locate saved frame times in the denser thermodynamic history."""
        times = self.time_points_fs if self.trajectory_times_fs is None else self.trajectory_times_fs
        history = np.asarray(self.time_points_fs)
        indices = np.searchsorted(history,times)
        if (len(times)!=len(self.trajectory_coords) or np.any(indices>=len(history))
                or not np.allclose(history[indices],times,rtol=0,atol=1e-8)):
            raise ValueError("Trajectory frames have no matching thermodynamic samples.")
        return np.asarray(times),indices

    def calculate_trajectory_quality(self, filename=None, block_frames=None, frame_ids=None):
        """Analyze native saved-frame histories and omit unavailable observables."""
        if filename is not None:
            return self.analyzer.calculate_trajectory_quality(filename,block_frames,frame_ids)
        from .profiles import quality_statistics

        if frame_ids is not None:
            raise ValueError("Select native frames when loading the trajectory.")
        frames = np.arange(1,len(self.trajectory_coords)+1) if self.source_frames is None else self.source_frames
        times = self.trajectory_times_fs if self.trajectory_times_fs is not None else self.time_points_fs
        samples = {}
        if self.thermodynamic_data_available:
            times,indices = self._trajectory_history_indices()
            for name,values in (("temperature_k",self.temperatures),("potential_energy_ev",self.potential_energies),
                                ("kinetic_energy_ev",self.kinetic_energies),("total_energy_ev",self.total_energies),
                                ("conserved_energy_ev",self.conserved_quantities),("pressure_gpa",self.pressures)):
                selected = values[indices]
                if np.isfinite(selected).all():
                    samples[name] = selected
        if self.coordinates_unwrapped:
            displacements = np.linalg.norm(np.diff(self.trajectory_coords,axis=0),axis=-1)
            samples["max_frame_displacement_a"] = np.r_[0,displacements.max(axis=1)]
        volumes = np.abs(np.linalg.det(self.trajectory_cells))
        if not np.allclose(volumes,volumes[0],rtol=1e-10,atol=1e-10):
            samples["volume_a3"] = volumes
        return dict(frame_ids=frames,thermodynamic_data_available=self.thermodynamic_data_available,
                    **quality_statistics(times-times[0],samples,block_frames))

    def extract_thermodynamic_properties(self) -> Dict[str, float]:
        """Extracts second-order thermodynamic response coefficients (Cv, Cp, kappa_T, alpha_P)."""
        if not self.thermodynamic_data_available:
            raise ValueError("Coordinate-only trajectory import has no thermodynamic energy/temperature histories.")
        return extract_thermodynamic_properties(
            temperatures_k=self.temperatures,
            total_energies_ev=self.total_energies,
            volumes_angstrom3=self.volumes,
            pressures_gpa=self.pressures,
            num_atoms=len(self.elements),
            ensemble=self.ensemble,
            target_pressure_gpa=self.target_pressure_gpa,
            target_temperature_k=self.target_temperature_k,
        )

    # -------------------------------------------------------------------------
    # Diagnostics & Disk Serialization
    # -------------------------------------------------------------------------
    def summary(self) -> str:
        """Renders an ASCII summary string of ensemble averages and fluctuations."""
        sep = "=" * 80
        sub_sep = "-" * 80
        total_ps = self.time_points_fs[-1] / 1000.0 if len(self.time_points_fs) > 0 else 0.0

        has_thermo = self.thermodynamic_data_available

        lines = [
            sep,
            f"{'CANVAS MOLECULAR DYNAMICS SUMMARY REPORT':^80}",
            sep,
            f"  Ensemble Type             : {self.ensemble.upper()}",
            f"  Cell Dynamics             : {self.cell_mode}",
            f"  Total Simulated Time      : {self.time_points_fs[-1]:10.2f} fs ({total_ps:.4f} ps)",
            f"  Trajectory Frames Sampled : {len(self.trajectory_coords)}",
            f"  Number of Atoms           : {len(self.elements)}",
            sub_sep,
            f"  {'Quantity':<25} | {'Mean Value':^22} | {'Std. Dev (RMS)':^22}",
            sub_sep,
        ]

        if has_thermo:
            lines.extend([
                f"  {'Temperature (K)':<25} | {np.mean(self.temperatures):22.2f} | {np.std(self.temperatures):22.2f}",
                f"  {'Potential Energy (eV)':<25} | {np.mean(self.potential_energies):22.4f} | {np.std(self.potential_energies):22.4f}",
                f"  {'Total Energy (eV)':<25} | {np.mean(self.total_energies):22.4f} | {np.std(self.total_energies):22.4f}",
                f"  {'Conserved Invariant (eV)':<25} | {np.mean(self.conserved_quantities):22.4f} | {np.std(self.conserved_quantities):22.4f}",
                f"  {'Pressure (GPa)':<25} | {np.mean(self.pressures):22.4f} | {np.std(self.pressures):22.4f}",
            ])

        lines.extend([
            f"  {'Cell Volume (Ang^3)':<25} | {np.mean(self.volumes):22.3f} | {np.std(self.volumes):22.3f}",
            sep,
        ])

        return "\n".join(lines)

    def save_ascii_summary(self, filename: Union[str, Path] = "md_summary.txt") -> None:
        """Generates an ASCII diagnostic report of thermodynamic averages to disk."""
        out_path = Path(filename).expanduser().resolve()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(self.summary() + "\n")

    def save_dat(self, filename: Union[str, Path] = "fe16h1_diffusion.dat") -> None:
        """Exports time vs. MSD data table across all unique chemical species."""
        out_path = Path(filename).expanduser().resolve()
        unique_elems = sorted(list(set(self.elements)))
        if not unique_elems:
            return

        time_ps, _ = self.calculate_msd(unique_elems[0])
        header_cols = ["Time(ps)"]
        data_cols = [time_ps]

        for el in unique_elems:
            _, msd_el = self.calculate_msd(el)
            header_cols.append(f"MSD_{el}(A^2)")
            data_cols.append(msd_el)

        data_mat = np.column_stack(data_cols)
        hdr = "  ".join(header_cols)
        np.savetxt(out_path, data_mat, header=hdr, fmt="  %14.6e", comments="# ")

    def export_extxyz(self, filename: Union[str, Path] = "trajectory.extxyz") -> None:
        """Serializes frames to an extended XYZ multi-step trajectory file."""
        out_path = Path(filename).expanduser().resolve()
        natoms = len(self.elements)
        times = self.trajectory_times_fs
        if times is None:
            if len(self.time_points_fs) != len(self.trajectory_coords):
                raise ValueError("Trajectory export requires frame-specific times.")
            times = self.time_points_fs
        if len(times) != len(self.trajectory_coords):
            raise ValueError("Trajectory times and frames must have the same length.")
        from .trajectory import THERMO_COLUMNS
        velocities_si = self.velocities_m_s
        sampled = {}
        if self.thermodynamic_data_available:
            _,indices = self._trajectory_history_indices()
            sampled = {key:getattr(self,name)[indices] for name,key in THERMO_COLUMNS.items()}
        with open(out_path, "w", encoding="utf-8") as f:
            for frame_idx in range(len(self.trajectory_coords)):
                cell = self.trajectory_cells[frame_idx]
                coords = self.trajectory_coords[frame_idx]
                lattice_str = " ".join(f"{x:.16g}" for x in cell.flatten())
                f.write(f"{natoms}\n")
                props = "species:S:1:pos:R:3"
                if self.trajectory_velocities is not None:
                    props += ":vel:R:3"
                if self.trajectory_forces is not None:
                    props += ":forces:R:3"
                flags = " ".join("T" if x else "F" for x in self.pbc)
                thermo = "".join(f" {key}={values[frame_idx]:.16g}" for key,values in sampled.items()
                                 if np.isfinite(values[frame_idx]))
                f.write(
                    f'Lattice="{lattice_str}" Properties={props} '
                    f'velocity_unit="m/s" pbc="{flags}" '
                    f'Time={times[frame_idx]:.12g} '
                    f'Unwrapped={"T" if self.coordinates_unwrapped else "F"}{thermo}\n'
                )
                for atom, (el, pos) in enumerate(zip(self.elements, coords)):
                    values = list(pos)
                    if self.trajectory_velocities is not None:
                        values.extend(velocities_si[frame_idx, atom])
                    if self.trajectory_forces is not None:
                        values.extend(self.trajectory_forces[frame_idx, atom])
                    f.write(el + " " + " ".join(f"{x:.12g}" for x in values) + "\n")
