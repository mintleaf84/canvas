"""Optional physical observables and mode visualizations for folded eigenpairs."""

from pathlib import Path
import re

import numpy as np

from canvas.constants import EV_AMU_ANG2_TO_THZ
from canvas.core.builder import StructureBuilder
from canvas.phonon.adp import AtomicDisplacementEngine
from canvas.phonon.modulation import PhononModulationEngine
from canvas.phonon.result import PhononResult


def _site_masses(solver):
    if solver.periodic_solver is not None:
        return solver.periodic_solver._masses()
    return solver.masses


def _native_gauge(solver, k_cart, vectors):
    phase = np.exp(1j * (solver.mapper.lattice_shifts_cart @ k_cart))
    return np.repeat(phase, 3, axis=0)[:, None] * vectors


def _expectation(gradient, vectors):
    return np.einsum("in,xij,jn->nx", vectors.conj(), gradient, vectors, optimize=True).real


def _velocities(solver, k_cart, frequencies, vectors, degen_tol):
    """Evaluate the Cartesian Hellmann–Feynman derivative in the actual modes."""
    if solver.gamma_only:
        raise ValueError("Unfolded group velocities require periodic image-resolved IFCs.")
    if solver.periodic_solver is not None:
        # The expectation of the derivative of a unitary gauge commutator vanishes.
        native = _native_gauge(solver, k_cart, vectors)
        grad = solver.periodic_solver.d_dynamical_matrix_dq(k_cart)
        derivative = _expectation(grad, native)
    else:
        # Transform each actual mode through the mass rescaling and host Fourier basis.
        block_modes = solver.u_mat.conj().T @ (solver.mass_scale[:, None] * vectors)
        block_modes = block_modes.reshape(solver.num_comm, solver.dim_prim, -1)
        derivative = np.zeros((len(frequencies), 3))
        for g, modes in zip(solver.comm_points, block_modes):
            wave = k_cart + g @ solver.mapper.primitive.reciprocal_lattice
            gradient = solver.prim_solver.d_dynamical_matrix_dq(wave)
            derivative += _expectation(gradient, modes)

    # Imaginary and numerically zero modes have no real group velocity.
    root = frequencies[:, None] / EV_AMU_ANG2_TO_THZ
    factor = 2 * np.pi * EV_AMU_ANG2_TO_THZ * 100.0  # THz Å to m/s
    positive = frequencies > 1e-6
    velocity = np.divide(factor * derivative, 2 * root, out=np.zeros_like(derivative),
                         where=positive[:, None])
    # Individual column expectations can depend on the eigenbasis in a group.
    neighbors = np.diff(frequencies) <= max(degen_tol, 1e-8)
    unique = positive & ~np.r_[neighbors, False] & ~np.r_[False, neighbors]
    return velocity, unique


def _qpoints(result, selection):
    nodes = []
    for distance, name in zip(result.q_ticks, result.q_labels):
        offsets = np.abs(result.q_path_dist - distance)
        matches = np.flatnonzero(np.isclose(offsets, offsets.min(), atol=1e-12, rtol=0))
        labels = name.split("|")
        for position, label in enumerate(labels):
            clean = re.sub(r"[\$\\{}]", "", label).replace("mathrm", "").strip()
            # Discontinuous path endpoints can share an arc length while having different q.
            nodes.append((int(matches[min(position, len(matches) - 1)]), clean))
    text = str(selection).strip()
    upper = text.upper()
    if upper in ("ALL", ":", "*"):
        return nodes
    if upper in ("G", "GAMMA", "Γ"):
        match = next((i for i, label in nodes if label.upper() in ("G", "GAMMA", "Γ")), None)
        if match is None:
            gamma = np.where(np.max(np.abs(result.q_coords_frac - np.rint(result.q_coords_frac)), axis=1)
                             < 1e-10)[0]
            if len(gamma):
                match = int(gamma[0])
        return [(match, "G")] if match is not None else [(0, "q1")]
    for index, label in nodes:
        if upper == label.upper():
            return [(index, label)]
    if text.isdigit():
        index = int(text) - 1
        if not 0 <= index < len(result.q_path_dist):
            raise ValueError("animate_qpoint index is outside the unfolding path.")
    else:
        tokens = text.strip("[]()").replace(",", " ").split()
        try:
            fractional = np.asarray(tokens, dtype=float)
        except ValueError as error:
            raise ValueError(f"Unknown animate_qpoint {selection!r}.") from error
        if fractional.shape != (3,) or not np.all(np.isfinite(fractional)):
            raise ValueError("animate_qpoint coordinates must contain three finite numbers.")
        cart = fractional @ result.host_primitive.reciprocal_lattice
        index = int(np.argmin(np.linalg.norm(result.q_coords_cart - cart, axis=1)))
    return [(index, f"q{index + 1}")]


def _animation_cell(motif, k_frac):
    propagating = np.abs(k_frac - np.rint(k_frac)) > 1e-7
    try:
        repeats = PhononModulationEngine._find_commensurate_supercell(k_frac)
    except ValueError:
        # A finite path point may have no small periodic representation.
        finite = motif.copy()
        finite.pbc = tuple(np.asarray(motif.pbc) & ~propagating)
        return finite, np.arange(motif.num_atoms), np.ones(motif.num_atoms), " | finite motif"
    if repeats == (1, 1, 1):
        return motif, np.arange(motif.num_atoms), np.ones(motif.num_atoms), ""
    atoms, indices, shifts = StructureBuilder.make_supercell(motif, repeats)
    phases = np.exp(1j * shifts @ (k_frac @ motif.reciprocal_lattice))
    return atoms, indices, phases, ""


def _xyz_line(values):
    return " ".join(f"{value:.10f}" for value in values)


def _write_vesta(stream, atoms, vectors, title):
    lattice = atoms.lattice
    gram = lattice @ lattice.T
    lengths = np.sqrt(gram.diagonal())
    pairs = np.array([[1, 2], [2, 0], [0, 1]])
    cosines = gram[pairs[:, 0], pairs[:, 1]] / np.prod(lengths[pairs], axis=1)
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    # CELLP encodes a conventional Cartesian orientation through its cell parameters.
    vectors = vectors @ np.linalg.solve(lattice, np.linalg.cholesky(gram))
    stream.write(f"#VESTA_FORMAT_VERSION 3.3.0\n\nCRYSTAL\n\nTITLE\n{title}\n\n"
                 "GROUP\n1 1 P 1\nSYMOP\n"
                 " 0 0 0 1 0 0 0 1 0 0 0 1\n -1 -1 -1 0 0 0 0 0 0 0 0 0\n"
                 f"CELLP\n {_xyz_line(np.r_[lengths, angles])}\n 0 0 0 0 0 0\nSTRUC\n")
    for i, (symbol, frac) in enumerate(zip(atoms.elements, atoms.frac_coords), 1):
        stream.write(f" {i} {symbol} {symbol}{i} 1 {_xyz_line(frac)} 1a 1\n 0 0 0 0\n")
    stream.write(" 0 0 0 0 0 0 0\nVECTR\n")
    for i, vector in enumerate(vectors, 1):
        stream.write(f" {i} {_xyz_line(vector)} 0\n {i} 0 0 0 0\n 0 0 0 0 0\n")
    stream.write(" 0 0 0 0 0\nVECTT\n")
    for i in range(1, atoms.num_atoms + 1):
        stream.write(f" {i} 0.5 220 30 30 0\n")
    stream.write(" 0 0 0 0 0\n")


def _write_trajectory(stream, atoms, pattern, band, label, freq, title, fmt):
    count = 24
    base = atoms.cartesian_coords
    if fmt == "axsf":
        periodic = np.asarray(atoms.pbc, dtype=bool)
        dimension = int(periodic.sum())
        stream.write(f"# {title}\nANIMSTEPS {count}\n")
        if dimension:
            stream.write(f"{('POLYMER', 'SLAB', 'CRYSTAL')[dimension - 1]}\nPRIMVEC\n")
            for vector in atoms.lattice[np.argsort(~periodic, kind="stable")]:
                stream.write(_xyz_line(vector) + "\n")
    for frame in range(count):
        shift = np.real(pattern * np.exp(-2j * np.pi * frame / count))
        if fmt == "axsf":
            if dimension:
                stream.write(f"PRIMCOORD {frame + 1}\n{atoms.num_atoms} 1\n")
            else:
                stream.write(f"ATOMS {frame + 1}\n")
        else:
            lattice = _xyz_line(atoms.lattice.ravel())
            pbc = " ".join("T" if flag else "F" for flag in atoms.pbc)
            stream.write(f'{atoms.num_atoms}\nLattice="{lattice}" pbc="{pbc}" '
                         'Properties=species:S:1:pos:R:3:vector:R:3 '
                         f'Mode={band} QPoint="{label}" Frequency_THz={freq:.10f} Frame={frame + 1}\n')
        for symbol, position, vector in zip(atoms.elements, base + shift, shift):
            stream.write(f"{symbol} {_xyz_line(position)}")
            if fmt == "extxyz":
                stream.write(f" {_xyz_line(vector)}")
            stream.write("\n")


def _export_modes(engine, result, k_points, eigenvectors, inverse_indices, mode_indices):
    params = engine.params
    solver = engine.solver
    bands = PhononResult.parse_band_selection(params["animate_band"], solver.dim_sc)
    if not bands:
        raise ValueError(f"animate_band selects no mode from 1..{solver.dim_sc}.")
    fmt, scale = params["animate_format"], params["animate_scale"]
    files = []
    used_labels = set()
    mass_factor = np.sqrt(_site_masses(solver))[:, None]
    for idx, label in _qpoints(result, params["animate_qpoint"]):
        label = re.sub(r"[^\w.+-]", "_", label)
        if label in used_labels:
            label = f"{label}_q{idx + 1}"
        if label in used_labels:
            continue
        used_labels.add(label)
        cache = inverse_indices[idx]
        k_frac = k_points[cache]
        k_cart = k_frac @ result.dynamic_supercell.reciprocal_lattice
        columns = np.asarray(bands) - 1
        if mode_indices is not None:
            columns = mode_indices[idx, columns]
        vectors = _native_gauge(solver, k_cart, eigenvectors[cache][:, columns])
        atoms, indices, phases, note = _animation_cell(result.dynamic_supercell, k_frac)
        for mode, band in enumerate(bands):
            pattern = vectors[:, mode].reshape(-1, 3) / mass_factor
            pivot = pattern.flat[np.argmax(np.abs(pattern))]
            pattern *= np.exp(-1j * np.angle(pivot))
            pattern *= scale / np.linalg.norm(pattern, axis=1).max()
            displacement = pattern[indices] * phases[:, None]
            freq = result.freqs[idx, band - 1]
            title = f"CANVAS Phonon Mode #{band} at {label} | Frequency: {freq:.10f} THz{note}"
            target = Path(f"{engine.output_prefix}_phonon_mode_b{band}_{label}.{fmt}").expanduser().resolve()
            with target.open("w", encoding="utf-8") as stream:
                if fmt == "vesta":
                    _write_vesta(stream, atoms, displacement.real, title)
                else:
                    _write_trajectory(stream, atoms, displacement, band, label, freq, title, fmt)
            files.append(target)
    return files


def save_optional_modes(engine, result, k_points, frequencies, vectors, inverse_indices, mode_indices):
    """Attach requested products without computing any inactive observable."""
    params = engine.params
    prefix = engine.output_prefix
    if params["calculate_velocity"]:
        b_recip = result.dynamic_supercell.reciprocal_lattice
        groups = [_velocities(engine.solver, k @ b_recip, nu, ev, params["degen_tol"])
                  for k, nu, ev in zip(k_points, frequencies, vectors)]
        cached, cached_unique = map(np.asarray, zip(*groups))
        velocities, unique = cached[inverse_indices], cached_unique[inverse_indices]
        if mode_indices is not None:
            rows = np.arange(len(mode_indices))[:, None]
            velocities, unique = velocities[rows, mode_indices], unique[rows, mode_indices]
        result.velocities = velocities
        result.velocity_unique = unique
        modes = velocities.reshape(len(velocities), -1)
        bands = range(1, velocities.shape[1] + 1)
        labels = [f"v{band}_{axis}" for band in bands for axis in "xyz"]
        labels += [f"unique{band}" for band in bands]
        np.savetxt(f"{prefix}_phonon_unfolded_velocity.dat",
                   np.column_stack((result.q_path_dist, result.q_coords_frac, modes, unique)),
                   fmt="%.10e", header="Cartesian modal group velocities (m/s)\n"
                   "unique=1 for isolated, positive modes; zero for undefined or basis-dependent slopes\n"
                   "q_dist(1/A) qx qy qz " + " ".join(labels))

    if params["calculate_adp"]:
        mesh = engine._dos_mesh()
        shift = np.asarray(params["qpoint_shift"])
        if np.any(shift[~np.asarray(result.dynamic_supercell.pbc)]):
            raise ValueError("Nonperiodic unfolding mesh directions cannot be shifted.")
        if engine.solver.gamma_only and (np.prod(mesh) > 1 or np.any(shift)):
            raise ValueError("Brillouin-zone unfolded ADP requires periodic image-resolved IFCs.")
        q_frac = (np.indices(mesh).reshape(3, -1).T + shift) / np.asarray(mesh)
        temperatures = params["adp_temperatures"]
        if temperatures is None:
            temperatures = [100., 200., 300., 500.]
        adp = AtomicDisplacementEngine._integrate_adp_tensors(
            engine.solver.solve, _site_masses(engine.solver),
            result.dynamic_supercell.reciprocal_lattice, q_frac, temperatures,
        )
        result.adp = adp
        elements = result.dynamic_supercell.elements
        sites = np.arange(1, len(elements) + 1)
        rows = np.column_stack((np.repeat(adp["T"], len(sites)), np.tile(sites, len(adp["T"])),
                                adp["msd"].ravel(), adp["u_cif"].reshape(-1, 6)))
        np.savetxt(f"{prefix}_phonon_unfolded_adp.dat", rows, fmt="%.10e",
                   header="Motif site elements: " + " ".join(elements)
                   + "\nT(K) atom MSD U11 U22 U33 U23 U13 U12 (angstrom^2)")

    if params["animate_band"] is not None:
        result.animation_files = _export_modes(engine, result, k_points, vectors, inverse_indices, mode_indices)
