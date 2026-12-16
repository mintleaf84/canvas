"""Fixed-lattice slabs and matched bulk references."""

from collections import Counter

import numpy as np

from canvas.relax.optimizer import StructureOptimizer
from canvas.surface.termination import equivalent
from canvas.surface.stress import J_M2, excess_stress


def evaluate(potential, struct):
    """Validate total eV, forces and optional tensile stress."""
    energy, forces, stress = potential.compute(struct)
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError("Nonfinite potential output")
    return float(energy), np.asarray(forces), stress


def measure(host, potential, p, cut, bulk):
    """Return the relaxed slab and its excesses for the pair of faces."""
    slab, ids, frame, symmetric = cut
    area = float(np.linalg.norm(np.cross(*slab.lattice[:2])))
    initial = slab.cartesian_coords.copy()
    planes = np.split(
        np.arange(len(ids)), np.where(np.diff(initial[:, 2]) > 1e-6)[0] + 1
    )
    fixed = p["fixed_layers"]
    if fixed >= len(planes):
        raise ValueError("No mobile planes")
    if fixed:
        slab.selective_mask[np.concatenate(planes[:fixed])] = False
    counts = Counter(slab.elements)
    ratio = slab.num_atoms / host.num_atoms
    stoich = all(
        n * slab.num_atoms == counts[e] * host.num_atoms
        for e, n in Counter(host.elements).items()
    )
    mu = p["chemical_potentials"]
    if not stoich and not mu:
        raise ValueError("Nonstoichiometric slab requires chemical_potentials")
    if mu:
        if not counts.keys() <= mu.keys():
            raise ValueError("Provide all slab chemical potentials in eV/atom")
        ref = sum(n * mu[e] for e, n in counts.items())
    else:
        ref = ratio * bulk[0]
    static = evaluate(potential, slab)[0]
    final = slab
    if p["relax_atoms"]:
        opt = StructureOptimizer(
            slab,
            potential,
            relax_mode="positions",
            relax_atoms=True,
            relax_cell=False,
            optimizer_type="lbfgs",
            force_tol=p["force_tol"],
            grad_tol=1e-10,
            max_iters=p["max_iters"],
            verbose=False,
            print_interval=0,
            output_structure=False,
            traj_interval=0,
        )
        final = opt.run()
        if not opt.result or not opt.result.converged:
            raise RuntimeError("Slab relaxation failed to converge")
    energy, forces, sigma = evaluate(potential, final)
    xyz = final.cartesian_coords
    # Unwrap normal motion in periodic vacuum scans.
    displacement = xyz - initial
    frac = displacement @ np.linalg.inv(slab.lattice)
    frac[:, slab.pbc] -= np.rint(frac[:, slab.pbc])
    displacement = frac @ slab.lattice
    z = (initial + displacement)[:, 2]
    if symmetric and not fixed and p["relax_atoms"]:
        centered = final.copy()
        coords = centered.cartesian_coords
        coords[:, 2] = z + centered.lattice[2, 2] / 2 - (z.min() + z.max()) / 2
        centered.cartesian_coords = coords
        symmetric = equivalent(centered, centered, True, tolerance=1e-4)
    total = (energy - ref) * J_M2 / area
    row = dict(
        area_a2=area,
        atoms=len(ids),
        origins=[i + 1 for i in ids],
        frame=frame.tolist(),
        symmetric=bool(symmetric and not fixed),
        stoichiometric=stoich,
        initial_ev=static,
        final_ev=energy,
        reference_ev=ref,
        excess_sum_j_m2=total,
        relaxation_gain_sum_j_m2=(static - energy) * J_M2 / area,
        force_max_ev_a=float(
            np.linalg.norm(forces * slab.selective_mask, axis=1).max()
        ),
        spacing_initial_a=np.diff(
            [initial[group, 2].mean() for group in planes]
        ).tolist(),
        spacing_final_a=np.diff([z[group].mean() for group in planes]).tolist(),
        displacements_a=displacement.tolist(),
        rumpling_a=[float(np.ptp(z[group])) for group in planes],
    )
    if row["symmetric"]:
        row["relaxation_gain_j_m2"] = row["relaxation_gain_sum_j_m2"] / 2
        row["gamma_j_m2"] = total / 2
    if stoich and sigma is not None and bulk[2] is not None:
        stress = excess_stress(
            sigma * final.volume, bulk[2] * host.volume, frame, ratio, area
        )
        row["stress_sum_n_m"] = stress
        if row["symmetric"]:
            row["stress_n_m"] = (np.array(stress) / 2).tolist()
    elif p["surface_type"] == "stress":
        raise ValueError("Surface stress requires stoichiometry and both stresses")
    return final, row
