"""Single-species vacancy migration with explicit atom correspondence."""

import numpy as np

from canvas.core.geometry import minimum_image
from canvas.core.structure import write_extxyz
from canvas.defect.generator import edit
from canvas.neb.engine import NEBEngine


def check_sites(host, endpoint, origins):
    """Require each relaxed endpoint atom to remain closest to its assigned site."""
    for point, site in zip(endpoint.frac_coords, origins):
        delta = (host.frac_coords - point) @ host.lattice
        distances = np.linalg.norm(minimum_image(delta, host.lattice, host.pbc), axis=1)
        if np.argmin(distances) != site:
            raise ValueError("Relaxation changed vacancy identity. Inspect endpoints.")


def vacancy_hop(engine, candidate, initial, directory):
    """Move one neighbor into the vacancy while preserving the image ordering."""
    host, p = engine.generator.host, engine.params
    i, j = candidate.sites
    if not host.selective_mask.all():
        raise ValueError("Vacancy migration requires unconstrained endpoints")
    order = [i if site == j else site for site in candidate.origins]
    final, _, _ = engine.evaluate(edit(host, order=order)[0])
    check_sites(host, initial, candidate.origins)
    check_sites(host, final, order)
    write_extxyz(directory / "hop_end.extxyz", [final])
    result = NEBEngine(
        initial,
        engine.potential,
        final_structure=final,
        image_count=p["image_count"],
        interp_method="idpp",
        climb_image=True,
        force_tol=p["neb_force_tol"],
        max_iters=p["max_iters"],
        output_prefix=str(directory / "hop"),
        checkpoint_file=str(directory / "hop.json"),
        resume_calc=False,
        run_vibrational=False,
    ).run()
    if not result.is_converged or not result.climbing_active:
        raise RuntimeError("No converged climbing image. Inspect the NEB report.")
    return dict(
        forward_ev=float(result.forward_barrier),
        reverse_ev=float(result.reverse_barrier),
    )
