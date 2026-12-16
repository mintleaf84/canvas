"""Resolve Bloch intensity by participation on the actual dynamical motif."""

import numpy as np

from canvas.phonon.localization import participation


def export_localization(engine, result, frequencies, vectors, inverse, order):
    """Evaluate once per folded wavevector, then follow the plotted band order."""
    ratios = []
    for freq, basis in zip(frequencies, vectors):
        data = participation(basis[None], freq[None])
        ratios.append(np.stack((data["pr"][0], data["ipr"][0]), axis=-1))
    ratios = np.asarray(ratios)[inverse]
    if order is not None:
        ratios = np.take_along_axis(ratios, order[..., None], axis=1)
    result.pr, result.ipr = ratios.transpose(2, 0, 1)
    prefix = engine.output_prefix + "_phonon_localization"
    channels = {}
    for label, ratio in [("pr", result.pr), ("ipr", result.ipr)]:
        _, channels[label] = engine._build_ebs_map(result.freqs, result.weights * ratio)
    result.pr_map = channels["pr"]
    result.ipr_map = channels["ipr"]
    np.savez_compressed(
        prefix + ".npz",
        q_frac=result.q_coords_frac,
        frequencies=result.freqs,
        weights=result.weights,
        pr=result.pr,
        ipr=result.ipr,
        grid=result.w_grid,
        pr_map=result.pr_map,
        ipr_map=result.ipr_map,
    )
    if engine.params.get("auto_plot", True):
        from canvas.phonon.mode_plots import band_map

        band_map(
            result,
            result.pr,
            "Supercell participation ratio",
            prefix + ".pdf",
            limits=(0, 1),
            unfolded=True,
        )
