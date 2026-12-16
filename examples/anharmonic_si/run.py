"""Run Si from scratch in a fresh working directory and save the PDF."""

from canvas.anharmonic import AnharmonicEngine
from si import SI, Silicon


def run():
    """Evaluate a small validation grid at fixed lattice constant."""
    pot = Silicon(3)
    try:
        return AnharmonicEngine(
            SI,
            pot,
            auto_relax=False,
            supercell_matrix=[3] * 3,
            ifc2_supercell=[3] * 3,
            pair_cutoff=2.6,
            disp_step=0.0025,
            ifc2_disp=0.0025,
            asr_mode="iterative",
            asr_iters=50,
            asr_tol=1e-10,
            checkpoint_interval=9999,
            print_interval=500,
            qpoint_mesh=[3] * 3,
            temperatures=[100, 300, 600],
            smearing_width=0.3,
            output_prefix="si",
            auto_plot=True,
        ).run()
    finally:
        pot.engine.close()


if __name__ == "__main__":
    print(run().kappa_tensors)
