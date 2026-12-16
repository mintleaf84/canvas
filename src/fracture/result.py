"""Portable fracture results with separate direct and fitted quantities."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class FractureResult:
    """One or two opening curves and optional work loss per solute."""

    mode: str
    dopant: str
    solute_sites: list
    curves: dict
    rice_wang: Optional[dict]

    def save(self, prefix):
        """Write signed raw curves and a compact diagnostic report."""
        relaxed = self.curves["clean"].get("relax_atoms", False)
        protocol = "relaxed" if relaxed else "rigid"
        lines = [f"CANVAS {protocol} fracture | {self.mode}"]
        for label, r in self.curves.items():
            np.savetxt(
                f"{prefix}_{label}_fracture.dat",
                np.column_stack(
                    [
                        r[k]
                        for k in ("shift_a", "energy_ev", "change_j_m2", "traction_gpa")
                    ]
                ),
                header="shift_A total_eV delta_J_m2 traction_GPa",
            )
            lines.append(
                f"{label} | {r['status']} | W(input)={r['work_j_m2']:.8g} J/m²"
            )
            if relaxed:
                np.savetxt(
                    f"{prefix}_{label}_relaxation.dat",
                    np.column_stack([r["shift_a"], r["gap_a"], r["fmax_ev_a"]]),
                    header="grip_shift_A signed_gap_A max_mobile_force_eV_A",
                )
                trace = r.get("plane_trace")
                if trace:
                    with open(
                        f"{prefix}_{label}_planes.dat", "w", encoding="utf8"
                    ) as f:
                        print(
                            "# shift_A gap_A center_A left_layer "
                            "right_layer n_lower seed",
                            file=f,
                        )
                        for shift, plane, seed in zip(r["shift_a"], trace, r["seeds"]):
                            print(
                                shift,
                                plane["gap_a"],
                                plane["center_a"],
                                *plane["layers"],
                                plane["lower_count"],
                                seed,
                                file=f,
                            )
                    if r["actual_separation_converged"]:
                        lines.append(
                            f"Final gap between layers {trace[-1]['layers']} | "
                            f"W(actual)={r['actual_work_j_m2']:.8g} J/m²"
                        )
                    else:
                        lines.append("Final separation not verified")
                    rejected = sum(e["action"] == "replace" for e in r["step_events"])
                    if rejected:
                        lines.append(
                            f"Unconverged shifts replaced={rejected}. See step_events."
                        )
                lines.append(f"Max mobile force={max(r['fmax_ev_a']):.6g} eV/Å")
                if r["strength_gpa"] is not None:
                    lines.append(
                        f"Sampled peak={r['strength_gpa']:.8g} GPa | "
                        f"Grip shift={r['critical_opening_a']:.8g} Å from input"
                    )
            if r["uber"]:
                fit = r["uber"]
                lines.extend(
                    [
                        f"W(eq)={r['equilibrium_work_j_m2']:.8g} J/m²",
                        f"Strength={r['strength_gpa']:.8g} GPa | "
                        f"Critical opening={r['critical_opening_a']:.8g} Å",
                        f"UBER length={fit['length_a']:.8g} Å | "
                        f"Strength={fit['strength_gpa']:.8g} GPa | "
                        f"RMSE={fit['rmse_j_m2']:.8g} J/m²",
                    ]
                )
        if self.rice_wang:
            lines.append(
                f"Rice-Wang (input)={self.rice_wang['potency_ev']:.8g} eV/solute"
            )
            if "equilibrium_potency_ev" in self.rice_wang:
                value = self.rice_wang["equilibrium_potency_ev"]
                lines.append(f"Rice-Wang (rigid equilibrium)={value:.8g} eV/solute")
        Path(f"{prefix}_fracture.json").write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        )
        report = "\n".join(lines)
        Path(f"{prefix}_fracture_report.txt").write_text(report + "\n")
        print(report)
