"""Portable interface energies, registries and coherent cell data."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class InterfaceResult:
    """Input mapping and energies in generation order with one-based stable IDs."""

    mode: str
    match: dict
    area_a2: float
    contacts: int
    references: list
    rows: list
    best_id: int

    def save(self, prefix):
        """Save a machine-readable record and an energy-ranked report."""
        Path(f"{prefix}_interface.json").write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        )
        quantity = "Work of adhesion" if self.mode == "adhesion" else "Mean excess"
        lines = [
            f"CANVAS {self.mode} | {self.contacts} contact(s) | {self.area_a2:.8f} A^2",
            f" ID    u         v         E (eV)      {quantity} (J/m^2)"
            "     Relative (mJ/m^2)",
        ]
        for row in sorted(self.rows, key=lambda r: r["energy_ev"]):
            u, v = row["shift"]
            lines.append(
                f"{row['id']:4d} {u:9.5f} {v:9.5f} {row['energy_ev']:15.8f} "
                f"{row['value_j_m2']:15.8f} {row['relative_mj_m2']:15.6f}"
            )
        for kind, entries in (("reference", self.references), ("registry", self.rows)):
            for index, item in enumerate(entries, 1):
                if "relaxation" in item:
                    check = item["relaxation"]
                    lines.append(
                        f"{kind} {index}: {check['status']} | "
                        f"raw Fmax={check['raw_fmax_ev_a']:.4g}, "
                        f"tangent Fmax={check['tangent_fmax_ev_a']:.4g} eV/A | "
                        f"force_converged={check['force_converged']}"
                    )
        report = "\n".join(lines) + "\n"
        Path(f"{prefix}_interface_report.txt").write_text(report)
        print(report)
