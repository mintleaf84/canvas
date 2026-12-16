"""Machine-readable neutral defect results and compact tabular reports."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class DefectResult:
    """Cell totals in eV, with one-based indices relative to the perfect cell."""

    perfect_ev: float
    chemical_potentials: dict
    input_sites: list
    translations: list
    candidates: list

    def save(self, prefix):
        """Write the reference map and all completed candidates."""
        Path(f"{prefix}_defects.json").write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        )
        lines = [
            f"Perfect cell energy (eV) = {self.perfect_ev:.10f}",
            "Rank  ID  Type  Multiplicity  Formation(eV)  Binding(eV)  Host sites",
        ]
        for i, row in sorted(
            enumerate(self.candidates, 1), key=lambda item: item[1]["rank"]
        ):
            binding = row.get("binding_ev")
            value = "-" if binding is None else f"{binding:.8f}"
            lines.append(
                f"{row['rank']}  {i}  {row['type']}  {row['multiplicity']}  "
                f"{row['formation_ev']:.8f}  {value}  {row['sites']}"
            )
            if "forward_ev" in row:
                lines.append(
                    f"  Barriers (eV) forward {row['forward_ev']:.8f} reverse {row['reverse_ev']:.8f}"
                )
        report = "\n".join(lines) + "\n"
        Path(f"{prefix}_defect_report.txt").write_text(report)
        print(report)
