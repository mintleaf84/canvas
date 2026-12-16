"""Portable numerical output for surface calculations."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class SurfaceResult:
    """Result rows with unit-bearing keys and optional morphology or scan checks."""

    mode: str
    rows: list
    bulk_ev: float = None
    shape: dict = None
    checks: dict = None

    def save(self, prefix):
        """Write all numerical data and a concise summary with explicit units."""
        Path(f"{prefix}_surface.json").write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"
        )
        lines = [f"CANVAS surface / {self.mode}"]
        for row in self.rows:
            lines.append(
                "  ".join(
                    f"{key}={value}"
                    for key, value in row.items()
                    if key
                    in (
                        "hkl",
                        "layers",
                        "vacuum_a",
                        "termination",
                        "atoms",
                        "gamma_j_m2",
                        "excess_sum_j_m2",
                        "area_fraction",
                        "work_j_m2",
                        "stress_n_m",
                        "stress_sum_n_m",
                        "sampled_peak_gpa",
                        "equilibrium_gaps_a",
                        "breathing_thz",
                        "separation_converged",
                    )
                )
            )
        if self.checks:
            lines.append(json.dumps(self.checks))
        report = "\n".join(lines) + "\n"
        Path(f"{prefix}_surface_report.txt").write_text(report)
        print(report)
