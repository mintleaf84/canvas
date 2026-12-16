"""Site energies and descriptive statistics over sampled sites."""

from dataclasses import asdict, dataclass
from itertools import groupby
import json
from pathlib import Path
from statistics import mean


@dataclass
class SegregationResult:
    """Energies in eV per defect or pair, indexed by the pristine host."""

    element: str
    dopant: str
    reference_site: int
    vacancy_site: int
    relaxed: bool
    controls: dict
    rows: list

    @property
    def layers(self):
        """Aggregate each occupied sample layer without symmetry assumptions."""
        summaries = []
        rows = sorted(self.rows, key=lambda r: r["layer"])
        for layer, group in groupby(rows, key=lambda r: r["layer"]):
            samples = list(group)
            entry = dict(layer=layer, count=len(samples))
            for key in ("segregation_ev", "binding_ev"):
                if key in samples[0]:
                    values = [r[key] for r in samples]
                    entry[key] = dict(
                        min=min(values), mean=mean(values), max=max(values)
                    )
            summaries.append(entry)
        return summaries

    def save(self, prefix):
        """Write all terms and a compact site table."""
        data = dict(asdict(self), layers=self.layers)
        Path(f"{prefix}_segregation.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        lines = [
            f"{self.element} -> {self.dopant or 'vacancy'} | "
            f"reference {self.reference_site} | fixed vacancy {self.vacancy_site}",
            "site layer height(A) segregation(eV)"
            + (" distance(A) binding(eV)" if self.vacancy_site else ""),
        ]
        for r in self.rows:
            line = (
                f"{r['site']:5d} {r['layer']:5d} {r['height_a']:10.5f} "
                f"{r['segregation_ev']:14.8f}"
            )
            if self.vacancy_site:
                line += f" {r['distance_a']:10.5f} {r['binding_ev']:14.8f}"
            lines.append(line)
        checks = {r["site"]: r["relaxation"] for r in self.rows if "relaxation" in r}
        if "reference_relaxation" in self.controls:
            checks[self.reference_site] = self.controls["reference_relaxation"]
        for site, check in checks.items():
            lines.append(
                f"site {site}: {check['status']} | "
                f"raw Fmax={check['raw_fmax_ev_a']:.4g}, "
                f"tangent Fmax={check['tangent_fmax_ev_a']:.4g} eV/A | "
                f"force_converged={check['force_converged']}"
            )
        report = "\n".join(lines)
        Path(f"{prefix}_segregation_report.txt").write_text(report + "\n")
        print(report)
