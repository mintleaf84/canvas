"""Read external phonon frequencies in the calculation's reciprocal basis."""

from pathlib import Path

import numpy as np


def read_spectrum(filename):
    """Read Phonopy band.yaml or a numeric table of fractional q and THz."""
    path = Path(filename)
    breaks = []
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as error:
            raise ImportError("Install PyYAML to read Phonopy band.yaml") from error

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("phonon"), list):
            raise ValueError("Expected a Phonopy YAML phonon list")
        for point in data["phonon"]:
            if (
                not isinstance(point, dict)
                or len(point.get("q-position", [])) != 3
                or not point.get("band")
                or any(
                    not isinstance(band, dict) or "frequency" not in band
                    for band in point["band"]
                )
            ):
                raise ValueError(
                    "Each phonon point needs q-position and band frequencies"
                )
        rows = [
            [*point["q-position"], *(band["frequency"] for band in point["band"])]
            for point in data["phonon"]
        ]
        table = np.asarray(rows, dtype=float)
        counts = data.get("segment_nqpoint", [])
        if counts:
            if any(type(n) is not int or n <= 0 for n in counts) or sum(counts) != len(
                rows
            ):
                raise ValueError("Invalid Phonopy segment lengths")
            breaks = np.cumsum(counts)[:-1].tolist()
    else:
        delimiter = "," if path.suffix.lower() == ".csv" else None
        table = np.loadtxt(path, ndmin=2, delimiter=delimiter)
    if (
        table.ndim != 2
        or not len(table)
        or table.shape[1] < 6
        or table.shape[1] % 3
        or not np.isfinite(table).all()
    ):
        raise ValueError(
            "Expected fractional qx qy qz and 3N finite frequencies in THz"
        )
    return table[:, :3], np.sort(table[:, 3:], axis=1), breaks
