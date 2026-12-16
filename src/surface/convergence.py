"""Independent thickness and periodic vacuum series."""


def scans(p):
    """Hold the other parameter fixed during each scan."""
    if p["surface_type"] != "convergence":
        yield "single", p["layers"], p["vacuum"]
        return
    for count in p["layer_counts"]:
        yield "layers", count, p["vacuum"]
    for width in p["vacuum_widths"]:
        yield "vacuum", p["layers"], width


def check_series(rows, tolerance):
    """Compare the last two per-face energies for one equivalent-face series."""
    checks = {}
    for key in ("layers", "vacuum"):
        selected = [r for r in rows if r["scan"] == key]
        last, prev = selected[-1], selected[-2]
        delta = abs(last["gamma_j_m2"] - prev["gamma_j_m2"])
        checks[key] = dict(delta_j_m2=delta, within_tolerance=delta <= tolerance)
    return checks
