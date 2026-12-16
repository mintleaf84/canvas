"""Recompute transport acceptance from raw mode arrays and all tensor entries."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

SYSTEMS = ("Si", "Ar", "Mg", "ZnO", "graphene", "MoS2", "distorted")
BULK = ("Si", "Ar", "Mg", "ZnO", "distorted")
GRIDS = {
    "gaussian": SYSTEMS,
    "iterative": SYSTEMS,
    "combined": BULK,
    "natural": ("Si", "Ar", "graphene", "MoS2"),
    "tetra": ("Si", "Ar", "Mg", "distorted"),
    "iso": ("Si", "Ar", "Mg", "graphene"),
    "two_sided": BULK,
    "q5": ("Si", "Ar"),
}
VARIANTS = (
    "full",
    "reduced",
    "q_only",
    "triplets_only",
    "native_full",
    "native_reduced",
)
LIMITS = {
    "frequencies_thz": 1.0e-6,
    "group_velocities_m_s": 1.0e-4,
    "linewidths_thz": 1.0e-6,
    "isotope_linewidths_thz": 1.0e-6,
    "lifetimes_ps": 1.0e-4,
    "kappa_tensors": 1.0e-4,
}


def save(path, records):
    """Write named columns, including both sides of each comparison."""
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(path.name, len(records), "rows")


def errors(a, b):
    """Return maximum absolute and Frobenius-relative errors."""
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("A validation array contains non-finite active modes.")
    return np.max(abs(a - b)), np.linalg.norm(a - b) / max(np.linalg.norm(b), 1.0e-30)


def real_space(root):
    """Check independent displacements against both external extractors."""
    rows = []
    for name in SYSTEMS:
        folder = root / "ifcs" / name
        report = json.loads((folder / "checks.json").read_text())
        for level in ("full", "reduced"):
            assert report[level]["after"] <= 1.0e-10
        with np.load(folder / "ifcs.npz") as data:
            for order in ("2", "3"):
                off, on, ref = (data[key + order] for key in ("full", "reduced", "ref"))
                absolute, relative = errors(on, off)
                assert min(absolute, relative) < 1.0e-8, (name, order)
                assert max(errors(x, ref)[1] for x in (off, on)) < 5.0e-5
                rows.append(
                    dict(
                        system=name,
                        tensor="IFC" + order,
                        reference="phonopy" if order == "2" else "phono3py",
                        **{
                            key + "_calls": report[key]["calls" + order]
                            for key in ("full", "reduced", "external")
                        },
                        off_peak=abs(off).max(),
                        on_peak=abs(on).max(),
                        reference_peak=abs(ref).max(),
                        on_off_max_abs=absolute,
                        on_off_relative=relative,
                        off_ref_relative=errors(off, ref)[1],
                        on_ref_relative=errors(on, ref)[1],
                    )
                )
    save(root / "force_constants.csv", rows)


def projections(root):
    """Check both orders on deliberately perturbed data and fitted IFC2."""
    rows = []
    for name in ("Si", "Ar"):
        data = json.loads((root / f"{name}_projections.json").read_text())
        assert {r["asr_mode"] for r in data["ifc2"]} == {
            "none",
            "simple",
            "iterative",
            "reciprocal",
        }
        assert {(r["asr_mode"], r["s3_symmetrize"]) for r in data["ifc3"]} == {
            (mode, flag) for mode in ("none", "iterative") for flag in (False, True)
        }
        for kind, ref in (
            ("ifc2", "phonopy"),
            ("ifc3", "phono3py"),
            ("tdep", "phonopy"),
        ):
            entries = [data[kind]] if kind == "tdep" else data[kind]
            for record in entries:
                error = record["max_absolute_error"]
                assert 0 <= error < 1.0e-10
                if kind == "tdep":
                    assert record["max_change"] > 1.0e-6
                elif record["asr_mode"] != "none":
                    if kind == "ifc2":
                        limit = 2.0e-11 * max(record["canvas_peak"], 1.0)
                    else:
                        limit = 1.0e-11
                    assert record["drift_after"] <= limit
                rows.append(
                    dict(
                        system=name,
                        tensor=kind,
                        asr_mode=record.get("asr_mode", "none"),
                        s3=record.get("s3_symmetrize"),
                        drift_before=record.get("drift_before"),
                        drift_after=record.get("drift_after"),
                        canvas_peak=record["canvas_peak"],
                        reference=ref,
                        reference_peak=record[ref + "_peak"],
                        max_absolute_error=error,
                    )
                )
    save(root / "projections.csv", rows)


def transport(root):
    """Check positive-frequency modes and every Cartesian conductivity entry."""
    tests, tensors = [], []
    for tag, systems in GRIDS.items():
        for name in systems:
            folder = root / tag / name
            summary = json.loads((folder / "comparison.json").read_text())
            variants = VARIANTS if tag == "gaussian" else VARIANTS[:2]
            with np.load(folder / "transport.npz") as data:
                valid = data["external_frequencies_thz"] > 0.05
                for variant in variants:
                    stats = summary[variant]["stats"]
                    native = variant.startswith("native")
                    base = "native_full" if native else "full"
                    assert stats["irreducible_triplets"] <= stats["triplets_after_q"]
                    assert stats["triplets_after_q"] <= stats["full_triplets"]
                    np.testing.assert_array_equal(
                        data[variant + "_frequencies_thz"] > 0.05, valid
                    )
                    residual = None
                    if "bte_solver" in summary["options"]:
                        residual = data[variant + "_residuals"].max()
                        assert residual <= summary["options"]["bte_tolerance"]
                    for key in (*LIMITS, "w_plus_thz_inv", "w_minus_thz_inv"):

                        def read(prefix):
                            values = data[prefix + "_" + key]
                            if key == "kappa_tensors":
                                return values
                            if values.ndim == 2 or key == "group_velocities_m_s":
                                return values[valid]
                            return values[:, valid]

                        a, b = read(variant), read(base)
                        absolute, relative = errors(a, b)
                        assert relative < 1.0e-8 or absolute < 1.0e-10, (
                            name,
                            tag,
                            variant,
                            key,
                            relative,
                            absolute,
                        )
                        record = dict(
                            case=tag,
                            system=name,
                            variant=variant,
                            quantity=key,
                            canvas_peak=abs(a).max(),
                            control=base,
                            control_peak=abs(b).max(),
                            control_max_abs=absolute,
                            control_relative=relative,
                            reference_peak=None,
                            ref_max_abs=None,
                            ref_relative=None,
                            max_solver_residual=residual,
                        )
                        if key in LIMITS:
                            ref = read("external")
                            absolute, relative = errors(a, ref)
                            record.update(
                                reference_peak=abs(ref).max(),
                                ref_max_abs=absolute,
                                ref_relative=relative,
                            )
                            if key in ("lifetimes_ps", "kappa_tensors"):
                                assert relative < LIMITS[key], (
                                    name,
                                    tag,
                                    key,
                                    relative,
                                )
                            elif not native:
                                assert absolute < LIMITS[key], (
                                    name,
                                    tag,
                                    key,
                                    absolute,
                                )
                            if key == "kappa_tensors":
                                for i, j in np.ndindex(3, 3):
                                    tensors.append(
                                        dict(
                                            case=tag,
                                            system=name,
                                            variant=variant,
                                            T_K=summary["temperature"][0],
                                            component="xyz"[i] + "xyz"[j],
                                            canvas=a[0, i, j],
                                            control=b[0, i, j],
                                            phono3py=ref[0, i, j],
                                            tensor_relative_error=relative,
                                        )
                                    )
                        tests.append(record)
    save(root / "observables.csv", tests)
    save(root / "conductivity.csv", tensors)


def interfaces(root):
    """Independently re-read files rather than relying on the runner's exit code."""
    checks = []
    for case in ("si", "ar", "raw", "tdep"):
        control = root / "routes" / case / "python"
        for route in ("python", "in", "json", "cli", "mcp"):
            folder = control.parent / route
            assert not list(folder.glob("*.pdf"))
            assert (folder / "task.json").read_bytes() == (
                control / "task.json"
            ).read_bytes()
            if route == "mcp":
                lines = (folder / "console.log").read_text().splitlines()
                reply = next(
                    json.loads(line)
                    for line in lines
                    if line.startswith("{") and json.loads(line).get("id") == 2
                )
                assert not reply["result"]["isError"]
            files = json.loads((folder / "verified.json").read_text())
            assert len(files) == (2 if case == "tdep" else 4)
            for name in files:
                left, right = folder / name, control / name
                maximum = 0.0
                if name.endswith(".npz"):
                    key = "ifc" if case == "tdep" else "ifc3"
                    with np.load(left) as l, np.load(right) as r:
                        a, b = l[key], r[key]
                    same = a.tobytes() == b.tobytes()
                    np.testing.assert_allclose(a, b, rtol=1.0e-12, atol=1.0e-13)
                    maximum = abs(a - b).max()
                else:
                    same = left.read_bytes() == right.read_bytes()
                    if name.endswith(".dat"):
                        a, b = np.loadtxt(left), np.loadtxt(right)
                        np.testing.assert_allclose(a, b, rtol=1.0e-12, atol=1.0e-12)
                        maximum = np.nanmax(abs(a - b))
                    else:
                        assert same
                checks.append(
                    dict(
                        case=case,
                        route=route,
                        file=name,
                        identical=same,
                        max_abs=maximum,
                    )
                )
    save(root / "routes.csv", checks)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so assertions are active.")
    root = Path(sys.argv[1]).resolve()
    real_space(root)
    projections(root)
    transport(root)
    interfaces(root)
    print("PASS")
