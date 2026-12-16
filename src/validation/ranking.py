"""Compare only common targets, with dimensionless tolerance scaling."""

from collections import defaultdict

import numpy as np

from .decision import evidence, relevant


def metrics(observed, reference):
    """Exclude zero denominators from the relative error only."""
    target = np.asarray(reference, dtype=float)
    error = np.abs(np.asarray(observed) - target)
    mask = target != 0
    return dict(
        count=int(error.size),
        mae=float(error.mean()),
        rmse=float(np.sqrt(np.mean(error**2))),
        max_abs=float(error.max()),
        relative_count=int(mask.sum()),
        mape_percent=(
            float(100 * np.mean(error[mask] / np.abs(target[mask])))
            if mask.any()
            else None
        ),
    )


def rank(result, p, folder):
    """Require the same source, condition, value and tolerance across models."""
    series = result["series"]
    app = p["application"]
    spectral = app in ("general", "phonon") and (
        "sparse_points" in result or "reference_THz" in result
    )
    targets = {}
    for name in series:
        targets[name] = {
            (
                r["key"],
                r["source"],
                r.get("condition", ""),
                r.get("coordinate"),
                r["reference"],
                r["tolerance"],
            )
            for r in result["comparisons"]
            if r["model"] == name and relevant(app, r["key"])
        }
    common = sorted(targets["primary"], key=repr)
    scores = {}
    stats = result["errors"] = {}
    for name, item in series.items():
        groups = defaultdict(list)
        for row in result["comparisons"]:
            if row["model"] == name and row["observed"] is not None:
                groups[row["key"]].append(row)
        stats[name] = {
            key: metrics([r["observed"] for r in rows], [r["reference"] for r in rows])
            for key, rows in groups.items()
        }
        ratios = []
        for key, source, condition, coordinate, reference, tolerance in common:
            rows = [
                r
                for r in groups[key]
                if (
                    r["source"],
                    r.get("condition", ""),
                    r.get("coordinate"),
                    r["reference"],
                    r["tolerance"],
                )
                == (source, condition, coordinate, reference, tolerance)
            ]
            if len(rows) == 1:
                ratios.append(rows[0]["delta"] / tolerance)
        if "reference_THz" in result:
            stats[name]["bands_THz"] = metrics(
                np.sort(item["bands"]["modes"], axis=1), result["reference_THz"]
            )
        if "sparse_points" in result:
            matched = [r for r in item["bands"]["matches"] if not r["ambiguous"]]
            if matched:
                stats[name]["bands_THz"] = metrics(
                    [r["predicted"] for r in matched], [r["value"] for r in matched]
                )
        if spectral and "bands_THz" in stats[name]:
            ratios.append(stats[name]["bands_THz"]["rmse"] / p["frequency_tolerance"])
        if ratios and len(ratios) == len(common) + int(spectral):
            scores[name] = float(np.sqrt(np.mean(np.square(ratios))))
    evidence(result, p, folder)
    eligible = (
        all(t == targets["primary"] for t in targets.values())
        and all(
            r["reference"] not in {"ambiguous", "unavailable", "no_reference"}
            and r["convergence"] in {"stable", "not_checked"}
            for r in result["reliability"].values()
        )
        and len(series) > 1
        and len(scores) == len(series)
        and all(
            v["within"] is True
            for item in series.values()
            for v in item["domain"].values()
        )
    )
    ranking = sorted(scores, key=scores.get) if eligible else []
    result["ranking"] = [{"model": n, "score": scores[n]} for n in ranking]
    result["recommended"] = None
    if ranking:
        passing = [
            n
            for n in ranking
            if scores[n] <= 1
            and result["reliability"][n]["stability"] != "failed"
            and result["reliability"][n]["reference"] == "pass"
        ]
        if passing:
            result["recommended"] = (
                min(passing, key=lambda n: series[n]["performance"]["milliseconds"])
                if "performance" in p["properties"]
                else passing[0]
            )
    with (folder / "potential_ranking.dat").open("w") as stream:
        print("# model normalized_RMSE recommended", file=stream)
        for n in ranking:
            print(n, scores[n], int(result["recommended"] == n), file=stream)
    with (folder / "accuracy_comparison.dat").open("w") as stream:
        print(
            "# model property count MAE RMSE max_abs relative_count MAPE_percent",
            file=stream,
        )
        for n, groups in stats.items():
            for key, values in groups.items():
                print(n, key, *values.values(), file=stream)
