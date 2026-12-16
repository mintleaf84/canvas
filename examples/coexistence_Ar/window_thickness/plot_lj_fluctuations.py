"""Plot one offline interface fluctuation diagnostic per vector PDF."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(out, name):
    with (out / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.linewidth": .85})
    lags = [r for r in read(out, "lags.csv") if r["channel"] == "growth"]
    cross = [r for r in read(out, "cross.csv") if r["observable"] == "position"]
    curves = (
        (lags, "residual_msd_A2", "Half-thickness MSD (Å²)"),
        (lags, "D_app_A2_ps", "Apparent diffusivity (Å²/ps)"),
        (lags, "position_acf", "Half-thickness autocorrelation"),
        (cross, "lr", "Left–right position correlation"),
    )
    for rows, field, ylabel in curves:
        fig, ax = plt.subplots(figsize=(6.6, 4.), layout="constrained")
        for i, key in enumerate(sorted({r["source"] for r in rows})):
            group = [r for r in rows if r["source"] == key]
            lag = np.array([float(r["lag_ps"]) for r in group])
            data = np.array([float(r[field]) for r in group])
            if field in ("position_acf", "residual_msd_A2"):
                lag = np.r_[0., lag]
                data = np.r_[float(field == "position_acf"), data]
            temp, engine = key.split("-")
            ax.plot(lag, data, color=("#126194", "#b4481d")[i // 2],
                    ls=("-", "--")[i % 2], lw=1.65,
                    label=f"{temp[:-1]} K {engine.upper()}")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Lag (ps)" if rows is lags else "Right-face lag (ps)")
        if rows is lags:
            ax.set_xlim(0, 12)
        else:
            ax.set_xlim(-8, 8)
            ax.axvline(0, lw=.8, color=".45")
        if field in ("position_acf", "lr"):
            ax.axhline(0, color=".35", lw=.8)
        else:
            ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=".90", linewidth=.6)
        ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1),
                  fontsize=9, frameon=False)
        fig.savefig(out / f"{field}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
