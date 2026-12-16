"""Measure time-dependent noise and interface coupling in archived LJ slabs."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from canvas.coexistence import analysis

from plan_lj_sampling import BASE, DRIFT, POSITION, ROOT, digest, load_sources, save

CHANNELS = ("left", "right", "growth", "center")
DT = .2


def remove_drift(t, y):
    """Remove a separately fitted displacement offset and slope per channel."""
    design = np.column_stack((t - t.mean(), np.ones(len(t))))
    return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]


def modes(y):
    """Resolve signed outward motion into half-thickness and center shifts."""
    left, right = y.T
    return np.column_stack((left, right, (left + right) / 2, (right - left) / 2))


def acf(y, n):
    """Biased finite-window autocorrelation from zero-padded linear products."""
    y = y - y.mean(axis=0)
    power = abs(np.fft.rfft(y, n=2 * len(y), axis=0))**2
    corr = np.fft.irfft(power, n=2 * len(y), axis=0)[:n + 1]
    return corr / corr[0]


def first_crossing(corr, level):
    hits = np.flatnonzero(corr <= level)
    return round(hits[0] * DT, 6) if hits.size else None


def msd(y, n):
    return np.array([np.mean((y[i:] - y[:-i])**2, axis=0)
                     for i in range(1, n + 1)])


def analyze(t, x, channel_rows, lag_rows, tags):
    """Report apparent 1D diffusivity with explicit lag and detrending choices."""
    n = (len(t) - 1) // 4
    lag = DT * np.arange(1, n + 1)
    y = modes(remove_drift(t, x))
    endpoint = modes(x - (t - t[0])[:, None] * (x[-1] - x[0]) / np.ptp(t))
    dx = np.diff(y, axis=0)
    pos, inc = acf(y, n), acf(dx, n)
    centered = msd(y, n)
    alt = msd(endpoint, n)
    raw = msd(modes(x), n)
    np.testing.assert_allclose(centered[:, :2].sum(axis=1),
                               2 * centered[:, 2:].sum(axis=1), atol=1e-11)
    # Independent autocorrelation identity for the displacement MSD.
    for j, name in enumerate(CHANNELS):
        z = y[:, j]
        corr = np.correlate(z, z, mode="full")[len(z):len(z) + n]
        total = np.cumsum(z**2)
        check = (total[-2:-n - 2:-1] + total[-1] - total[:n] - 2 * corr)
        np.testing.assert_allclose(check / (len(z) - np.arange(1, n + 1)),
                                   centered[:, j], atol=1e-11)
        row = dict(**tags, channel=name, residual_rms_A=np.std(z),
                   position_e_ps=first_crossing(pos[:, j], np.exp(-1)),
                   position_zero_ps=first_crossing(pos[:, j], 0),
                   increment_zero_ps=first_crossing(inc[:, j], 0),
                   increment_lag1=inc[1, j])
        for stop in (1, 2, 4, 8):
            k = round(stop / DT)
            row[f"tau_inc_{stop}ps"] = DT * (.5 + inc[1:k + 1, j].sum())
            row[f"tau_pos_{stop}ps"] = DT * (.5 + pos[1:k + 1, j].sum())
            row[f"D_app_{stop}ps"] = centered[k - 1, j] / (2 * stop)
            row[f"D_endpoint_{stop}ps"] = alt[k - 1, j] / (2 * stop)
        for a, b in ((.4, 2), (2, 4), (4, 8)):
            mask = (lag >= a - 1e-10) & (lag <= b + 1e-10)
            slope = np.polyfit(lag[mask], centered[mask, j], 1)[0]
            row[f"D_slope_{a}_{b}ps"] = slope / 2
        channel_rows.append(row)
        if tags["primary"]:
            for k, dt in enumerate(lag):
                lag_rows.append(dict(
                    source=tags["source"], channel=name, lag_ps=round(dt, 6),
                    origins=len(y) - k - 1, raw_msd_A2=raw[k, j],
                    residual_msd_A2=centered[k, j], endpoint_msd_A2=alt[k, j],
                    D_app_A2_ps=centered[k, j] / (2 * dt),
                    position_acf=pos[k + 1, j], increment_acf=inc[k + 1, j],
                ))
    return y


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def coupling(t, y, key, lag_rows):
    """Positive lag pairs the left face now with the right face later."""
    out = {}
    for label, z in (("position", y), ("step", np.diff(y, axis=0))):
        g, c = z[:, 2], z[:, 3]
        out[label + "_lr"] = corr(z[:, 0], z[:, 1])
        out[label + "_gc"] = corr(g, c)
        out[label + "_growth_fraction"] = g.var() / (g.var() + c.var())
        for k in range(-40, 41):
            sl = slice(max(0, -k), min(len(z), len(z) - k))
            sr = slice(max(0, k), min(len(z), len(z) + k))
            lag_rows.append(dict(source=key, observable=label, lag_ps=round(k * DT, 6),
                                 lr=corr(z[sl, 0], z[sr, 1]),
                                 growth_center=corr(g[sl], c[sr])))
    for k in (1, 5, 10, 20, 40):
        d = y[k:] - y[:-k]
        out[f"lr_{k}steps"] = corr(d[:, 0], d[:, 1])
        out[f"gc_{k}steps"] = corr(d[:, 2], d[:, 3])
    return out


def geometry(key, t, y):
    """Separate geometric width, center relative to the box and axial dilation."""
    with np.load(POSITION / (key + ".npz")) as f:
        use = (f["time"] >= t[0] - 1e-10) & (f["time"] <= t[-1] + 1e-10)
        h = f["height"][use]
        np.testing.assert_allclose(f["time"][use], t, atol=1e-10, rtol=0)
    with np.load(POSITION / (key + "-tracks.npz")) as f:
        edges = f["original_edges"][use]
    width = (edges[:, 1] - edges[:, 0]) % 1
    center = np.unwrap((edges[:, 0] + width / 2) % 1, period=1.)
    thickness = h * width
    # Center is relative to the box midpoint, unwrapped around the initial slab.
    center -= np.floor(center[0])
    lab = h * (center - .5)
    geom = remove_drift(t, np.column_stack((thickness, lab, h)))
    w, c, height = geom.T
    state = BASE / "lj-liquid-long-20261212" / key.split("-")[0] / "initial.json"
    cell = np.array(json.loads(state.read_text())["lattice"])
    return dict(area_A2=np.linalg.norm(np.cross(cell[0], cell[1])),
                solid_min_A=min(thickness), liquid_min_A=min(h - thickness),
                width_center=corr(w, c), width_height=corr(w, height),
                center_height=corr(c, height), width_growth=corr(w, y[:, 2]),
                center_translation=corr(c, y[:, 3]),
                width_step_center_step=corr(np.diff(w), np.diff(c)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = load_sources()
    channels, lags, cross, joint = [], [], [], []
    hashes = {}
    for key, profiles in records.items():
        path = DRIFT / f"{key}-drifts.npz"
        hashes[key] = digest(path)
        with np.load(path) as saved:
            for profile, methods in profiles.items():
                for method, entry in methods.items():
                    assert entry["first_loss_ps"] is None
                    fit = entry["fits"][0]
                    window = fit["sampled_window_ps"]
                    time = saved["time_ps"]
                    use = (time >= window[0] - 1e-10) & (time <= window[1] + 1e-10)
                    t = time[use]
                    np.testing.assert_allclose(np.diff(t), DT, atol=1e-10, rtol=0)
                    x = saved[f"{profile}_{method}_x_A"][use]
                    check = analysis.fit_interface_displacement(t, x, window)
                    assert check["stationarity_status"] == fit["stationarity_status"]
                    np.testing.assert_allclose(check["interface_velocity_ci_m_s"],
                                               fit["interface_velocity_ci_m_s"],
                                               atol=1e-8, rtol=0)
                    main_track = profile == method == "original"
                    tags = dict(source=key, profile=profile, method=method,
                                primary=main_track)
                    y = analyze(t, x, channels, lags, tags)
                    if main_track:
                        joint.append(dict(source=key, **geometry(key, t, y),
                                          **coupling(t, y, key, cross)))
    save(out / "channels.csv", channels)
    save(out / "lags.csv", lags)
    save(out / "cross.csv", cross)
    save(out / "coupling.csv", joint)
    manifest = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, input_sha256=hashes,
                    estimator=digest(Path(analysis.__file__)),
                    archive=digest(DRIFT / "drift.json"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified 32 archived primary fits and 128 channel MSD identities.")


if __name__ == "__main__":
    main()
