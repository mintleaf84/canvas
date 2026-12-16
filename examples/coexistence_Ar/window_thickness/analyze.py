"""Track each common-start LJ pair as frames arrive, using the CANVAS estimator."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from canvas.coexistence.analysis import (
    fit_interface_displacement,
    interface_displacements,
    measure_velocity,
)
from run import ARCH, RULES, write


class Track:
    """Accumulate one ordered trajectory without bridging lost interface references."""

    def __init__(self, root, rule, engine):
        self.rule = rule
        self.engine = engine
        self.case = root / f"{rule['temperature_K']}K"
        self.time, self.bath, self.edges, self.drift = [], [], [], []
        self.tracked_time, self.heights = [], []
        self.stop = self.previous = self.initial_check = self.start_geometry = None
        self.last_failed_ps = None
        self.files = set()
        self.external = None
        self.old = None
        self.prefix_errors = np.zeros(4)
        self.prefix_frames = 0
        if rule.get("compare_archive_prefix", rule["temperature_K"] == 70):
            with np.load(ARCH / rule["source"] / f"{engine}.npz") as old:
                self.old = {k: old[k] for k in ("trajectory", "cells", "thermo")}

    def check_start(self, frame, cell):
        path = self.case / "initial.json"
        data = json.loads(path.read_text())
        v = np.array(data["velocities"])
        v -= v.mean(axis=0)
        err = frame[:, :3] - data["positions"]
        h = np.diag(cell)
        err -= np.rint(err / h) * h
        errors = [
            abs(err).max(),
            abs(frame[:, 3:] - v).max(),
            abs(cell - data["lattice"]).max(),
        ]
        assert max(errors) < 1e-11
        self.initial_check = dict(
            sha256=sha256(path.read_bytes()).hexdigest(),
            atoms=len(frame),
            max_dx_A=errors[0],
            max_dv_A_fs=errors[1],
            max_dcell_A=errors[2],
        )
        result = measure_velocity(
            [0.0],
            frame[None, :, :3],
            cell,
            4.8,
            self.rule["primary_ps"],
            self.rule["bins"],
            0.5,
        )
        edges = result["interface_fractional"]
        solid = (edges[0][1] - edges[0][0]) % 1 * h[2] if edges else None
        self.start_geometry = dict(
            solid_width_A=solid,
            height_A=h[2],
            bin_width_A=h[2] / self.rule["bins"],
            solid_fraction=result["solid_fraction"][0],
        )

    def add(self, t, bath, cells, frames):
        begin = len(self.time)
        np.testing.assert_allclose(
            t, np.arange(begin, begin + len(t)) * 0.2, atol=1e-10, rtol=0
        )
        if not begin:
            self.check_start(frames[0], cells[0])
        n = min(len(t), 161 - begin)
        if self.old is not None and n > 0:
            prior = slice(begin, begin + n)
            dx = frames[:n, :, :3] - self.old["trajectory"][prior, :, :3]
            h = np.diagonal(self.old["cells"][prior], axis1=1, axis2=2)[:, None, :]
            dx -= np.rint(dx / h) * h
            self.prefix_errors = np.maximum(
                self.prefix_errors,
                [
                    abs(dx).max(),
                    abs(frames[:n, :, 3:] - self.old["trajectory"][prior, :, 3:]).max(),
                    abs(cells[:n] - self.old["cells"][prior]).max(),
                    abs(bath[:n, 0] - self.old["thermo"][prior, 0]).max(),
                ],
            )
            self.prefix_frames += n
        self.time.extend(t.tolist())
        self.bath.extend(bath[:, :2].tolist())
        use = t >= RULES["tracking_origin_ps"] - 1e-10
        if self.stop or not use.any():
            return
        t, x, c = t[use], frames[use, :, :3], cells[use]
        overlap = int(self.previous is not None)
        if overlap:
            ot, ox, oc = self.previous
            t, x, c = (
                np.r_[ot, t],
                np.concatenate((ox[None], x)),
                np.vstack((oc[None], c)),
            )
        r = measure_velocity(
            t * 1000, x, c, 4.8, self.rule["primary_ps"], self.rule["bins"], 0.5
        )
        count = r["valid_frames"]
        if overlap:
            np.testing.assert_allclose(
                self.edges[-1], r["interface_fractional"][0], rtol=0, atol=1e-13
            )
        self.edges.extend(r["interface_fractional"][overlap:])
        self.drift.extend(r["lattice_step_fractional"])
        self.tracked_time.extend(t[overlap:count].tolist())
        self.heights.extend(np.linalg.norm(c[overlap:count, 2], axis=1).tolist())
        self.stop = r["stop_reason"]
        if self.stop:
            self.last_failed_ps = float(t[count])
        self.previous = (t[-1], x[-1].copy(), c[-1].copy())

    def consume(self):
        if self.engine == "canvas":
            candidates = sorted(
                set((self.case / "canvas-blocks").glob("step-*.npz")) - self.files
            )
            if not candidates:
                return False
            file = candidates[0]
            with np.load(file) as r:
                self.add(r["time_ps"], r["thermo"], r["cells"], r["trajectory"])
            self.files.add(file)
        else:
            if self.external is None:
                if not (self.case / "lammps-receipt.json").exists():
                    return False
                with np.load(self.case / "lammps.npz") as r:
                    self.external = {k: r[k] for k in r.files}
            i = len(self.time)
            data = self.external
            if i >= len(data["time_ps"]):
                return False
            block = slice(i, i + 12)
            self.add(
                *(data[k][block] for k in ("time_ps", "thermo", "cells", "trajectory"))
            )
        return True

    def save(self):
        t = np.asarray(self.tracked_time)
        x = (
            interface_displacements(self.edges, self.heights, self.drift)
            if len(t) > 1
            else np.zeros((len(t), 2))
        )
        wall_t, bath = np.asarray(self.time), np.asarray(self.bath)
        thresholds = RULES["thermo_limits"]
        windows = []
        for window in [self.rule["primary_ps"], *self.rule["diagnostic_windows_ps"]]:
            lo, hi = window
            fit = fit_interface_displacement(t, x, window)
            complete = bool(len(wall_t) and wall_t[-1] >= hi - 1e-10)
            conditions = None
            reasons = []
            if complete:
                mask = (wall_t >= lo - 1e-10) & (wall_t <= hi + 1e-10)
                samples = bath[mask]
                temp, pzz = samples.mean(axis=0)
                n = len(samples) // 2
                dt, dp = abs(samples[:n].mean(axis=0) - samples[n:].mean(axis=0))
                conditions = dict(T_K=temp, Pzz_GPa=pzz, half_dT_K=dt, half_dP_GPa=dp)
                if (
                    abs(temp - self.rule["temperature_K"])
                    > thresholds["mean_T_error_K"]
                    or dt > thresholds["half_T_difference_K"]
                ):
                    reasons.append("temperature")
                if (
                    abs(pzz) > thresholds["mean_Pzz_error_GPa"]
                    or dp > thresholds["half_Pzz_difference_GPa"]
                ):
                    reasons.append("normal_pressure")
            else:
                reasons.append("trajectory_does_not_cover_full_window")
            if fit["stationarity_status"] != "steady":
                reasons.append(fit["stationarity_reason"])
            windows.append(
                dict(
                    window_ps=window,
                    conditions=conditions,
                    accepted=not reasons,
                    reasons=reasons,
                    **fit,
                )
            )
        widths = (
            (np.diff(self.edges, axis=1).ravel() % 1) * self.heights
            if len(t)
            else np.array([])
        )
        write(
            self.case / f"{self.engine}-analysis.json",
            dict(
                last_sampled_ps=self.time[-1] if self.time else None,
                last_tracked_ps=self.tracked_time[-1] if len(t) else None,
                first_failed_ps=self.last_failed_ps,
                stop_reason=self.stop,
                windows=windows,
                initial_check=self.initial_check,
                initial_geometry=self.start_geometry,
                tracked_time_ps=self.tracked_time,
                solid_width_A=widths.tolist(),
                displacement_A=x.tolist(),
                cold_archive_prefix_frames=self.prefix_frames,
                cold_archive_max_dx_A_dv_A_fs_dcell_A_dT_K=(
                    self.prefix_errors.tolist() if self.old is not None else None
                ),
            ),
        )


def main():
    global RULES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--replay", action="store_true", help="Analyze finished trajectories."
    )
    args = p.parse_args()
    RULES = json.loads((args.out / "protocol.json").read_text())
    clock = json.loads((args.out / "clock.json").read_text())
    deadline = float("inf") if args.replay else clock["deadline_unix"] - 10
    trackers = [
        Track(args.out, RULES[key], eng)
        for key in ("cold", "hot")
        for eng in ("canvas", "lammps")
    ]
    while time.time() < deadline:
        progress = False
        for track in trackers:
            if time.time() < deadline and track.consume():
                progress = True
                track.save()
        if not progress:
            if (args.out / "md-status.json").exists() or args.replay:
                break
            time.sleep(0.6)
    for track in trackers:
        track.save()
    write(
        args.out / "analysis-status.json",
        dict(
            end_unix=time.time(),
            elapsed_since_first_job_s=time.time() - clock["start_unix"],
            replay=args.replay,
        ),
    )


if __name__ == "__main__":
    main()
