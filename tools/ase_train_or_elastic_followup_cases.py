"""Training data and MACE launch contracts without optimizer execution."""
from pathlib import Path
from unittest.mock import patch

import numpy as np


class LaunchCaptured(Exception):
    """Stop immediately before any model-training subprocess starts."""


def _fixture(directory, labels="stress"):
    source, validation = directory / "labeled.extxyz", directory / "holdout.extxyz"
    tensor = "-1 0.3 0.2 0.3 -2 0.1 0.2 0.1 -3"
    blocks = [
        "2\n"
        'Lattice="5 0 0 0.1 6 0 0.2 0.3 7" pbc="T T T" '
        f'Properties=species:S:1:pos:R:3:custom_f:R:3 tag={i} custom_e={1.25 * i} '
        f'{labels}="{tensor}"\n'
        f"Ar 0 0 0 {i} 0.1 0.2\nNe 1.2 0.1 0.3 {-i} -0.1 -0.2\n"
        for i in range(8)
    ]
    source.write_text("".join(blocks))
    validation.write_text("".join(blocks[-2:]))
    return source, validation


def _launch(params):
    from canvas.train.engine import TrainEngine

    argv = []

    def capture(command, **kwargs):
        argv.extend(command[3:])
        raise LaunchCaptured()

    engine = TrainEngine(params)
    with patch("canvas.train.engine.subprocess.Popen", side_effect=capture):
        try:
            engine.run()
        except LaunchCaptured:
            pass
    if not argv:
        raise AssertionError("Training did not reach the subprocess boundary")
    return engine, argv


def _params(directory, source):
    return {
        "train_file": source,
        "output_dir": directory / "runs",
        "output_prefix": "tiny",
        "reference_energies": "{10: -0.1, 18: -0.2}",
        "energy_key": "custom_e",
        "forces_key": "custom_f",
        "compute_device": "cpu",
    }


def _read_labels(provider, path):
    if provider == "ase":
        from ase.io import read

        return [
            [frame.info["tag"], frame.info["custom_e"], frame.arrays["custom_f"].tolist()]
            for frame in read(path, index=":", format="extxyz")
        ]
    from canvas.io.extxyz import read_frames

    return [
        [int(frame["info"]["tag"]), float(frame["info"]["custom_e"]),
         np.asarray(frame["properties"]["custom_f"]).tolist()]
        for frame in read_frames(path)
    ]


def partition(provider, directory):
    source, validation = _fixture(directory)
    original = _read_labels(provider, source)
    actual = {}
    for shuffled, seed in ((False, 17), (True, 17), (True, 31)):
        key = f"{shuffled}-{seed}"
        output = directory / key
        params = dict(_params(output, source), valid_fraction=0.375, shuffle=shuffled, random_seed=seed)
        if provider == "ase":
            indices = np.random.RandomState(seed).permutation(len(original)) if shuffled else np.arange(len(original))
            held = set(indices[:3])
            actual[key] = [[row for i, row in enumerate(original) if i not in held],
                           [row for i, row in enumerate(original) if i in held]]
        else:
            engine, _ = _launch(params)
            new_train = params["output_dir"] / "tiny_dataset_train.extxyz"
            new_valid = params["output_dir"] / "tiny_dataset_valid.extxyz"
            if (engine.train_file, engine.valid_file) != (new_train, new_valid):
                raise AssertionError("Training selected incorrect partition paths")
            actual[key] = [_read_labels(provider, new_train), _read_labels(provider, new_valid)]

    if provider == "ase":
        actual["explicit"] = [original, _read_labels(provider, validation), False]
    else:
        params = dict(_params(directory / "explicit", source), valid_file=validation, auto_split=True)
        engine, _ = _launch(params)
        actual["explicit"] = [_read_labels(provider, engine.train_file), _read_labels(provider, engine.valid_file),
                              (engine.output_dir / "tiny_dataset_partition.json").exists()]
    return actual


def partition_resume(provider, directory):
    source, _ = _fixture(directory)
    params = dict(_params(directory, source), valid_fraction=0.25, shuffle=False)
    if provider == "ase":
        labels = _read_labels(provider, source)
        return [labels[2:], labels[:2], True, True, True]
    engine, _ = _launch(params)
    train, valid = engine.train_file, engine.valid_file
    before = [path.stat().st_mtime_ns for path in (train, valid)]
    engine, argv = _launch(dict(params, resume_calc=True))
    unchanged = before == [path.stat().st_mtime_ns for path in (train, valid)]
    selected = [_read_labels(provider, engine.train_file), _read_labels(provider, engine.valid_file)]
    valid.write_text(valid.read_text().replace("tag=0", "tag=9", 1))
    try:
        _launch(dict(params, resume_calc=True))
    except ValueError as error:
        rejected = "partition files changed" in str(error)
    else:
        rejected = False
    return selected + [unchanged, "--restart_latest" in argv, rejected]


_SETTINGS = {
    "total_epochs": ("max_num_epochs", 3),
    "batch_size": ("batch_size", 2),
    "learning_rate": ("lr", 0.007),
    "early_stopping_patience": ("patience", 4),
    "energy_weight": ("energy_weight", 2.5),
    "forces_weight": ("forces_weight", 35.0),
    "cutoff_radius": ("r_max", 3.1),
    "interaction_layers": ("num_interactions", 1),
    "channel_width": ("num_channels", 8),
    "reference_energies": ("E0s", "{10: -0.1, 18: -0.2}"),
    "energy_key": ("energy_key", "custom_e"),
    "forces_key": ("forces_key", "custom_f"),
    "ema": ("ema", True),
    "ema_decay": ("ema_decay", 0.94),
    "weight_decay": ("weight_decay", 0.005),
    "scheduler": ("scheduler", "ExponentialLR"),
    "lr_factor": ("lr_factor", 0.75),
    "scheduler_patience": ("scheduler_patience", 3),
    "eval_interval": ("eval_interval", 2),
    "clip_grad": ("clip_grad", 9.0),
    "huber_delta": ("huber_delta", 0.02),
    "valid_batch_size": ("valid_batch_size", 3),
    "radial_type": ("radial_type", "gaussian"),
    "num_radial_basis": ("num_radial_basis", 5),
}


def _flags(argv):
    return dict(tuple(flag.removeprefix("--").split("=", 1)) if "=" in flag
                else (flag.removeprefix("--"), True) for flag in argv)


def _accepted_mace_flags(argv):
    from mace.tools.arg_parser import build_default_arg_parser

    parser = build_default_arg_parser()
    parser.parse_args(argv)
    return _flags(argv)


def launch_settings(provider, directory):
    actual = {}
    for index, (optimizer, stress_key, l_value, order) in enumerate((
        ("adam", "stress", 0, 2), ("adamw", "virials", 1, 3), ("schedulefree", "stress", 2, 3)
    )):
        work = directory / optimizer
        work.mkdir()
        source, validation = _fixture(work, stress_key)
        compute_stress = index < 2
        values = {key: value for key, (_, value) in _SETTINGS.items()}
        values.update(optimizer_type=optimizer, compute_stress=compute_stress,
                      stress_weight=12.5, max_harmonic_l=l_value, correlation_order=order)
        common = {flag: value for flag, value in _SETTINGS.values()}
        common.update(optimizer=optimizer, compute_stress=compute_stress, max_L=l_value, correlation=order)
        objective = ({"loss": "stress", "stress_key": "stress", "stress_weight": 12.5}
                     if stress_key == "stress" else
                     {"loss": "virials", "virials_key": "virials", "virials_weight": 12.5})
        if compute_stress:
            common.update(objective)
        params = _params(work, source)
        params.update(values, valid_file=validation)
        if provider == "ase":
            rows = _read_labels(provider, source)
            if not all(len(row[2]) == 2 for row in rows):
                raise AssertionError("ASE did not recover the labeled launch fixture")
            expected = [f"--{key}" if key == "ema" else f"--{key}={value}"
                        for key, value in common.items()]
            flags = _accepted_mace_flags(["--name=tiny_mace", f"--train_file={source}",
                                          f"--valid_file={validation}", *expected])
        else:
            _, argv = _launch(params)
            flags = _flags(argv)
            if not compute_stress and flags.keys() & {"loss", "stress_key", "virials_key", "stress_weight", "virials_weight"}:
                raise AssertionError("Stress objective selected with compute_stress=False")
        actual[optimizer] = {key: flags.get(key) for key in common}
    return actual


def partition_backend(provider, directory):
    source, _ = _fixture(directory)
    params = dict(_params(directory, source), auto_split=False)
    if provider == "ase":
        from mace.tools.arg_parser import build_default_arg_parser

        result = build_default_arg_parser().parse_args(["--name=tiny_mace", f"--train_file={source}"])
        return [Path(result.train_file).name, result.valid_file, False]
    engine, argv = _launch(params)
    flags = _flags(argv)
    return [Path(flags["train_file"]).name, flags.get("valid_file"),
            (engine.output_dir / "tiny_dataset_partition.json").exists()]


CASES = [
    ("train_partition_ase_labels", "canvas.train.TrainEngine.run", "ase.io.read; NumPy seeded reference",
     "ASE ExtXYZ labels + independent partition", "Exact frame labels and split membership", "mixed", 0.0, 0.0, partition),
    ("train_partition_resume_integrity", "canvas.train.TrainEngine.run", "ase.io.read; unchanged and tampered subset files",
     "ASE ExtXYZ labels + restart invariants", "Restart reuse, MACE restart flag and tamper rejection", "mixed", 0.0, 0.0, partition_resume),
    ("train_mace_launch_options", "canvas.train.TrainEngine.run", "ase.io.read; mace.tools.arg_parser.build_default_arg_parser",
     "MACE parser acceptance and subprocess boundary", "Backend options and stress/virial objective selection", "flags", 0.0, 0.0, launch_settings),
    ("train_mace_native_partition_request", "canvas.train.TrainEngine.run", "mace.tools.arg_parser.build_default_arg_parser",
     "MACE parser default and subprocess boundary", "Validation path omitted for native MACE split", "mixed", 0.0, 0.0, partition_backend),
]
CASE_OPTIONS = {
    "train_partition_ase_labels": tuple(("train", key, "parameter") for key in (
        "train_file", "valid_file", "output_prefix", "output_dir", "auto_split",
        "valid_fraction", "shuffle", "random_seed"
    )),
    "train_partition_resume_integrity": (("train", "resume_calc", "parameter"),),
    "train_mace_launch_options": tuple(("train", key, "parameter") for key in (
        *_SETTINGS, "compute_stress", "stress_weight"
    )) + tuple(("train", "optimizer_type", key) for key in ("adam", "adamw", "schedulefree"))
       + tuple(("train", "max_harmonic_l", key) for key in ("0", "1", "2"))
       + tuple(("train", "correlation_order", key) for key in ("2", "3")),
    "train_mace_native_partition_request": (("train", "auto_split", "parameter"),),
}
