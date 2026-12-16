"""No-force checks for installed CANVAS schema, manifest and template contracts."""

from __future__ import annotations

import csv
import io
import importlib
import json
from contextlib import redirect_stdout
from pathlib import Path

CELL_MODES = ("isotropic", "anisotropic", "flexible")


def discover_specs(task):
    """Match the task-schema enumeration used by the capability inventory."""
    from canvas.io.schema import ParamSpec

    schema = importlib.import_module(f"canvas.{task}.schema")
    return {
        spec.name: spec
        for name, value in vars(schema).items()
        if not name.startswith("_") and isinstance(value, (list, tuple))
        for spec in value if isinstance(spec, ParamSpec)
    }


def json_default(value):
    """Represent declarations using only JSON-compatible value types."""
    if isinstance(value, Path):
        return str(value)
    return json.loads(json.dumps(value))


def samples(task, spec):
    """Use all declared choices, both Boolean values and the declared default."""
    if task == "md" and spec.name == "cell_mode":
        yield from ((value, [value]) for value in CELL_MODES)
    elif spec.choices:
        yield from ((value, [json_default(value)]) for value in spec.choices)
    elif spec.type is bool:
        yield "parameter", [False, True]
    else:
        yield "parameter", [json_default(spec.default)]


def sample_override(task, parameter, value):
    """Supply actual required inputs while retaining defaults in templates."""
    return {
        ("crystor", "target_formula"): "Ar",
        ("train", "reference_energies"): "average",
    }.get((task, parameter), value)


def invalid_value(spec):
    """Choose a JSON-native value of a different declared type."""
    return 4 if spec.type in (str, Path, bool, dict) or spec.is_path else {
        "invalid": True,
    }


def deck(task, spec, value, section):
    """Provide only the required companion inputs for the specific branch."""
    name = spec.name
    payload = {"schema_version": "1.0", "system": {"task_type": task},
               "potential": {"potential_type": "lj"}, task: {}}
    local = payload[task]
    if task == "crystor":
        local["target_formula"] = "Ar"
    if task == "mc" and name == "mc_mode" and value == "wang_landau":
        local["wl_energy_bounds"] = [-2., 2.]
    if task == "md" and name == "cell_mode":
        local["ensemble_type"] = "npt_mtk"
    if task == "train":
        payload["potential"]["potential_type"] = "mace"
        payload["system"]["input_structure"] = "fixture.extxyz"
        local["reference_energies"] = "average"
    if task == "phonon" and name in ("input_fc_file", "ifc_supercell_file") and value:
        local.update(input_fc_file="fc.dat", ifc_supercell_file="POSCAR")
    if section == "system" and name == "task_type":
        # Templates carry their owning task, regardless of the generic default.
        value = task
    payload[section][name] = value
    return payload


def canonical_value(spec, value, base):
    """Expected boundary-level value, independent of later solver defaults."""
    if spec.is_path and value not in (None, "", "none", "None", "null"):
        return str((base / value).resolve())
    return value


def run_schema_audit(directory):
    """Write one result per declared option, including typed negative probes."""
    from canvas.io.config import read_input
    from canvas.io.json_config import read_json_config, task_specs
    from canvas.io.schema import EXECUTION_SPECS, POTENTIAL_SPECS, SYSTEM_SPECS
    from canvas.io.template import TemplateEmitter, discover_available_tasks

    root = directory / "schema"
    root.mkdir()
    rows = []
    for task in discover_available_tasks():
        folder = root / task
        folder.mkdir()
        emitter = TemplateEmitter(task)
        ini_template = folder / "template.in"
        json_template = folder / "template.json"
        ini_template.write_text(emitter.render_ini(), encoding="utf-8")
        json_template.write_text(emitter.render_json(), encoding="utf-8")
        ini_values = read_input(str(ini_template), explicit_only=True)
        template = json.loads(json_template.read_text())
        for filename in ("fixture.extxyz", "dataset.extxyz"):
            (folder / filename).write_text(
                '1\nLattice="8 0 0 0 8 0 0 0 8" '
                'Properties=species:S:1:pos:R:3:forces:R:3 '
                'pbc="T T T" energy=-0.1\nAr 0 0 0 0 0 0\n'
            )
        try:
            read_json_config(json_template, validate=False)
            template_status = "pass"
            template_detail = ""
        except (ValueError, TypeError) as exc:
            template_status = "mismatch"
            template_detail = str(exc)
        (folder / "template-result.json").write_text(json.dumps({
            "status": template_status, "detail": template_detail,
        }) + "\n")
        local = task_specs(task)
        json_fields = {alias: spec for spec in local for alias in spec.aliases}
        json_fields.update({spec.name: spec for spec in local})
        sections = {spec.name: section for section, specs in (
            ("system", SYSTEM_SPECS), ("potential", POTENTIAL_SPECS),
            ("execution", EXECUTION_SPECS),
        ) for spec in specs}
        for name, spec in discover_specs(task).items():
            section = task if name in json_fields else sections.get(name, task)
            destination = json_fields.get(name, spec)
            canonical = destination.name
            for option, values in samples(task, spec):
                audit = {
                    "task": task, "parameter": name, "option": option,
                    "declared_type": spec.type.__name__, "section": section,
                    "canonical_json_parameter": canonical,
                    "in_ini_template": name in ini_values or canonical in ini_values,
                    "in_json_template": canonical in template.get(section, {}),
                    "template_status": template_status,
                    "probes": [],
                }
                for index, value in enumerate(values):
                    value = sample_override(task, name, value)
                    payload = deck(task, spec, value, section)
                    filename = f"{name}-{len(rows):04d}-{index}"
                    path_json = folder / f"{filename}.json"
                    path_ini = folder / f"{filename}.in"
                    path_json.write_text(json.dumps(payload, indent=2) + "\n")
                    text = f"task_type = {task}\n{name} = {value!r}\n"
                    path_ini.write_text(text)
                    probe = {"declared": value, "ini": str(path_ini.relative_to(directory)),
                             "json": str(path_json.relative_to(directory))}
                    try:
                        ini = read_input(str(path_ini), explicit_only=True)
                        if name == "task_type":
                            assert ini[name] == [task], ini[name]
                        else:
                            expected_ini = [] if name == "qpath_segments" and value is None else value
                            assert ini[name] == expected_ini, ini[name]
                        probe["ini_status"] = "pass"
                    except (ValueError, TypeError, AssertionError, KeyError) as exc:
                        probe.update(ini_status="mismatch", ini_detail=str(exc))
                    try:
                        json_values = read_json_config(path_json, validate=False)
                        expected = canonical_value(destination, value, folder)
                        if name == "task_type":
                            expected = [task]
                        assert json_values[canonical] == expected, json_values[canonical]
                        assert f"{section}.{canonical}" in json_values.sources
                        probe["json_status"] = "pass"
                    except (ValueError, TypeError, AssertionError, KeyError) as exc:
                        probe.update(json_status="mismatch", json_detail=str(exc))
                    try:
                        with redirect_stdout(io.StringIO()):
                            read_json_config(path_json, validate=True)
                        probe["resolver_status"] = "accepted"
                    except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                        # PHONON_SPECS is imported into the unfolding module.
                        # Its Lorentzian alias is not an unfolding DOS backend.
                        status = "rejected"
                        if (task, name, value) == ("unfolding", "smearing_method",
                                                   "lorentzian") and "dos_method" in str(exc):
                            status = "expected_unsupported_alias"
                        probe.update(resolver_status=status, resolver_detail=str(exc))
                    audit["probes"].append(probe)
                path_negative = folder / f"{name}-{len(rows):04d}-invalid.json"
                negative = deck(task, spec, invalid_value(destination), section)
                negative[section][name] = invalid_value(destination)
                path_negative.write_text(json.dumps(negative, indent=2) + "\n")
                audit["invalid_json"] = str(path_negative.relative_to(directory))
                try:
                    read_json_config(path_negative, validate=False)
                except ValueError as exc:
                    audit["invalid_status"] = "rejected"
                    audit["invalid_reason"] = str(exc)
                else:
                    audit["invalid_status"] = "accepted"
                    audit["invalid_reason"] = ""
                rows.append(audit)
    (directory / "schema-audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (directory / "schema-audit.csv").open("w", newline="") as stream:
        fields = (
            "task", "parameter", "option", "declared_type", "section",
            "canonical_json_parameter", "in_ini_template", "in_json_template",
            "template_status", "ini_status", "json_status", "resolver_status",
            "invalid_json", "invalid_status", "invalid_reason", "detail",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {key: value for key, value in row.items() if key != "probes"}
            for key in ("ini_status", "json_status", "resolver_status"):
                flat[key] = ";".join(probe[key] for probe in row["probes"])
            flat["detail"] = " | ".join(
                value for probe in row["probes"] for key, value in probe.items()
                if key.endswith("_detail")
            )
            writer.writerow(flat)
    return rows
