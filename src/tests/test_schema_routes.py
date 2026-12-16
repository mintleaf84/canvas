"""Exercise the public adapters without invoking expensive solvers."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from canvas.cli import main, run_task
from canvas.cli.direct import parse_direct, read_operation
from canvas.cli.discovery import describe_operation, operations, render_template
from canvas.cli.requests import identify
from canvas.io.json_config import task_specs


class SchemaRoutes(unittest.TestCase):
    """Require route parity for each standalone operation in the live catalog."""

    def test_catalog(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.in"
            for name, info in operations().items():
                with self.subTest(name=name):
                    if not info["standalone"]:
                        with self.assertRaises(ValueError):
                            parse_direct(["--task", name])
                        continue
                    template = describe_operation(name)["template"]
                    if info["family"] == "calculation":
                        options, _ = parse_direct(["--task", name])
                        count = sum(k.startswith("field_") for k in vars(options))
                        self.assertGreater(count, len(task_specs(name)))
                    else:
                        path.write_text(render_template(name, "ini"), encoding="utf-8")
                        self.assertEqual(read_operation(path), template)
                    self.assertEqual(identify(template)[1], name)

    def test_resolution(self):
        _, doc = parse_direct(
            [
                "--task",
                "phonon",
                "--input_structure",
                "a_b.vasp",
                "--supercell-matrix",
                "[2,2,2]",
                "--phonon.auto-relax=false",
            ]
        )
        self.assertEqual(doc["system"]["input_structure"], "a_b.vasp")
        self.assertEqual(
            doc["phonon"],
            {
                "supercell_matrix": [2, 2, 2],
                "auto_relax": False,
            },
        )
        _, doc = parse_direct(
            [
                "--task",
                "md.msd",
                "--analysis_params.selection",
                "Na",
                "--trajectories",
                '["ion_a.extxyz"]',
            ]
        )
        self.assertEqual(doc["analysis_params"]["selection"], "Na")
        self.assertEqual(doc["trajectories"], ["ion_a.extxyz"])

    def test_sequence(self):
        _, doc = parse_direct(
            ["--task", "single_point,md", "--md.total-steps", "5"]
        )
        self.assertEqual(doc["system"]["task_type"], ["single_point", "md"])
        self.assertEqual(doc["md"], {"total_steps": 5})
        for tasks in ("md,md", "md,train", "md,workflow"):
            with self.assertRaises(ValueError):
                parse_direct(["--task", tasks])

    def test_bad_input(self):
        with redirect_stderr(StringIO()):
            for args in (
                ["--input-structure", "a", "--system.input_structure", "b"],
                ["--validate-only", "--resume"],
                ["--auto-relax", "maybe"],
                ["--supercell-matrix", "[NaN]"],
                ["--misspelled", "2"],
            ):
                with self.subTest(args=args):
                    self.assertEqual(main(["--task", "phonon", *args]), 2)
        with self.assertRaises(ValueError):
            run_task("single_point", system={"task_type": "relax"})

    def test_analytic_pair(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "POSCAR"
            path.write_text(
                "Ar\n1\n15 0 0\n0 15 0\n0 0 15\nAr\n2\nDirect\n"
                "0.1 0.1 0.1\n0.35 0.1 0.1\n",
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output), redirect_stderr(StringIO()):
                code = main(
                    [
                        "--task",
                        "single_point",
                        "--input-structure",
                        str(path),
                        "--potential-type",
                        "lj",
                        "--lj-cutoff",
                        "5.5",
                        "--result-format",
                        "json",
                    ]
                )
            self.assertEqual(code, 0)
            result = json.loads(output.getvalue())
            with redirect_stdout(StringIO()):
                api = run_task(
                    "single_point",
                    base_dir=directory,
                    single_point={},
                    potential={"potential_type": "lj", "lj_cutoff": 5.5},
                )
            for response in (api, result):
                energy = response["data"]["tasks"][0]["scalars"]["energy"]
                self.assertAlmostEqual(energy, -0.00797598931031, places=12)
